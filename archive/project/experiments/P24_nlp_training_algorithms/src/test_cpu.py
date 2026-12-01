"""CPU checks for real-data supervision and the pinned upstream source fragments."""
import ast
import os
import tarfile
import unittest

import torch
from torch.nn import functional as F

from common24 import HERE, write
from model24 import data, eos_id, groups, load_m1
from training_objectives import Schedule, genuine_targets, objective, selective, suffix_mask, token_loss

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
torch.set_num_threads(4)


def upstream_mask(target, ratio):
    bart = (HERE / "external/ICL-SC/transformers-master/src/transformers/models/bart/modeling_bart.py")
    tree = ast.parse(bart.read_text())
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and any(isinstance(item, ast.Name) and item.id == "prefixing_len" for item in ast.walk(node)))
    module = ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[]))
    env = dict(torch=torch, labels=target.clone(), prefixing_ratio=ratio, sentence_completion=True)
    exec(compile(module, str(bart), "exec"), env)
    return env["labels"]


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = data("train")
        cls.eos = eos_id()
        ids = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(271124777))[:64]
        cls.batch = tuple(values[ids] for values in train)
        cls.valid = genuine_targets(cls.batch[1], cls.eos)
        cls.net, cls.provenance = load_m1("joint", 42)
        cls.net.eval()

    def test_official_archive_and_entrypoints(self):
        for label, sha in (("ICL-SC", "364f4578ab5586bfb7ea87b2828ad236b77ab7e5"),
                           ("Rho-1", "32965907a2aa71192e8b760fe6391b7c5246d4dc")):
            with tarfile.open(HERE / f"external/{label}.tar.gz") as archive:
                archive.next()
                self.assertEqual(archive.pax_headers["comment"], sha)
        self.assertEqual(len(groups("train")), 1903)
        self.assertEqual(len(groups("val")), 238)

    def test_real_suffix_equals_executed_official_source(self):
        y = self.batch[1]
        raw = y.masked_fill(~self.valid, -100)
        for rate in (0, 3, 6):
            targets = upstream_mask(raw, rate / 10)
            keep = suffix_mask(self.valid, rate)
            self.assertTrue(torch.equal(keep, targets.ne(-100)))
            self.assertTrue(torch.all(keep[torch.arange(len(keep)), self.valid.sum(1)-1]))
            self.assertFalse(torch.any(keep & ~self.valid))

    def test_masked_loss_and_direct_gradients(self):
        rng = torch.Generator().manual_seed(24)
        logits = torch.randn(64, 415, 183, generator=rng, requires_grad=True)
        y = self.batch[1]
        for rate in (6, 3, 0):
            keep = suffix_mask(self.valid, rate)
            actual = objective(logits, y, keep)
            expected = F.cross_entropy(logits.flatten(0, 1), upstream_mask(
                y.masked_fill(~self.valid, -100), rate/10).flatten())
            torch.testing.assert_close(actual, expected)
        gradients, = torch.autograd.grad(objective(logits, y, keep), logits)
        self.assertEqual(torch.count_nonzero(gradients[~keep]), 0)
        self.assertTrue(torch.all(gradients[keep].norm(dim=-1) > 0))

    def test_native_parity_causality_and_full_prefix_api(self):
        x, y, p, s = (v[:2, :40].contiguous() if v.ndim == 2 and v.shape[1] == 415 else v[:2]
                      for v in self.batch)
        with torch.no_grad():
            logits, native = self.net(x, targets=y, prop=p, sym=s)[:2]
            torch.testing.assert_close(native, objective(logits, y, torch.ones_like(y, dtype=torch.bool)))
            alter = x.clone()
            alter[:, 20:] = (alter[:, 20:] + 1) % logits.shape[-1]
            alt = self.net(alter, prop=p, sym=s)[0]
            torch.testing.assert_close(alt[:, :20], logits[:, :20], atol=1e-5, rtol=0)
            original = self.net(x[:, :20], prop=p, sym=s)[0]
            torch.testing.assert_close(original, logits[:, :20], atol=1e-5, rtol=0)
            changed = self.net(x, prop=p+0.5, sym=s)[0]
            self.assertGreater((changed-logits).abs().max().item(), 0)

    def test_schedule(self):
        schedule = Schedule(6, 3, 3)
        history = [(schedule.observe(x), schedule.ratio) for x in (1., .9, .91, .92, .93)]
        self.assertEqual(history, [("improved",6),("improved",6),("advanced",3),
                                   ("advanced",0),("stopped",0)])
        schedule = Schedule(6, 3, 3)
        self.assertEqual(schedule.observe(2), "improved")
        self.assertEqual(schedule.observe(2), "advanced")
        self.assertEqual(schedule.observe(1.9), "improved")
        self.assertEqual(schedule.ratio, 3)

    def test_rho_controls_and_gradient(self):
        student = torch.tensor([[1., 4., 2., 6., 7.]], requires_grad=True)
        ref = torch.tensor([[0., 3., .1, 5., 0.]])
        eligible = torch.tensor([[True, True, True, True, False]])
        value, rho = selective(student, eligible, "rho", .5, ref)
        _, hardest = selective(student, eligible, "loss", .5)
        self.assertEqual(rho.tolist(), [[True,False,True,False,False]])
        self.assertEqual(hardest.tolist(), [[False,True,False,True,False]])
        draws = [selective(student, eligible, "random", .5,
                 generator=torch.Generator().manual_seed(42))[1] for _ in range(2)]
        self.assertTrue(torch.equal(*draws))
        self.assertEqual(int(rho.sum()), 2)
        value.backward()
        self.assertTrue(torch.equal(student.grad > 0, rho))
        with self.assertRaises(ValueError):
            selective(student, eligible, "rho", .5)
        with self.assertRaises(ValueError):
            selective(student, eligible, "rho", .5, torch.full_like(ref, float("nan")))

    def test_all_three_m1_identities_and_no_cuda(self):
        paths = {}
        for seed in (42, 43, 44):
            model, info = load_m1("joint", seed)
            paths[seed] = info
            self.assertEqual(info["parameters"], 51371008)
            self.assertEqual(model.get_block_size(), 415)
            del model
        self.assertEqual(len({x["sha256"] for x in paths.values()}), 3)
        self.assertFalse(torch.cuda.is_initialized())
        write(HERE/"data/cpu_checkpoint_identity.json",paths)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    write(HERE/"data/cpu_test_result.json",dict(tests=out.testsRun, failures=len(out.failures),
          errors=len(out.errors), passed=out.wasSuccessful(), real_rows=64,
          native_upstream_fragment="BART official AST For; not full SAMSum"))
    raise SystemExit(0 if out.wasSuccessful() else 1)
