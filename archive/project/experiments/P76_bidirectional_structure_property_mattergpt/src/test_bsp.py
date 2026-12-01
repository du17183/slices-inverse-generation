"""CPU-only verification on the frozen v4.0.2 class and a strict checkpoint load."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

import torch

from bsp import BidirectionalMatterGPT, PropertyNormalization

ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / "repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py"
spec = importlib.util.spec_from_file_location("frozen_native", NATIVE)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class CpuContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7624)
        config = native.MatterGPTConfig(12, 12, num_props=1, n_layer=2, n_head=2, n_embd=16,
                                        use_flash_attn=False)
        norm = PropertyNormalization([-1., 0.], [.5, 2.])
        self.backbone = native.MatterGPT(config).eval()
        self.wrapper = BidirectionalMatterGPT(self.backbone, norm, bos=0, eos=1, hidden_width=8).eval()
        self.structure = torch.tensor([[0, 2, 3, 1, 1, 1], [0, 6, 2, 4, 5, 1]])
        self.lengths = torch.tensor([4, 6])
        self.tokens = self.structure[:, :-1].contiguous()
        self.target = self.structure[:, 1:].contiguous()
        self.props = torch.ones(2, 1)
        self.sym = torch.eye(7)[:2]

    def test_native_forward_bitwise(self):
        expected = self.backbone(self.tokens, self.target, self.props, self.sym)
        observed = self.wrapper.generate_forward(self.tokens, self.target, prop=self.props, sym=self.sym)
        for a, b in ((expected[0], observed[0]), (expected[1], observed[1]), (expected[3], observed[3])):
            self.assertTrue(torch.equal(a, b))

    def test_native_forward_rng_when_auxiliary_disabled(self):
        self.wrapper.train()
        state = torch.get_rng_state()
        native_loss = self.backbone(self.tokens, self.target, self.props, self.sym)[1]
        state_after_native = torch.get_rng_state()
        torch.set_rng_state(state)
        total, gen, aux = self.wrapper.training_loss(self.tokens, self.target, prop=self.props, sym=self.sym,
            structure=None, lengths=None, labels=None, present=None, weight=0)
        self.assertTrue(torch.equal(total, native_loss))
        self.assertTrue(torch.equal(total, gen))
        self.assertTrue(torch.equal(torch.get_rng_state(), state_after_native))
        self.assertIsNone(aux)

    def test_no_property_or_symmetry_route(self):
        expected = self.wrapper.predict(self.structure, self.lengths)
        with torch.no_grad():
            self.backbone.prop_nn.weight.fill_(float("nan"))
            self.backbone.sym_nn.weight.fill_(float("nan"))
        self.assertTrue(torch.equal(expected, self.wrapper.predict(self.structure, self.lengths)))

    def test_target_not_an_argument(self):
        expected = self.wrapper.predict(self.structure, self.lengths)
        labels = torch.tensor([[-1.5, 0.], [2., 10.]])
        self.wrapper.property_loss(expected, labels, torch.ones_like(labels, dtype=torch.bool))
        self.wrapper.property_loss(expected, labels + 100, torch.ones_like(labels, dtype=torch.bool))
        self.assertTrue(torch.equal(expected, self.wrapper.predict(self.structure, self.lengths)))

    def test_causal_after_eos_invariance(self):
        changed = self.structure.clone()
        changed[0, 4:] = torch.tensor([7, 8])
        expected = self.wrapper.predict(self.structure, self.lengths)
        actual = self.wrapper.predict(changed, self.lengths)
        torch.testing.assert_close(expected, actual, rtol=1e-6, atol=1e-7)
        changed = changed[:1, :4]
        torch.testing.assert_close(expected[:1], self.wrapper.predict(changed, self.lengths[:1]),
                                   rtol=1e-6, atol=1e-7)

    def test_first_eos_must_match_length(self):
        with self.assertRaises(ValueError):
            self.wrapper.predict(self.structure, torch.tensor([5, 6]))

    def test_left_padding_rejected(self):
        with self.assertRaises(ValueError):
            self.wrapper.predict(self.structure.roll(1, dims=1), self.lengths)

    def test_structure_can_affect_reverse_output(self):
        changed = self.structure.clone()
        changed[0, 2] = 9
        expected = self.wrapper.predict(self.structure, self.lengths)
        actual = self.wrapper.predict(changed, self.lengths)
        self.assertGreater(float((expected[0]-actual[0]).abs().max().detach()), 1e-6)
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_valid_zero_gap_and_ignored_nan(self):
        pred = torch.tensor([[0., 2.], [.5, 0.]], requires_grad=True)
        labels = torch.tensor([[float("nan"), 0.], [-1., float("nan")]])
        mask = torch.tensor([[False, True], [True, False]])
        loss = self.wrapper.property_loss(pred, labels, mask)
        self.assertAlmostEqual(float(loss.detach()), .8125)
        loss.backward()
        self.assertEqual(float(pred.grad[0, 1]), .5)
        self.assertEqual(float(pred.grad[0, 0]), 0.)

    def test_masked_loss_uses_number_of_observed_entries(self):
        prediction = torch.tensor([[0., 2.], [1., 3.]])
        labels = torch.tensor([[-1., 0.], [-1., float("nan")]])
        mask = torch.tensor([[True, True], [True, False]])
        self.assertAlmostEqual(float(self.wrapper.property_loss(prediction, labels, mask)), 2/3, places=6)

    def test_all_missing_retains_zero_gradient(self):
        pred = self.wrapper.predict(self.structure, self.lengths)
        loss = self.wrapper.property_loss(pred, torch.full_like(pred, float("nan")), torch.zeros_like(pred,dtype=torch.bool))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        for p in self.wrapper.property_head.parameters():
            self.assertEqual(int(p.grad.count_nonzero()), 0)

    def test_per_property_normalization_with_missing_values(self):
        labels = torch.tensor([[-2., 0.], [-1., float("nan")], [0., 2.]])
        norm = PropertyNormalization.fit(labels, torch.isfinite(labels))
        torch.testing.assert_close(norm.mean, torch.tensor([-1., 1.]))
        torch.testing.assert_close(norm.scale, torch.tensor([(2/3)**.5, 1.]))

    def test_nonfinite_observed_label_rejected(self):
        pred = self.wrapper.predict(self.structure, self.lengths)
        with self.assertRaises(ValueError):
            self.wrapper.property_loss(pred, torch.full_like(pred, float("inf")), torch.ones_like(pred,dtype=torch.bool))

    def test_aux_reaches_both_backbone_stacks_and_excludes_conditions(self):
        pred = self.wrapper.predict(self.structure, self.lengths)
        self.wrapper.property_loss(pred, torch.tensor([[0., 1.], [-2., 0.]]), torch.ones_like(pred,dtype=torch.bool)).backward()
        for module in (self.backbone.blocks_1, self.backbone.blocks_2, self.backbone.tok_emb,
                       self.backbone.linear, self.backbone.ln_f, self.wrapper.property_head):
            self.assertTrue(any(p.grad is not None and p.grad.count_nonzero() for p in module.parameters()))
        for module in (self.backbone.prop_nn, self.backbone.sym_nn, self.backbone.head):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_both_losses_reach_shared_parameters(self):
        total, gen, aux = self.wrapper.training_loss(self.tokens, self.target, prop=self.props, sym=self.sym,
             structure=self.structure, lengths=self.lengths, labels=torch.zeros((2,2)),
             present=torch.ones((2,2),dtype=torch.bool), weight=.3)
        parameter = self.backbone.blocks_1[0].attn.query.weight
        grads = [torch.autograd.grad(v, parameter, retain_graph=True)[0] for v in (total, gen, aux)]
        self.assertTrue(all(torch.isfinite(g).all() and g.count_nonzero() for g in grads))
        torch.testing.assert_close(grads[0], grads[1] + .3 * grads[2])

    def test_frozen_real_checkpoint_strict_load_without_forward(self):
        run = ROOT / "experiments/baseline_eform_seed42"
        vocab = json.loads((run / "vocab.json").read_text())["stoi"]
        config = native.MatterGPTConfig(len(vocab), 415, num_props=1, n_layer=8, n_head=8,
                                        n_embd=512, use_flash_attn=False)
        model = native.MatterGPT(config)
        state = torch.load(run / "baseline.pt", map_location="cpu", weights_only=True)
        keys = model.load_state_dict(state, strict=True)
        self.assertEqual((keys.missing_keys, keys.unexpected_keys), ([], []))
        wrapper = BidirectionalMatterGPT(model, PropertyNormalization([-1.], [1.]), bos=vocab[">"], eos=vocab["<"])
        self.assertEqual(sum(v.numel() for v in wrapper.backbone.parameters()), 51370496)
        self.assertEqual(sum(v.numel() for v in wrapper.property_head.parameters()), 65793)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Run this CPU suite with CUDA_VISIBLE_DEVICES empty")
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
