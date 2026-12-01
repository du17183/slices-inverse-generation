"""Generate four independent model pools with common random numbers."""
import hashlib
import os
import socket
import sys
import time

import numpy as np
import torch
from benchmark import p16, tensor_inputs
from comb112 import build_specs, dense_check
from combination import build
from data45 import START_SHA
from inference.scheduler_interface import SchedulerConfig
from models92 import full_state
from request_state_manager import stream
from scheduling112 import Scheduler112

from core113 import *


def load_model(entry, device):
    check(entry["path"], entry["sha256"])
    obj = torch.load(entry["path"], map_location="cpu", weights_only=True)
    assert (obj["arm"], obj["seed"], obj["step"], obj["source_sha256"]) == (
        entry["method"], entry["training_seed"], entry["step"], START_SHA)
    model = build(entry["method"], entry["training_seed"])
    assert model.k == (2 if "K2" in entry["method"] else 1)
    model.load_state_dict(obj["model"], strict=True)
    return model.to(device).eval()


def requests(panel, checkpoint, stage):
    out = build_specs(panel, checkpoint, stage)
    for r in out:
        r["request_id"] = f"P113-{stage}-{r['sampling_seed']}-{r['target_id']}-{r['draw_index']}"
        r["rng"] = int(text_sha("P113|draw|" + r["request_id"])[:15], 16)
        r["tape_sha256"] = hashlib.sha256(stream(r).astype("<f8").tobytes()).hexdigest()
    return out


def reference_set(panel, grammar):
    p = E / "P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
    check(p, read(P111 / "manifests/identity.json")["source"]["p26_sha256"])
    target = {x["target_id"]: x for x in panel}
    values = {}
    for row in rows(p):
        k = row["Group_ID"]
        if k not in target:
            continue
        v = row["SLICES"]
        assert text_sha(v) == target[k]["reference_slices_sha256"]
        assert row["CIF_SHA256"] == target[k]["cif_sha256"]
        r = [grammar.stoi[x] for x in v.split()]
        assert 0 < len(r) < 415
        values[k] = r
    assert set(target) == set(values)
    return values


def diagnostics(model, grammar, target, references, device, prefix):
    from semantic_prefix_aligner import scan

    outputs = []
    logits_t1, logits_t2, pointers, gates = [], [], [], []
    bos, eos = grammar.stoi[">"], grammar.stoi["<"]
    t0 = time.monotonic()
    for spec in target[::8]:
        name = spec["target_id"]
        seq = references[name]
        x = torch.tensor([[bos, *seq]], device=device)
        p, s = tensor_inputs([spec], grammar, device)
        if model.k == 2:
            clauses, auxiliaries, hidden = model(x, p, s, aux=True)
            future = auxiliaries[0][0].cpu().numpy()
        else:
            saved = []
            hook = model.base.ln_f.register_forward_hook(lambda _, args, value: saved.append(value[:, 1:]))
            try:
                clauses = model.base(x, prop=p, sym=s)[0]
            finally:
                hook.remove()
            assert len(saved) == 1
            hidden = saved[0]
            future = None
        y = np.array([*seq, eos])
        q = clauses[0].cpu().numpy()
        assert q.shape == (len(y), len(grammar.stoi)) and np.isfinite(q).all()
        idxs = []
        pointer = gate = None
        if getattr(model.base, "enabled", False):
            b = model.base
            meta = full_state(x, b.roles, b.endpoint, b.periods)
            addresses = (meta["first"][:, None] + torch.arange(20, device=device)[None]).clamp_max(x.shape[1]-1)
            keys = b.structure.key(hidden.gather(1, addresses.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])))
            scores = (b.structure.query(hidden) @ keys.transpose(1, 2)).float() / b.structure.d**.5
            support = torch.arange(20, device=device) < meta["n"].unsqueeze(-1)
            routing = meta["good"] & (meta["n"] > 0) & (meta["phase"] != 2)
            scores = scores.masked_fill(~support & routing.unsqueeze(-1), -torch.inf)
            pointer = scores.softmax(-1).masked_fill(~routing.unsqueeze(-1), 0)[0].cpu().numpy()
            gate = b.structure.gate(hidden).sigmoid()[0, :, 0].cpu().numpy()
            assert np.isfinite(pointer).all() and np.isfinite(gate).all()
        for st in scan(grammar, y.tolist()):
            if st.role in ("atoms", "edge", "second") and grammar.itos[int(y[st.position])].isdigit():
                node = int(grammar.itos[int(y[st.position])])
                if node >= len(st.atoms):
                    raise ValueError((name, st.position, node, len(st.atoms)))
                idxs.append(st.position)
                if pointer is not None:
                    assert np.isclose(pointer[st.position].sum(), 1, atol=1e-6)
                    assert not pointer[st.position, len(st.atoms):].any()
        if future is not None:
            assert future.shape == q.shape and np.isfinite(future).all()
            logits_t2.append(future)
        if pointer is not None:
            pointers.append(pointer); gates.append(gate)
        logits_t1.append(q)
        outputs.append(dict(target_id=name, token_count=len(y), reference_t1=y.tolist(), endpoint_positions=idxs,
                            t1_top1=q.argmax(1).tolist(), t2_top1=future[:-1].argmax(1).tolist() if future is not None else None,
                            pointer_top1=pointer[idxs].argmax(1).tolist() if idxs and pointer is not None else None))
    assert outputs
    lengths = np.cumsum([0]+[x["token_count"] for x in outputs])
    content = dict(offsets=lengths, t1=np.concatenate(logits_t1))
    if logits_t2:
        content["t2"] = np.concatenate(logits_t2)
    if pointers:
        content.update(pointer=np.concatenate(pointers), gate=np.concatenate(gates))
    np.savez_compressed(prefix.with_suffix(".npz"), **content)
    save(prefix.with_suffix(".json"), outputs)
    return dict(seconds=time.monotonic()-t0, n=len(outputs), sha256=sha(prefix.with_suffix(".npz")))


def run(stage, resume=False):
    protocol()
    lock = read(M / "experiment_lock.json")
    for p, digest in lock["files"].items():
        check(p, digest)
    p = M / f"{stage if stage != 'cpu' else 'pilot'}_targets.json"
    check(p, lock["rosters"][p.stem.split("_")[0]])
    panel = read(p)
    cpu = stage == "cpu"
    if not cpu:
        assert socket.gethostname().split(".")[0] == "compute-2"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["P113_UUID"]
        assert read(M / "cpu_gate.json")["status"] == "PASS"
        if stage == "test":
            assert read(M / "pilot_gate.json")["status"] == "PASS"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.device_count() == 1
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    device = "cpu" if cpu else "cuda:0"
    cfg = lock["config"]
    v = (P108 / cfg["files"]["vocabulary"]).resolve()
    check(v, cfg["service"]["vocabulary_sha256"])
    grammar = p16.p15.Grammar(read(v))
    root = D / stage
    recovery = None
    if resume:
        assert stage == "test" and root.is_dir()
        recovery = read(M/"test_recovery_lock.json")
        check(M/"test_lease.json",recovery["original_test_lease_sha256"])
        check(L/"test_gpu.log",recovery["original_log_sha256"])
    else:
        root.mkdir()
    if cpu:
        panel = panel[:3]
    reference = reference_set(panel, grammar)
    raw, receipts = [], []
    tape_groups = defaultdict(set)
    for entry in lock["models"]:
        arm, seed = entry["method"], entry["training_seed"]
        if stage != "test" and seed != SEEDS[0]:
            continue
        start = time.monotonic()
        specs = requests(panel, entry, stage)
        original = recovery["blocks"] if recovery else {}
        probes = recovery["probes"] if recovery else {}
        probe_label=f"{seed}_{arm}_teacher"
        begins=range(0,len(specs),208)
        any_new=any(f"{seed}_{arm}_{start:04d}" not in original for start in begins) or probe_label not in probes
        model = load_model(entry, device) if any_new else None
        baseline = model.base if model is not None else None
        config = SchedulerConfig(**(cfg["service"] | {"checkpoint_sha256":entry["sha256"]}))
        for q in specs:
            tape_groups[q["request_id"]].add(q["tape_sha256"])
        chunks, observed = [], []
        if not cpu:
            torch.cuda.reset_peak_memory_stats()
        diagnostics_time = 0.
        with torch.inference_mode():
            for begin in range(0, len(specs), 208):
                section = specs[begin:begin+208]
                label = root / f"{seed}_{arm}_{begin:04d}"
                if label.name in original:
                    record=original[label.name]
                    for name,digest in record["files"].items():
                        check(root/name,digest)
                    saved=read(label.with_suffix(".json"))
                    assert len(saved)==len(section)==record["n"]
                    for actual,frozen in zip(saved,section,strict=True):
                        assert all(actual[key]==value for key,value in frozen.items())
                    it=rows(label.with_name(label.name+"_iterations.csv"))
                    chunks.append(record|dict(token_iterations=len(it),
                                  physical_rows=sum(int(q["physical_rows"]) for q in it)))
                    observed.extend(saved)
                    print(stage,seed,arm,len(observed),"REUSED",flush=True)
                    continue
                assert not label.with_suffix(".json").exists()
                scheduler = Scheduler112(baseline, grammar, config, device, trace=(begin == 0))
                t0 = time.monotonic()
                for q in section:
                    scheduler.submit_request(q)
                while scheduler.waiting or scheduler.active:
                    scheduler.schedule_iteration()
                if not cpu:
                    torch.cuda.synchronize()
                sample_s = time.monotonic()-t0
                result = scheduler.collect_metrics()
                assert result["request_count"] == len(section)
                rs = result["records"]
                for rec in rs:
                    assert rec["token_ids"][:len(rec["prompt"])] == rec["prompt"]
                    rec.update(record_id=f"{arm}:{rec['request_id']}", policy=arm, training_seed=seed, rng_stream_id=rec["request_id"])
                    if rec["terminal"] in ("NUMERIC_FAILED","RUNTIME_ERROR","TIMEOUT","CANCELLED"):
                        raise ValueError((rec["record_id"], rec["terminal"]))
                    if rec["terminal"] != "EOS_FINISHED":
                        rec["slices"] = ""
                tp = time.monotonic()
                parity = dense_check(baseline, grammar, rs, scheduler.trace, count=4 if cpu else 10) if begin == 0 else None
                diagnostics_time += time.monotonic()-tp
                save(label.with_suffix(".json"), rs)
                emit(label.with_name(label.name+"_iterations.csv"), result["iterations"])
                if scheduler.trace:
                    points = list(scheduler.trace)
                    np.savez_compressed(label.with_suffix(".npz"), request=np.asarray([r for r,_ in points]),
                        position=np.asarray([i for _,i in points]), logits=np.stack([r[0] for r in scheduler.trace.values()]),
                        chosen=np.asarray([r[-1] for r in scheduler.trace.values()]))
                chunks.append(dict(n=len(rs),parity=parity,sampling_seconds=sample_s, token_iterations=len(result["iterations"]),
                                   physical_rows=sum(q["physical_rows"] for q in result["iterations"])))
                observed.extend(rs)
                print(stage, seed, arm, len(observed), round(sample_s,2), parity, flush=True)
                del scheduler
            if probe_label in probes:
                probe=probes[probe_label]
                check(root/(probe_label+".npz"),probe["sha256"])
                check(root/(probe_label+".json"),probe["json_sha256"])
            else:
                probe = diagnostics(model, grammar, specs, reference, device, root / probe_label)
        raw.extend(observed)
        receipts.append(dict(model=entry,requests=len(observed), wall_s=time.monotonic()-start, chunks=chunks,
            teacher=probe,dense_check_seconds=diagnostics_time,
            replayed_from_previous_lease=sum("recovery" in x for x in chunks)*208,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if not cpu and any_new else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if not cpu and any_new else None))
        del model,baseline
    assert all(len(v)==1 for v in tape_groups.values()) and len(raw)==len(tape_groups)*4
    assert len({next(iter(v)) for v in tape_groups.values()}) == len(tape_groups)
    assert len(raw)==len({r["record_id"] for r in raw})
    save(root / "generated.json", raw)
    save(root / "generation_receipt.json", dict(status="PASS", requests=len(raw), tapes=len(tape_groups),
         timings=receipts, generated_sha256=sha(root/"generated.json")))
    if cpu:
        assert not torch.cuda.is_initialized()
        save(M/"cpu_generation_gate.json", dict(status="PASS", requests=len(raw), max_abs=max(
            x["chunks"][0]["parity"]["max_abs"] for x in receipts), models=[x["model"]["method"] for x in receipts]))


if __name__ == "__main__":
    run(sys.argv[1], resume=sys.argv[2:]==["resume"])
