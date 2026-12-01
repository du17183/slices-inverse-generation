"""Train admitted structure heads with the same D20000 next-token objective."""
import os
import time

import torch
from torch.nn import functional as F

import core82
import train79
import train82
import trainx
from common88 import ROOT, CFG, SEED, verify, read, dump, sha
from data45 import START_SHA
from models92 import build
from train88 import atomic_save


def run(arm):
    assert int(os.environ["P86_CARD"]) == CFG["train_cards"][arm]
    assert read(ROOT.parent.parent / "manifests" / f"cpu_{arm}.json")["status"] == "PASS"
    for lock in ("protocol", "data_freeze", "training_source"):
        verify(ROOT / "manifests" / f"{lock}.sha256")
    rows = core82.rows(20000)
    tape, lock = core82.tape(20000, SEED)
    assert lock["tape_sha256"] == read(ROOT / "configs/compute_lock.json")["tape_sha256"]
    holdout = read(__import__("pathlib").Path(read(ROOT / "manifests/input_identity.json")["validation_path"]))
    trainx.OUT = ROOT
    trainx.bind()
    torch.set_num_threads(1)
    train82.seed(SEED)
    model = build(arm, SEED).cuda().train()
    opt = train79.opt_for(model)
    train82.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    out = ROOT / "training" / arm
    out.mkdir(parents=True)
    totals = dict(tokens=0, auxiliary_tokens=0, exposures=0, gpu_event_s=0., step_wall_s=0.)
    start = time.monotonic()
    checkpoints = (0, 250, 500, 1000, 1500, 2000)

    def save(step):
        record = dict(step=step, physical_updates=step, totals=totals.copy(), validation=train82.validate(model, holdout))
        payload = dict(step=step, seed=SEED, arm=arm, model=model.state_dict(), statistics=record, source_sha256=START_SHA)
        atomic_save(out / f"step_{step}.pt", payload)
        dump(out / f"step_{step}.json", record)
        atomic_save(out / "resume.pt", payload | dict(optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))

    save(0)
    for step, ids in enumerate(tape, start=1):
        trainx.budget()
        t0 = time.monotonic()
        x, y, p, s, _ = train79.unpack([rows[int(i)] for i in ids])
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.base(x, prop=p, sym=s)[0]
            loss = F.cross_entropy(z.float().transpose(1, 2), y, ignore_index=-100)
        assert torch.isfinite(loss)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        module = [v for n, v in model.named_parameters() if n.startswith("base.structure.")]
        if step in (1, 5, 250, 2000):
            gr = {n:float(v.grad.detach().float().norm()) if v.grad is not None else None for n,v in model.named_parameters()
                  if n.startswith("base.structure.")}
            assert any(v and v > 0 for v in gr.values())
        else:
            gr = None
        opt.step()
        b.record()
        b.synchronize()
        active = int(y.ne(-100).sum())
        elapsed = a.elapsed_time(b)/1000
        wall = time.monotonic()-t0
        totals["gpu_event_s"] += elapsed
        totals["step_wall_s"] += wall
        totals["tokens"] += active
        totals["exposures"] += len(ids)
        trainx.line(out / "updates.jsonl",dict(step=step,nll=float(loss.detach()),tokens=active,cuda_s=elapsed,
                   wall_s=wall,gradient=float(norm),structure_gradient=gr, forward=1,backward=1))
        if step in checkpoints:
            save(step)
            print(arm, step, round(totals["gpu_event_s"],2), flush=True)
    dump(out / "done.json",dict(arm=arm,total_updates=len(tape),step=len(tape),warm_steps=0,seed=SEED,totals=totals,
      parameters=sum(v.numel() for v in model.parameters()),new_parameters=sum(v.numel() for v in module),
      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
      training_wall_s=time.monotonic()-start,physical_card=int(os.environ["P86_CARD"]),trace_sha256=sha(out/"updates.jsonl")))
    trainx.sample_gpu(f"{arm}:end")
