"""Rerun the original cold calibration and preserve the input-coordinate entropies."""
from pathlib import Path
import os
import time

import numpy as np
import torch

from architecture86 import build
from common88 import P86, ROOT, read, dump, sha
from data45 import START, START_SHA, batch
from entropy86 import assign
import core82
import trainx

@torch.inference_mode()
def run():
    d = ROOT / "manifests"
    reference_file = P86 / "manifests/adam_depths.npy"
    historical = read(P86 / "manifests/adam_entropy.json")
    assert sha(reference_file) == historical["depth_sha256"]
    assert sha(START) == START_SHA == historical["frozen_sha"]
    assert sha(core82.P81 / "manifests/D20000_rows.json") == historical["input_D20000"]
    trainx.OUT = ROOT
    trainx.bind()
    trainx.sample_gpu("p88_calibration_start")
    model = build("MLE").base.cuda().eval()
    torch.set_num_threads(1)
    rows = core82.rows(20000)
    ent = []
    gpu_s = transfer_s = cpu_pack_s = 0.
    start = time.monotonic()
    for i in range(0, len(rows), 64):
        trainx.budget()
        host = time.monotonic()
        x, y, _, p, s, _ = batch(rows[i:i+64])
        lengths = y.ne(-100).sum(1).tolist()
        cpu_pack_s += time.monotonic() - host
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        h = model(x.cuda(), prop=p.cuda(), sym=s.cuda())[0].float().log_softmax(-1)
        entropy = -(h*h.exp()).sum(-1)
        b.record()
        transfer = time.monotonic()
        e = entropy.cpu().numpy()
        transfer_s += time.monotonic() - transfer
        gpu_s += a.elapsed_time(b)/1000
        ent.extend(v[:n] for v,n in zip(e,lengths,strict=True))
        if i % 2048 == 0:
            print("ENTROPY", i, flush=True)
    host = time.monotonic()
    depth, threshold, avg = assign(ent)
    ref = np.load(reference_file, allow_pickle=False)
    matrix = np.full(ref.shape, np.nan, dtype=np.float32)
    for i, v in enumerate(ent):
        matrix[i,:len(v)] = v
    cpu_assign_s = time.monotonic() - host
    out = d / "P88_cold_calibration.npz"
    tmp = out.with_suffix(".partial")
    host = time.monotonic()
    with tmp.open("wb") as f:
        np.savez_compressed(f, full_vocab_entropy=matrix, recalculated_depth=depth)
    tmp.replace(out)
    io_s = time.monotonic() - host
    receipt = dict(n=len(rows), joint_forwards=(len(rows)+63)//64, threshold=threshold, historical_threshold=historical["threshold"],
                   average_group_length=avg, depth_differences=int(np.count_nonzero(ref!=depth)),
                   original_depth_sha256=historical["depth_sha256"], output_sha256=sha(out),
                   cuda_forward_entropy_and_h2d_s=gpu_s, cpu_pack_s=cpu_pack_s, cpu_assign_s=cpu_assign_s,
                   host_transfer_wait_s=transfer_s, write_s=io_s, loop_and_save_s=time.monotonic()-start,
                   cuda_clocks_overlap_with_host_wait=True, train_only=True, authoritative_mask="historical")
    dump(d / "P88_cold_calibration_receipt.json", receipt)
    trainx.sample_gpu("p88_calibration_end")
    print("COLD COMPLETE", receipt, flush=True)
