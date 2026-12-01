"""Build shared paired request-batch tapes for the nine trained arms and Frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
import analyze77
import match79
import stats79
from common80 import ARMS,BOOT,BOOT_SEED,OUT,dump,read,training
from panel80 import PHASES,phase_manifest,phase_roster

ROOT=None
ROSTER=None
CONFIG=None


def worker(case):
    q=CONFIG[case]
    before=time.monotonic()
    reference, _=training("13")
    counts={r["group"]:0 for r in reference}
    if q["arm"] in ARMS:
        sub,t=training(q["arm"])
        draws=np.bincount(t[:q["step"]].ravel(),minlength=len(sub))
        counts.update({v["group"]:int(x) for v,x in zip(sub,draws,strict=True)})
    analyze77.FREQUENCY[q["step"]]=counts
    analyze77.augmented(case)
    dump(ROOT/"analysis"/f"cpu_time_{case}.json",dict(wall_s=time.monotonic()-before))


def run(phase):
    global ROOT,ROSTER,CONFIG
    ROOT=OUT/phase
    ROSTER=phase_roster(phase)
    CONFIG=phase_manifest(phase)
    stats79.ROOT=ROOT
    stats79.N=len(ROSTER)
    stats79.ROSTER=ROSTER
    analyze77.OUT=ROOT
    analyze77.statx=match79
    match79.OUT=ROOT
    analyze77.link_rows=stats79.local_link
    match79.DESIGN=dict(bootstrap_reps=BOOT,bootstrap_seed=BOOT_SEED)
    remaining=[p for p in CONFIG if not (ROOT/"analysis"/f"cpu_time_{p}.json").exists()]
    if remaining:
        stats79.init()
        with ProcessPoolExecutor(max_workers=12) as pool:
            list(pool.map(worker,remaining))
    metadata={}
    tapes={}
    t=time.monotonic()
    for c in CONFIG:
        rows=read(ROOT/"analysis"/f"rows_{c}.json")
        assert [r["request"] for r in rows]==[r["request_id"] for r in ROSTER]
        result,boot=analyze77.arm(rows,c)
        done=read(ROOT/"generation"/c/"done.json")
        assert done["count"]==result["n"]==len(ROSTER)
        for method in ("ALIGNN","P0"):
            for metric,a in boot[method].items():
                tapes[f"{c}/{method}/{metric}"]=a
        n=result["n"]
        result.update(exposed_matches_pct=100*sum(any(q["training_draws_through_step"]>0 for q in r["train_matches"]) for r in rows)/n,
            cpu_worker_s=sum(x["cpu_s"] for x in rows),gpu_decode_s=sum(x["held_segment_s"] for x in done["times"]),
            gpu_event_s=sum(x["gpu_event_s"] for x in done["times"]),
            gpu_load_and_decode_s=done["wall_s"],match_wall_s=read(ROOT/"analysis"/f"cpu_time_{c}.json")["wall_s"])
        metadata[c]=result
    p=ROOT/"analysis/boot_tapes.npz"
    tmp=p.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**tapes)
    tmp.replace(p)
    dump(ROOT/"analysis/metrics.json",metadata)
    dump(ROOT/"analysis/cpu_receipt.json",dict(cases=len(CONFIG),requests_per_case=len(ROSTER),wall_s=time.monotonic()-t))
    print("METRICS",phase,len(ROSTER),len(CONFIG),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=PHASES)
    run(p.parse_args().phase)
