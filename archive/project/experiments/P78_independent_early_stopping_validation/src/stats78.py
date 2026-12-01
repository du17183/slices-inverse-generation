"""Shared frozen structure matching and paired set statistics, never reads test during selection."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import time

import analyze77
import statx

from common78 import OUT,arm_manifest,dump,phase,read,roster

N=0
ROOT=None
ROSTER=()


def local_link(key):
    statx.match_once(key,N)
    file=ROOT/"statistics"/f"rows_{key}.json"
    rows=read(file)
    assert [r["request"] for r in rows]==[q["request_id"] for q in ROSTER]
    return rows,[ROOT/"reconstruction"/"results"/key/f"{i:04}.json" for i in range(N)]


def work(key):
    start=time.monotonic()
    result=analyze77.augmented(key)
    dump(ROOT/"analysis"/f"match_time_{key}.json",dict(wall_s=time.monotonic()-start))
    return result


def comparison(key,base,metadata,tapes):
    q,r=metadata[key],metadata[base]
    return {m:{v:statx.compare([q["metrics"][m][v],r["metrics"][m][v]],
                             [tapes[key][m][v],tapes[base][m][v]])
              for v in ("joint","novel","reasonable","unique","hits")}
            for m in ("ALIGNN","P0")}


def run(panel):
    global N,ROOT,ROSTER
    ROOT=phase(panel)
    ROSTER=roster(panel)
    N=len(ROSTER)
    keys=list(arm_manifest(panel))
    config=read(OUT/"configs/execution_lock.json")
    analyze77.OUT=ROOT
    statx.OUT=ROOT
    statx.DESIGN=dict(bootstrap_reps=config["triangle_bootstrap_reps"],bootstrap_seed=config["bootstrap_seed"])
    analyze77.link_rows=local_link
    remaining=[k for k in keys if not (ROOT/"analysis"/f"graph_{k}.json").exists()]
    if remaining:
        analyze77.init()
        with ProcessPoolExecutor(max_workers=10) as pool:
            list(pool.map(work,remaining))
    run_start=time.monotonic()
    metadata={}
    tapes={}
    for key in keys:
        r=read(ROOT/"analysis"/f"rows_{key}.json")
        metadata[key],tapes[key]=analyze77.arm(r,key)
        q=metadata[key]
        q["cpu_worker_s"]=sum(x["cpu_s"] for x in r)
        q["match_wall_s"]=read(ROOT/"analysis"/f"match_time_{key}.json")["wall_s"]
        batch=read(ROOT/"generation"/key/"done.json")
        q["generate_s"]=sum(z["held_segment_s"] for z in batch["timings"])
        q["generate_event_s"]=sum(z["gpu_event_s"] for z in batch["timings"])
        q["load_and_decode_wall_s"]=batch["wall_s"]
        assert q["n"]==N
    dump(ROOT/"analysis/metrics.json",metadata)
    if panel=="test":
        link=read(OUT/"manifests/test_arms.json")
        owners={k:v["case"] for k,v in link.items()}
        pairs=(("BSP","Frozen"),("BSP","K2"),("BSP","BSP-Shuffled"),
               ("BSP","MLE"),("BSP","Frozen-T"),("K2","Frozen"))
        if "Matched-Shuffled" in owners:
            pairs+=(("BSP","Matched-Shuffled"),)
        if "Historic-BSP500" in owners:
            pairs+=(("Historic-BSP500","Frozen"),("Historic-BSP500","K2"))
        if "Historic-K2-1000" in owners:
            pairs+=(("BSP","Historic-K2-1000"),)
        if "Historic-BSP500" in owners and "Historic-K2-1000" in owners:
            pairs+=(("Historic-BSP500","Historic-K2-1000"),)
        delta={f"{a} - {b}":comparison(owners[a],owners[b],metadata,tapes) for a,b in pairs}
        dump(ROOT/"analysis/pairwise_bootstrap.json",delta)
    dump(ROOT/"analysis/cpu_receipt.json",dict(n=N,cases=len(keys),summarize_s=time.monotonic()-run_start))
    print("METRICS",panel,N,len(keys),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("dev","test"))
    run(p.parse_args().panel)
