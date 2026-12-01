"""Shared frozen structure matching and paired set statistics, never reads test during selection."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import time

import analyze77
import match79 as statx

from common79 import ARMS, OPTIONS, OUT, arm_manifest,dump,load_training,phase,read,roster
from pymatgen.core import Composition
import numpy as np

N=0
ROOT=None
ROSTER=()


def local_link(key):
    statx.match_once(key,N)
    file=ROOT/"statistics"/f"rows_{key}.json"
    rows=read(file)
    assert [r["request"] for r in rows]==[q["request_id"] for q in ROSTER]
    return rows,[ROOT/"reconstruction"/"results"/key/f"{i:04}.json" for i in range(N)]


def init():
    for q in analyze77.raw_references().values():
        statx.BANK[q["formula"]].append(q)
    canonical={r["Group_ID"]:r for r in analyze77.records(analyze77.CA)}
    for split in ("train","val","test"):
        for s in analyze77.records(analyze77.P27/"data_manifest"/f"A_{split}.csv"):
            r=canonical[s["Group_ID"]]
            assert s["CIF_SHA256"]==r["CIF_SHA256"]
            formula=Composition(r["Composition"]).reduced_formula
            analyze77.LOCAL[formula].append(dict(group=s["Group_ID"],label=split,energy=float(s["Energy"]),
                                             cif=r["CIF"],slices=s["SLICES"]))


def work(key):
    info=read(ROOT/"configs/cases.json")[key]
    mode=ARMS[info["arm"]][2] if info["arm"] in ARMS else "D100"
    step=info["step"]
    train,tape=load_training(mode)
    counts=np.bincount(tape[:step].ravel(),minlength=len(train))
    mapping={r["group"]:0 for r in load_training("D100")[0]}
    mapping.update({r["group"]:int(n) for r,n in zip(train,counts,strict=True)})
    analyze77.FREQUENCY[step]=mapping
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
    analyze77.statx=statx
    statx.OUT=ROOT
    statx.DESIGN=dict(bootstrap_reps=config["boot_reps"],bootstrap_seed=config["boot_seed"])
    analyze77.link_rows=local_link
    remaining=[k for k in keys if not (ROOT/"analysis"/f"graph_{k}.json").exists()]
    if remaining:
        init()
        with ProcessPoolExecutor(max_workers=10) as pool:
            list(pool.map(work,remaining))
    run_start=time.monotonic()
    metadata={}
    tapes={}
    for key in keys:
        r=read(ROOT/"analysis"/f"rows_{key}.json")
        metadata[key],tapes[key]=analyze77.arm(r,key)
        q=metadata[key]
        q["actually_exposed_train_pp"]=100*sum(
            any(w["training_draws_through_step"]>0 for w in x["train_matches"]) for x in r)/N
        q["cpu_worker_s"]=sum(x["cpu_s"] for x in r)
        q["match_wall_s"]=read(ROOT/"analysis"/f"match_time_{key}.json")["wall_s"]
        batch=read(ROOT/"generation"/key/"done.json")
        q["generate_s"]=sum(z["held_segment_s"] for z in batch["timings"])
        q["generate_event_s"]=sum(z["gpu_event_s"] for z in batch["timings"])
        q["load_and_decode_wall_s"]=batch["wall_s"]
        assert q["n"]==N
    dump(ROOT/"analysis/metrics.json",metadata)
    pairs=(("A3","A1"),("A4","A2"),("A4","B2"),("B4","B2"),("A4","A3"),("B4","B3"),("B3","B1"),
           ("A1","B1"),("A2","B2"),("A3","B3"),("A4","B4"))
    if panel=="test":
        owners={k:v["case"] for k,v in read(OUT/"manifests/test_arms.json").items()}
        pairs+=tuple((k,f) for k in ARMS for f in ("F0","F1"))
        delta={f"{a} - {b}":comparison(owners[a],owners[b],metadata,tapes) for a,b in pairs}
        dump(ROOT/"analysis/pairwise_bootstrap.json",delta)
    if panel=="comparability":
        panels=read(OUT/"manifests/compute_arms.json")
        delta={kind:{f"{a} - {b}":comparison(owners[a],owners[b],metadata,tapes) for a,b in pairs}
               for kind,owners in panels.items()}
        dump(ROOT/"analysis/pairwise_bootstrap.json",delta)
    dump(ROOT/"analysis/cpu_receipt.json",dict(n=N,cases=len(keys),summarize_s=time.monotonic()-run_start))
    print("METRICS",panel,N,len(keys),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("dev","test","comparability"))
    run(p.parse_args().panel)
