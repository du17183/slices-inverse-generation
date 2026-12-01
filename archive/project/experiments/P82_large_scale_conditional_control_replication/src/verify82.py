"""Trace every terminal record back to P82 inputs and validate the evidence index."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import re

import numpy as np

from core82 import *
from panels82 import manifest,roster,make_roster
from data45 import START_SHA

ALIGNN_SHA="8cac6193945de611ad9dbfb71b9ebb28a3bdadfd06b9cc409fb34a9c2801e3a6"


@cache
def checkpoint(path,expected):
    assert sha(Path(path))==expected,path


def replay_case(phase,case,conf,rr):
    base=OUT/phase
    d=base/"generation"/case
    metadata=read(d/"done.json")
    assert metadata["weight_sha"]==conf["sha256"] and len(rr)==metadata["count"]
    checkpoint(conf["path"],conf["sha256"])
    load=[x for f in sorted(d.glob("block_*.json")) for x in read(f)["records"]]
    answers=read(base/"analysis"/f"rows_{case}.json")
    ans=Counter()
    for i,(req,g,q) in enumerate(zip(rr,load,answers,strict=True)):
        assert req["candidate_id"]==i==g["candidate_id"] and len(g["token_ids"])==415
        assert req["request_id"]==g["request_id"]==q["request"]
        assert req["rng"]==g["rng_seed"] and req["condition"]==g["condition"] and req["target_system"]==g["target_system"]
        assert g["checkpoint_sha"]==conf["sha256"] and g["temperature"]==conf["temperature"]
        r=read(base/"reconstruction/results"/case/f"{i:04}.json")
        a=read(base/"evaluators/alignn"/case/f"{i:04}.json")
        assert r["sample_id"]==g["sample_id"]==a["sample_id"]==q["id"]
        assert a["weights_sha"]==ALIGNN_SHA and a["prediction"]==q["ALIGNN"]
        assert (r.get("eform_proxy") if q["P0"] is not None else None)==q["P0"]
        if q["reasonable"]:
            s=Path(r["evidence_dir"])/r["structure_json"]
            assert s.stat().st_size>0 and s.with_suffix(".cif").stat().st_size>0
            ans["reasonable"]+=1
        ans["count"]+=1
        ans[q["status"]]+=1
    return ans


def main():
    freeze=("benchmark_source","compute_freeze","data_freeze","evaluation_source","diagnostic_source",
            "method_protocol","heldout_condition_inputs","mechanism_operationalization","feasibility_and_history","selection")
    for f in freeze: verify(OUT/"manifests"/f"{f}.sha256")
    for p in ("common_reference.json","composition_ridge_identity.json","P81_nested_splits.json","P81_supervised_data_manifest.csv"):
        assert sha(OUT/"manifests"/p)==sha(P81/"manifests"/p)
    for i in AUTH["cards"]: assert read(OUT/"manifests"/f"benchmark_{i}.json")["C2_batch"]["weight_sha"]==START_SHA
    grouped={}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for phase in PHASES:
            rr=roster(phase)
            assert make_roster(phase,len(rr))==rr
            verify(OUT/"manifests"/f"{phase}_freeze.sha256")
            cs=manifest(phase)
            ans=Counter()
            for f in [pool.submit(replay_case,phase,k,c,rr) for k,c in cs.items()]:
                ans.update(f.result())
            assert ans["count"]==len(cs)*len(rr)
            with np.load(OUT/phase/"analysis/boot_tapes.npz",allow_pickle=False) as z:
                assert all(z[f"{k}/{m}/{field}"].shape==(BOOT,) for k in cs for m in ("ALIGNN","P0") for field in ("joint","novel","reasonable","unique","hits"))
            grouped[phase]=dict(n_per_case=len(rr),physical_cases=len(cs),counts=ans)
            print("P82 INTEGRITY",phase,ans["count"],flush=True)
    train={}
    for a in arms():
        p=OUT/"training"/a
        receipt=read(p/"done.json")
        _,f=tape(arm_size(a),seed_of(a))
        assert receipt["token_snapshot"]["totals"]["tokens"]==TOKEN_CAP and receipt["token_snapshot"]["step"]==f["step"]
        assert receipt["totals"]["exposures"]==64000 and receipt["n"]==arm_size(a)
        assert {x.stem for x in p.glob("*.pt")}=={*(f"step_{s}" for s in STEPS),"clock","tokens","resume"}
        train[a]=receipt["totals"]
    jobs=read(OUT/"logs/gpu_budget.json")
    assert all(r["status"]==0 and AUTH["cards"][str(r["card"])]==r["uuid"] for r in jobs)
    for i in AUTH["cards"]:
        x=sorted((r for r in jobs if r["card"]==int(i)),key=lambda q:q["wall_start"])
        assert all(a["wall_end"]<=b["wall_start"] for a,b in zip(x,x[1:]))
    assert sum(j["wall_s"] for j in jobs)<=14400
    assert sha(OUT/"dev/analysis/metrics.json")==read(OUT/"manifests/selection.json")["dev_metrics_sha256"]
    for case,c in manifest("test").items():
        if case!="F1":
            x=read(OUT/"diagnostic"/f"{case}.json")
            assert x["sha256"]==c["sha256"] and len(x["rows"])==238
    x=read(OUT/"manifests/decision.json")
    dump(OUT/"manifests/integrity_receipt.json",dict(status="PASS",train=train,panels=grouped,gpu_h=x["gpu_h"],
           cards=sorted({j["card"] for j in jobs}),new_seeds=SEEDS,only_final_P82_outputs=True))

if __name__=="__main__":
    main()
