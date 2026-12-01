"""Verify the sealed artifacts, identical exposure and 300-request replay."""
import argparse
import json
import subprocess
from pathlib import Path

from data45 import *
from readout28 import decode_completion
from stats45 import Equivalences
from io27 import tab


def main():
    for f in ("prereg","execution"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{f}.sha256"],cwd=HERE,check=True)
    for n,h in data(D/"source_lock.json").items():
        assert sha(ROOT/n)==h,n
    stages=data(D/"benchmark_and_budget.json")
    assert sha(D/"schedule.npy")==stages["schedule_sha"]
    roster_=data(D/"roster.json")
    assert len(roster_)==300 and len({r["request_id"] for r in roster_})==300
    ea=(D/"ea_results.json").is_file()
    study=data(D/("ea_results.json" if ea else "base_results.json"))
    if ea:
        assert data(D/"base_results.json")["ea_allowed"]
    trace={}
    arms=[r["arm"] for r in study["metrics"] if r["decode"]=="C0"]
    for a in arms:
        if a in ("M0","M3F"):
            continue
        rec=data(HERE/"runs"/a/"receipt.json")
        assert rec["start_sha"]==START_SHA
        assert rec["updates"]==stages["max_updates"]
        filename=HERE/"runs"/a/"updates.jsonl"
        with filename.open() as stream:
            trace[a]=[json.loads(x) for x in stream]
        assert len(trace[a])==stages["max_updates"]
        for x in trace[a]:
            assert x["future_labels"]==(
                2*x["next_labels"]-3*PLAN["batch"] if a in ("M3","M4") else
                x["next_labels"]-PLAN["batch"] if a=="M3K2" else 0)
        for info in sorted((HERE/"runs"/a).glob("step_*/identities.json")):
            for k,fn in (("model_sha","model.pt"),("optimizer_sha","optimizer.pt")):
                assert sha(info.parent/fn)==data(info)[k],info.parent
    seq=lambda records:[(r["step"],r["input_tokens"],r["next_labels"],r["padded_input_tokens"]) for r in records]
    assert all(seq(v)==seq(trace["M1"]) for v in trace.values())
    n=0
    prefixes=[]
    groups=sorted({r["crystal_group"] for r in roster_})
    for a in arms:
        for mode in ("C0","C2"):
            loc=HERE/"runs"/a/mode
            rr=data(loc/"raw.json")
            ee=data(loc/"outcomes.json")
            assert len(rr)==len(ee)==len(roster_)
            assert not data(loc/"decode_timing.json")["future_heads_called"]
            for arow,r,truth in zip(ee,rr,roster_,strict=True):
                assert arow["request_id"]==r["request_id"]==truth["request_id"]
                assert (truth["condition"],truth["target_system"],truth["rng"])==(r["condition"],r["target_system"],r["rng_seed"])
                body,stop,code=decode_completion(r["raw_token_ids"])
                assert (body or "",stop,code)==(r["slices"],r["first_eos"],r["readout_status"])
                if arow.get("structure_json"):
                    p=Path(arow["evidence_dir"])/arow["structure_json"]
                    assert p.is_file() and p.with_suffix(".cif").is_file()
                if arow["test_match"]:
                    assert not arow["eligible"]
            m=Equivalences(data(loc/"matching.json"),ee,groups)
            for size in (32,128,300):
                u,v=m.unique(m.all & ((1<<size)-1))
                prefixes.append(dict(arm=a,decode=mode,requests=size,reasonable=sum(q["eligible"] for q in ee[:size]),
                     reasonable_unique=u,novel_unique=v,stop_used_for_effects=(size==300)))
            n+=len(rr)
    prefix=D/"fixed_prefixes.csv"
    if not prefix.exists():
        tab(prefix,prefixes)
    assert len(list((HERE/"reports").glob("P45_*")))==17
    receipt=data(D/("ea_gpu_receipt.json" if ea else "base_gpu_receipt.json"))
    assert receipt["status"]=="PASS" and receipt["total_seconds"]<=PLAN["gpu_cap_s"]
    uuid=receipt["card"]["uuid"]
    state=next(q for q in receipt["exit_snapshot"]["cards"] if q["uuid"]==uuid)
    pids=[r for r in receipt["exit_snapshot"]["processes"] if r["uuid"]==uuid]
    dump(D/"verification.json",dict(status="PASS",training_runs=len(trace),evaluation_cells=2*len(arms),requests=n,
          matching_reports=17,checkpoint_ancestry=START_SHA,stages=stages["max_updates"],
          end_gpu_state=state,remaining_gpu_processes=pids))
    print("P45 checksum/model identity/paired tape/first EOS checks passed.",n,flush=True)

if __name__=="__main__":
    main()
