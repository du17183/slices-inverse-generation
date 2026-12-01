"""Account for all P73 failed C2 requests and check the archived P75 EOS replays."""
from collections import Counter
from contextlib import redirect_stdout,redirect_stderr
import csv
import gzip
import io
import json
import os
from pathlib import Path
from time import monotonic,process_time

from evidence96 import D,M,P,R, cpu,hash_text,digest,dump,emit,ident,read,rows,usage,load_verified
from reconstruction_backend import ReconstructionBackend
from replay95 import copies
from guarded_cpu96 import GeometryDeadline


def main():
    start,c=monotonic(),process_time()
    cpu()
    copies()
    load_verified(P[73],["manifests/C0_C2_original_outcomes.jsonl.gz"])
    load_verified(P[75],["eos_patch/replay_34.json"])
    t=[r for r in rows(P[73]/"reports/P73_per_request_failure_attribution.csv")
       if r["arm"]=="C2" and r["first_failure"]!="PASS"]
    assert len(t)==253
    with gzip.open(P[73]/"manifests/C0_C2_original_outcomes.jsonl.gz","rt") as stream:
        history={r["sample_id"]:r for r in map(json.loads,stream) if r["arm"]=="C2"}
    family={r["sample_id"]:r for r in rows(R/"P96_component_family_results.csv") if r["edition"]=="P74"}
    assert len(family)==145
    rt=D/"old_geometry_worker"
    rt.mkdir(exist_ok=True)
    engine=ReconstructionBackend()
    previous=read(M/"older_watchdog_interruption.json")
    out=[]
    with GeometryDeadline(rt) as supervisor:
        for r in t:
            id=r["sample_id"]
            old=history[id]
            folder=D/"older_p73_failures"/ident(id)[:20]
            mode="P96_NATIVE_OR_GEOMETRY"
            if id in family:
                p=Path(family[id]["path"])
                prior=read(p)
                new=dict(status=prior["status"],family=True,cif=None,input_sha256=prior["input_sha256"],receipt=str(p))
                mode="VERIFIED_P74_P96_FAMILY"
            else:
                archived=folder/"receipt.json"
                if archived.is_file():
                    new=read(archived)
                    assert new["input_sha256"]==hash_text(old["slices"] or "")
                elif id==previous["id"]:
                    new=dict(status="TIMEOUT",cif=None,input_sha256=hash_text(old["slices"] or ""),timeout_receipt=previous)
                    dump(archived,new)
                else:
                    buff=io.StringIO()
                    with redirect_stdout(buff),redirect_stderr(buff):
                        new=engine.reconstruct(old["slices"] or "",seed=old["rng_seed"]+old["candidate_id"],
                                    required_eos=old["first_eos"] is not None)
                    folder.mkdir(parents=True,exist_ok=True)
                    if new["status"]=="UNDERDETERMINED" and len(new["components"])==1:
                        new=supervisor.call(old["slices"],old["rng_seed"]+old["candidate_id"],old["candidate_id"],folder)
                        mode="HARD_DEADLINE_CPU_GEOMETRY"
                    dump(archived,new)
                    (folder/"process.log").write_text(buff.getvalue())
                new["receipt"]=str(archived)
            out.append(dict(sample_id=id,request_id=r["request_id"],old_first_failure=r["first_failure"],old_status=old["status"],
                             input_sha256=new["input_sha256"],new_status=new["status"],unique_cif=bool(new["cif"]),mode=mode,
                             p96_receipt=new["receipt"]))
    emit(R/"P96_p73_failure_regression.csv",out)
    patched=read(P[75]/"eos_patch/replay_34.json")
    assert len(patched)==34 and {r["id"] for r in patched}=={r["sample_id"] for r in t if r["first_failure"]=="S1"}
    eos=[]
    # The stored P75 patch inputs are a separate graph-only contract.
    graph_intake=ReconstructionBackend()
    for e in patched:
        h=history[e["id"]]
        raw=e.get("slices") or ""
        y=graph_intake.reconstruct(raw,seed=h["rng_seed"]+h["candidate_id"],
                                    required_eos=e["first_eos"] is not None)
        eos.append(dict(sample_id=e["id"],source="P75_SEPARATE_PATCHED_INPUT",patched_slices_sha256=y["input_sha256"],
                        original_no_EOS_P96="INVALID_STRUCTURE",P75_status=e["status"],P75_native=e["native"],
                        P96_native=y["native_pass"],P96_graph_only_status=y["status"]))
    emit(R/"P96_p75_eos_regression.csv",eos)
    dump(M/"older_history_summary.json",dict(n=253,p74_subset=145,transition=Counter(r["new_status"] for r in out),
           old_first_failure=Counter(r["old_first_failure"] for r in out),p75_n=34,p75_status=Counter(r["P96_graph_only_status"] for r in eos),
           p75_native=Counter(str(r["P96_native"]) for r in eos),**usage(start,c)))


if __name__=="__main__":
    main()
