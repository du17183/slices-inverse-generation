"""Capture native contexts and front-end times for the locked non-P6 cases."""
import argparse
import gzip
import json
from pathlib import Path
import multiprocessing as mp
import time

import profile_stage2 as old
from p7_common import ROOT,P6,P0,filehash,jsonl,read_json,serial,write_json


def worker(job):
    row,m=job
    outcome,_,data=old.case((row, m|{"prototype":True}))
    return {"id":row["id"],"profile":outcome,"input":data}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cohort",choices=("calibration","validation","independent_hard","paired_48"))
    a=parser.parse_args()
    name=a.cohort
    cohort=read_json(ROOT/"calibration/cohort_manifest.json")[name]
    source={x["id"]:x for x in jsonl(P0/"amfr/profiling/cohort.jsonl")}
    source_p6={x["id"]:x for x in jsonl(P6/"profiling/baseline_raw.jsonl")}
    dest=ROOT/("calibration" if name in ("calibration","validation") else ("independent_hard_cases" if name=="independent_hard" else name))
    output=dest/(name+"_contexts.jsonl.gz")
    tic=time.perf_counter()
    with gzip.open(output,"xt") as f:
        if name=="paired_48":
            snapshots={x["id"]:x["input"] for x in jsonl(P6/"profiling/solver_inputs.jsonl.gz")}
            for r in cohort:
                line={"id":r["id"],"profile":source_p6[r["id"]],"input":snapshots[r["id"]]}
                f.write(json.dumps(line,allow_nan=False,default=serial)+"\n")
        else:
            # P6 exposes a native CPU context capture; this reuses its measurement
            # code without invoking its entrypoint or writing to the P6 directory.
            old.init()
            opts=[(source[r["id"]], r) for r in cohort]
            with mp.get_context("fork").Pool(4,maxtasksperchild=1) as pool:
                for i,result in enumerate(pool.imap(worker,opts,chunksize=1),1):
                    f.write(json.dumps(result,allow_nan=False,default=serial)+"\n")
                    f.flush()
                    if i%8==0:
                        print(name,i,round(time.perf_counter()-tic,2),flush=True)
    records=list(jsonl(output))
    write_json(dest/(name+"_contexts_receipt.json"),{"count":len(records),"input_available":sum(r["input"] is not None for r in records),
         "path":str(output),"sha256":filehash(output),"seconds":time.perf_counter()-tic})
    print(name,len(records),flush=True)


if __name__=="__main__":
    main()

