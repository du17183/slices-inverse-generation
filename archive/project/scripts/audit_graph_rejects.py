"""Replay graph rejects through the frozen checker and capture its exact return branch."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

from slices.core import SLICES

ROOT=Path(__file__).resolve().parents[1]
REASONS={
    496:"Parser rejected during checker",
    504:"Quotient graph cycle count below three",
    511:"One or more nodes not covered by edges",
    520:"At least one translation axis absent from edge support",
    536:"Duplicate edge",
    548:"Translation edge-support sets fail strict comparison",
    558:"Topological embedding basis construction failed",
}


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    d=SLICES(graph_method="econnn",relax_model="none")
    code=SLICES.check_SLICES.__code__
    observations=[]
    for q in sorted((ROOT/"experiments").glob("baseline_*")):
        p=q/"evaluation/raw_reconstruction.jsonl"
        if not p.is_file():
            continue
        for r in map(json.loads,p.read_text().splitlines()):
            if r["status"]!="NATIVE_GRAPH_REJECTED":
                continue
            result=[]
            def trace(frame,event,value):
                if frame.f_code!=code:
                    return None
                if event=="return":
                    result.append((frame.f_lineno,value))
                return trace
            sys.settrace(trace)
            try:
                ok=d.check_SLICES(r["slices"],strategy=4,dupli_check=False)
            finally:
                sys.settrace(None)
            if ok or len(result)!=1 or result[0][0] not in REASONS or result[0][1] is not False:
                raise RuntimeError(f"Reject replay did not match for {q.name}:{r['candidate_id']} {result}")
            line=result[0][0]
            observations.append(dict(run=q.name,request=r["candidate_id"],line=line,reason=REASONS[line]))
    with (ROOT/"reports/graph_reject_audit.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=("run","request","line","reason"))
        w.writeheader(); w.writerows(observations)
    result=dict(n=len(observations),native_graph_rejections=dict(Counter(r["reason"] for r in observations)))
    with (ROOT/"reports/graph_reject_counts.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    main()
