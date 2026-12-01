"""Compute independently calibrated guards without accessing evaluation endpoints."""
import json

import numpy as np

from optimizer import GeometryGuard
from p7_common import ROOT,P0,Stage2,filehash,jsonl,read_json,write_json


def source_rows():
    return {s["id"]:s for s in jsonl(P0/"amfr/profiling/cohort.jsonl")}


def main():
    opts=read_json(ROOT/"sgal/configs/benchmark.json")
    spec=read_json(ROOT/"calibration/cohort_manifest.json")["calibration"]
    raw=source_rows()
    src=ROOT/"calibration/calibration_contexts.jsonl.gz"
    contexts={row["id"]:row for row in jsonl(src)}
    contrast=[]
    for r in spec:
        sid=r["id"]
        snapshot=contexts[sid]["input"]
        if snapshot is None:
            raise RuntimeError("Calibration source missing: "+sid)
        ctx=Stage2(snapshot, raw[sid]["SLICES"])
        guard=GeometryGuard(ctx)
        tx=guard.measure(np.asarray(snapshot["end"]))
        contrast.append({"id":sid, "formula_group":r["chemistry_group"],
                         "native_initial":guard.measure(ctx.x0), "native_terminal":tx})
    assert len(contrast)==32
    vals=np.array([b["native_terminal"]["ratio"] for b in contrast])
    fit={"ratio_floor":float(np.clip(.85*np.quantile(vals,.05),.25,.75))}
    for k in ("bond_norm","angle_norm"):
        fit[k]=float(max(.05,1.25*np.quantile([b["native_terminal"][k] for b in contrast],.95)))
    out={"contract_sha256":filehash(ROOT/"sgal/configs/benchmark.json"), "cal_input_sha256":filehash(src),
         "cohort_sha256":filehash(ROOT/"calibration/cohort_manifest.json"),"fit":fit,"cases":contrast,
         "settings":opts["quality"]}
    write_json(ROOT/"calibration/threshold_lock.json",out)
    print(fit,flush=True)


if __name__=="__main__":
    main()

