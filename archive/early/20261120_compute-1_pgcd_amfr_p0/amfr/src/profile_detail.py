"""Independent CPU timing dissection of the same native SLI2Cry stages."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import stage12

P = stage12.ROOT / "amfr/profiling"


def state_identity(record):
    return hashlib.sha256(json.dumps([record.get("stage1"),record.get("stage2")],
                                     sort_keys=True,separators=(",",":")).encode()).hexdigest()


def init():
    stage12.init()
    native=stage12.DECODER
    for name in ("get_uncovered_pair","get_uncovered_pair_lj","get_covered_pair_lj","convert_graph"):
        setattr(native,name,stage12.timed(getattr(native,name),name))
    for name in ("simple_cycle_basis","get_lattice_basis","get_cocycle_basis","get_metric_tensor"):
        setattr(stage12.core.Net,name,stage12.timed(getattr(stage12.core.Net,name),name))
    stage12.core.run_gfnff_helper=stage12.timed(stage12.core.run_gfnff_helper,"run_gfnff_helper")


def worker(sample):
    r=stage12.run(sample)
    return {k:r[k] for k in ("id","split","status","timings","wall_seconds")} | {
        "stage_geometry_sha256":state_identity(r), "exception":r.get("exception")}


def main():
    tic=time.perf_counter()
    a=list(map(json.loads,(P/"cohort.jsonl").open()))
    before={r["id"]:state_identity(r) for r in map(json.loads,(P/"full_stage12.jsonl").open())}
    with (P/"CPU_component_detail.jsonl").open("x") as f, ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,r in enumerate(pool.map(worker,a),1):
            r["stage_geometry_matches_first_run"]=(r["stage_geometry_sha256"]==before[r["id"]])
            f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush()
            if i%50==0:
                print(i,"rows",time.perf_counter()-tic,flush=True)


if __name__=="__main__":
    main()
