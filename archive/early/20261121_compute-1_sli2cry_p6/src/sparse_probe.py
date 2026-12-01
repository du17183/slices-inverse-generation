"""Microbench CSR vs dense maps for the indexed, vectorized objective."""
from copy import copy
import csv
import gzip
import json
import time

import numpy as np
from scipy.sparse import csr_matrix

from geometry import GeometryObjective
from paired_optimize import arguments
from profile_stage2 import ROOT, CONFIG


def time_objective(fn,points,repeats):
    start=time.perf_counter()
    for _ in range(repeats):
        for x in points:
            fn(x)
    return (time.perf_counter()-start)*1e6/(repeats*len(points))


def main():
    with gzip.open(ROOT/"profiling/solver_inputs.jsonl.gz","rt") as f:
        snapshots=[json.loads(line) for line in f]
    output=[]
    for sample in snapshots:
        saved=sample["input"]
        dense=GeometryObjective(arguments(saved))
        start=time.perf_counter()
        sparse=copy(dense)
        sparse.t=csr_matrix(dense.t)
        sparse.pt=csr_matrix(dense.pt)
        setup_s=time.perf_counter()-start
        rng=np.random.default_rng(CONFIG["seed"]+int(sample["id"].split("-")[-1]))
        lo,hi=np.asarray(saved["kwargs"]["bounds"]).T
        points=np.vstack([np.clip(saved["start"],lo,hi), saved["end"],
                          lo+(hi-lo)*rng.uniform(.1,.9,(6,len(lo)))])
        err=[abs(dense.vector(x)-sparse.vector(x))/max(1.,abs(dense.vector(x))) for x in points]
        if max(err)>1e-10:
            raise RuntimeError(f"CSR change in indexed objective on {sample['id']}")
        dense_time=time_objective(dense.vector,points,80)
        sparse_time=time_objective(sparse.vector,points,80)
        output.append({"id":sample["id"],"dimension":len(lo),"n_atoms":dense.n,"t_density":sparse.t.nnz/dense.t.size,
                       "dense_us_per_call":dense_time,"sparse_us_per_call":sparse_time,
                       "csr_setup_s":setup_s,"max_normed_value_error":max(err)})
    with (ROOT/"optimization/sparse_vectorization.csv").open("x",newline="") as out:
        w=csv.DictWriter(out,fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    print("count",len(output),"median CSR / dense",np.median([r["sparse_us_per_call"]/r["dense_us_per_call"] for r in output]),
          "max_error",max(r["max_normed_value_error"] for r in output))


if __name__=="__main__":
    main()

