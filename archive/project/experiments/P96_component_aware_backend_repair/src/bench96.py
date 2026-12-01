"""Isolate time and RSS for comparable old, P75 and P96 graph operations."""
from collections import Counter
from contextlib import redirect_stdout,redirect_stderr
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from time import monotonic,process_time
import io
import sys

import numpy as np
from slices.core import SLICES
from evidence96 import D,M,P,cpu,dump,read,rows,emit,usage
from matrix_solver import reproduce_legacy
from reconstruction_backend import ReconstructionBackend


def original():
    parser=SLICES(relax_model="none")
    def run(raw, seed):
        parser.from_SLICES(raw,strategy=4,fix_duplicate_edge=True)
        np.random.seed(seed)
        out=reproduce_legacy(parser)
        return "MATRIX_SHAPE_ERROR" if out["error"] else "ARC_OPERATION_RETURNED"
    return run


def previous():
    spec=spec_from_file_location("frozen_comp_p75",P[75]/"src/component_reconstructor.py")
    m=module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    p=m.ComponentAwareReconstructor()
    def run(raw,seed):
        return p.reconstruct(raw,seed=seed,sample_id="benchmark")["status"]
    return run


def current():
    p=ReconstructionBackend()
    def run(raw,seed):
        return p.reconstruct(raw,seed=seed)["status"]
    return run


def main(mode):
    cpu()
    start,c=monotonic(),process_time()
    a=read(P[74]/"periodic_graph/disconnected_145.json")
    run={"original":original,"P75":previous,"P96":current}[mode]()
    out=[]
    for i,r in enumerate(a):
        st=monotonic()
        pc=process_time()
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            v=run(r["original_slices"],7441+i)
        out.append(dict(id=r["sample_id"],status=v,nodes=r["nodes"],edges=r["edges"],components=r["matrix_components"],
                        **usage(st,pc)))
    emit(D/f"benchmark_{mode}.csv",out)
    use=usage(start,c)
    times=np.asarray([r["wall_s"] for r in out])
    dump(M/f"bench_{mode}.json",dict(n=len(times),mean_s=float(times.mean()),p50_s=float(np.median(times)),p95_s=float(np.quantile(times,.95)),
          max_s=float(times.max()),mean_cpu_s=float(np.mean([r["cpu_s"] for r in out])),status=Counter(r["status"] for r in out),**use))


if __name__=="__main__":
    main(sys.argv[1])
