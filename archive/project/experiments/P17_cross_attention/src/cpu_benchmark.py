"""Measure a paired fixed candidate set with 1 and 24 CPU workers."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

from core import HERE, PLAN, dump
from structure_eval import calculate, cases, init, input_rows, mkdir_output, result_path


def benchmark(workers, items):
    scratch=HERE/f"runtime/bench_{workers:02d}"
    scratch.mkdir()
    jobs=[]
    for key, rows in items:
        task,seed,arm,decoder,_=key
        directory=HERE/"data"/f"benchmark_{workers:02d}"/task/str(seed)/arm/decoder
        mkdir_output(directory)
        jobs.extend((str(directory),row) for row in rows)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(scratch,)) as pool:
        results=list(pool.map(calculate,jobs))
    elapsed=time.monotonic()-start
    dump(HERE/"data"/f"benchmark_{workers:02d}.json",dict(workers=workers,wall_s=elapsed,results=results))
    print(workers,len(jobs),elapsed,flush=True)
    return results


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    items=[(key,input_rows(result_path(key))[:2]) for key in cases() if key[-1]==0]
    assert len(items)==78
    a=benchmark(1,items)
    b=benchmark(PLAN["reference_cpu_workers"],items)
    keys=("sample_id","native_graph_ok","full_reconstruction","reasonable")
    matches=sum(all(x[k]==y[k] for k in keys) for x,y in zip(a,b,strict=True))
    dump(HERE/"data/benchmark_comparison.json",dict(n=len(a),match=matches))
