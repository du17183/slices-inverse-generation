"""Stream the unchanged P14 CPU evaluation and instrument its phases."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from core import HERE, ROOT, PLAN, TASKS, dump

sys.path.insert(0,str(ROOT/"scripts"))
import evaluate as p14

PER_REQUEST={}
STAGES=("parse_s","graph_s","reconstruct_s","syntax_s")


def cases():
    for task in TASKS:
        for seed in PLAN["stages"]["train_seeds"]:
            arms=PLAN["stages"]["main_arms"]+(["M4"] if task=="joint" else [])
            for arm in arms:
                for decoder in PLAN["decoders"]:
                    for i in range(PLAN["sample_count"]//PLAN["sample_batch"]):
                        yield task,seed,arm,decoder,i


def result_path(key):
    task,seed,arm,decoder,i=key
    return HERE/"runs"/task/str(seed)/arm/"generation"/f"{decoder}_{i}"


def input_rows(path):
    return [json.loads(x) for x in path.with_suffix(".jsonl").read_text().splitlines()]


def mkdir_output(directory):
    directory.mkdir(parents=True)
    for q in ("structures","worker_logs"):
        (directory/q).mkdir()


def init(root):
    p14.init(str(root))
    d=p14.DECODER
    def instrument(func,stage,omit_in_graph=False):
        def measured(*args,**kwargs):
            if omit_in_graph and PER_REQUEST.get("checking"):
                return func(*args,**kwargs)
            start=time.monotonic()
            if stage=="graph_s":
                PER_REQUEST["checking"]=True
            try:
                return func(*args,**kwargs)
            finally:
                PER_REQUEST[stage]+=time.monotonic()-start
                if stage=="graph_s":
                    PER_REQUEST["checking"]=False
        return measured
    d.from_SLICES=instrument(d.from_SLICES,"parse_s",True)
    d.check_SLICES=instrument(d.check_SLICES,"graph_s")
    d.to_structures=instrument(d.to_structures,"reconstruct_s")
    p14.syntax=instrument(p14.syntax,"syntax_s")


def calculate(item):
    output, row=item
    PER_REQUEST.clear()
    PER_REQUEST.update({k:0. for k in STAGES})
    p14.OUT=Path(output)
    rng=row["rng_seed"]+row["candidate_id"]
    np.random.seed(rng)
    random.seed(rng)
    row=dict(row,decode_this=True)
    if row["dead_step"] is not None:
        r=dict(row,status="CONSTRAINT_DEAD_END",syntax_valid=False,parse_ok=False,native_graph_ok=False,
               full_reconstruction=False,reasonable=False,relax_converged=None,wall_s=0.)
    else:
        r=p14.calculate(row)
    return dict(r,stage_wall={k:PER_REQUEST[k] for k in STAGES})


def evaluate():
    pending=set(cases())
    workers=PLAN["reference_cpu_workers"]
    scratch=HERE/"runtime/structure"
    scratch.mkdir()
    start=time.monotonic()
    by_dir={}
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(scratch,)) as pool:
        while pending or by_dir:
            for key in sorted(pending):
                p=result_path(key)
                if not p.with_suffix(".jsonl").is_file():
                    continue
                out=p/"evaluation"
                mkdir_output(out)
                rows=input_rows(p)
                assert len(rows)==PLAN["sample_batch"]
                by_dir[out]=[pool.submit(calculate,(str(out),row)) for row in rows]
                pending.remove(key)
            finished=[k for k,fs in by_dir.items() if all(f.done() for f in fs)]
            for directory in finished:
                rows=[f.result() for f in by_dir.pop(directory)]
                dump(directory/"outcomes.json",rows)
                print(str(directory.relative_to(HERE)),sum(x["reasonable"] for x in rows),flush=True)
            if not finished:
                status=HERE/"logs/formal_exit.txt"
                if pending and status.is_file() and status.read_text().strip()!="0 0":
                    raise RuntimeError(f"Incomplete GPU output, retained pending {len(pending)} batches")
                time.sleep(2)
    dump(HERE/"data/full_evaluation_wall.json",dict(workers=workers,wall_s=time.monotonic()-start))


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    evaluate()
