"""Reconstruct only eligible pilot outputs through the unchanged P14 CPU evaluator."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import json
from pathlib import Path
import os
import sys
import time

from audit import P14,P15,read_jsonl

sys.path.insert(0,str(P14/"scripts"))
import evaluate as base

CFG=json.loads((P15/"configs/pilot.json").read_text())


def calculate(item):
    folder,row=item
    base.OUT=Path(folder)
    if row.get("dead_step") is not None:
        return dict(**row,status="CONSTRAINT_DEAD_END",syntax_valid=False,parse_ok=False,native_graph_ok=False,
                    full_reconstruction=False,reasonable=False,relax_converged=None,wall_s=0.)
    return base.calculate(row)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    scratch=P15/"runtime/native_decode"
    scratch.mkdir(exist_ok=False)
    items=[]
    locations={}
    pools=defaultdict(list)
    for b in CFG["blocks"]:
        run=b["run"]
        for arm in CFG["arms"]:
            p=P15/"runs"/run
            target=p/arm/"evaluation"
            target.mkdir(parents=True)
            for n in ("structures","worker_logs"):
                (target/n).mkdir()
            data=read_jsonl(p/f"{arm}.jsonl")
            assert len(data)==CFG["batch"]
            locations[str(target)]=target
            items.extend((str(target),dict(r,decode_this=True)) for r in data)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=12,initializer=base.init,initargs=(str(scratch),)) as ex:
        for arg,value in zip(items,ex.map(calculate,items)):
            pools[arg[0]].append(value)
    wall=time.monotonic()-start
    for name,rows in pools.items():
        target=locations[name]
        status=base.aggregate(rows,target,max(sum(r["wall_s"] for r in rows),1e-8))
        status["decode_seconds_sum"]=status.pop("decode_wall_s")
        status["reasonable_per_sum_seconds_min"]=status.pop("valid_per_min")
        (target/"outcomes.json").write_text(json.dumps(rows,allow_nan=False,indent=2))
        (target/"structure_metrics.json").write_text(json.dumps(status,allow_nan=False,indent=2))
        print(target.parent.parent.name,target.parent.name,status["reasonable"],flush=True)
    (P15/"logs/decode_wall.json").write_text(json.dumps(dict(overall_wall_s=wall,workers=12,requests=len(items)),indent=2))


if __name__=="__main__":
    main()
