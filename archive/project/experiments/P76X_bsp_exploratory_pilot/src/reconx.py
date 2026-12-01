"""Resume immutable C2 blocks through the frozen legacy CPU reconstruction."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import slices.core

OUT=Path(__file__).resolve().parents[1]
CASES=("A0","A0-T","A1","A2","A3","A4","A1eq","A2eq","A3eq","A4eq")


def dump(path,data):
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(data,allow_nan=False)+"\n")
    tmp.replace(path)

from pipeline30 import choose_cpus
from reconstruct62 import compute, initializer, result
from watch62 import Workers
from structure_eval import mkdir_output


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("benchmark","formal"))
    args=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    bench=args.phase=="benchmark"
    cases=("benchmark",) if bench else CASES
    n=20 if bench else json.loads((OUT/"configs/execution_lock.json").read_text())["requests_per_case"]
    total=len(cases)*n
    cores=choose_cpus(24,8 if bench else 36)
    scratch=OUT/"reconstruction"/f"attempt_{args.phase}_{time.time_ns()}"
    scratch.mkdir()
    dest=OUT/"reconstruction"/"results"
    known=set()
    tally=Counter()
    for case in cases:
        dst=dest/case
        dst.mkdir(parents=True,exist_ok=True)
        for path in dst.glob("*.json"):
            val=json.loads(path.read_text())
            known.add(val["sample_id"])
            tally[val["status"]]+=1
    done=len(known)
    visited=set()
    start=time.monotonic()
    own_input_deadline=time.monotonic()+(1200 if bench else 7200)
    workers=Workers(cores,initializer,(scratch,),compute,90.,boot_limit=240.)
    try:
        while done<total:
            if len(workers.queue)<120:
                paths=sorted((f for c in cases for f in (OUT/"generation"/c).glob("block_*.json")
                        if f not in visited),key=lambda f:(f.stat().st_mtime_ns,str(f)))
                for tape in paths:
                    visited.add(tape)
                    case=tape.parent.name
                    rows=json.loads(tape.read_text())["records"]
                    rows=[r for r in rows if r["sample_id"] not in known]
                    if not rows:
                        continue
                    place=scratch/case/tape.stem
                    mkdir_output(place)
                    for row in rows:
                        idx=row["candidate_id"]
                        known.add(row["sample_id"])
                        row["evidence_dir"]=str(place)
                        workers.send(dict(row=row,destination=str(place),result_path=str(dest/case/f'{idx:04d}.json')))
                    if len(workers.queue)>=120:
                        break
            for item,kind,val,cpu_s,wall,pid in workers.tick():
                r=result(item,kind,val,cpu_s,wall,pid)
                path=Path(item["result_path"])
                if path.exists():
                    raise FileExistsError(path)
                dump(path,r)
                done+=1
                tally[r["status"]]+=1
                if done%25==0 or done==total:
                    dump(OUT/"reconstruction"/f"{args.phase}_progress.json",dict(n=done,total=total,tally=tally,wall_s=time.monotonic()-start))
                    print("RECONSTRUCT",args.phase,done,total,dict(tally),flush=True)
            if time.monotonic()>own_input_deadline and not workers.queue and not workers.awake() and done<total:
                raise TimeoutError("Final C2 blocks are missing. Saved rows remain resumable.")
    finally:
        workers.close()
    dump(OUT/"reconstruction"/f"{args.phase}_receipt.json",dict(n=done,total=total,counts=tally,wall_s=time.monotonic()-start,
                  n_workers=len(cores),timeout_s=90))
    print("RECONSTRUCTION COMPLETE",args.phase,done,flush=True)


if __name__=="__main__":
    main()
