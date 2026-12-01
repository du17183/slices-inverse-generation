"""Run the frozen 16-worker CPU backend only on complete, SHA-verified batches."""
import argparse
from pathlib import Path
import os
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"repositories/SLICES-v4.0.2/src"))
import slices.core

from core39 import DATA,HERE,RUN,digest,dump,read
from pipeline30 import Pipeline,choose_cpus


def main(stage):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    parent=RUN/stage
    waiting=parent/"generation_progress.json"
    finalized=parent/"generation_receipt.json"
    p=Pipeline(HERE/"runtime"/stage,16,32,choose_cpus(0,16))
    started=time.monotonic()
    seen=set()
    clocks=[]
    try:
        while time.monotonic()-started<3600:
            work=read(waiting) if waiting.exists() else []
            for batch in work:
                stamp=batch["raw"]
                if stamp in seen:
                    continue
                path=HERE/stamp
                assert digest(path)==batch["raw_sha"]
                requests=read(path)
                start=time.monotonic()
                assert len(requests)==batch["requests"]
                for row in requests:
                    p.send(path.parent/"endpoint",row)
                complete=p.drain()
                assert {r["sample_id"] for r in complete}=={r["sample_id"] for r in requests}
                dump(path.parent/"outcomes.json",complete)
                charge=dict(arm=batch["arm"],block=batch["block"],task=batch["task"],requests=len(complete),
                            pdf_parse_s=sum(r.get("stage_wall",{}).get("parse_s",0) for r in complete),
                            reconstruct_service_s=sum(r.get("stage_wall",{}).get("reconstruct_s",0) for r in complete),
                            cpu_s=sum(r.get("worker_cpu_s",0) for r in complete),
                            cpu_wall_s=time.monotonic()-start,reasonable=sum(r["reasonable"] for r in complete),
                            outputs=str((path.parent/"outcomes.json").relative_to(HERE)))
                clocks.append(charge)
                dump(parent/"evaluation_progress.json",clocks)
                seen.add(stamp)
                print(stamp,charge["reasonable"],len(complete),round(charge["cpu_wall_s"],1),flush=True)
            if finalized.exists():
                complete=read(finalized)
                if len(complete["batches"])==len(seen):
                    dump(parent/"evaluation_receipt.json",dict(workers=16,cpu_ids=choose_cpus(0,16),
                         hot_wall_s=time.monotonic()-started,warmup_seconds=p.warm_seconds,batches=clocks))
                    return
            held=DATA/(stage+"_held.json")
            if held.exists() and read(held)["exit"]:
                raise RuntimeError("Generation STOP; kept prior output batches")
            time.sleep(2)
        raise TimeoutError("P39 60-minute CPU reconstruction hard limit")
    finally:
        p.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",default="pilot_v1_s42",nargs="?")
    main(parser.parse_args().stage)
