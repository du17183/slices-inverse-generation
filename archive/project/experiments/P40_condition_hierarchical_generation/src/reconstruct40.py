"""Reconstruct each frozen conditional cohort using the existing P30 pipeline."""
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"repositories/SLICES-v4.0.2/src"))
import slices.core

from core40 import DATA,HERE,RUN,digest,dump,read
from pipeline30 import Pipeline,choose_cpus


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    stamps=set()
    events=[]
    since=time.monotonic()
    cpus=choose_cpus(0,24)
    assert len(cpus)==24
    pipeline=Pipeline(HERE/"runtime/reconstruction",24,40,cpus)
    try:
        while time.monotonic()-since<3600:
            src=DATA/"generation_progress.json"
            r=read(src) if src.is_file() else []
            for entry in r:
                file=HERE/entry["path"]
                if file in stamps:
                    continue
                assert digest(file)==entry["sha256"]
                raw=read(file)
                assert len(raw)==128
                dest=file.parent/"evaluation"
                start=time.monotonic()
                for row in raw:
                    pipeline.send(dest,row)
                result=pipeline.drain()
                assert len(result)==128 and {r["sample_id"] for r in raw}=={r["sample_id"] for r in result}
                dump(file.parent/"outcomes.json",result)
                stamps.add(file)
                record=dict(mode=entry["mode"],label=entry["label"],outcome=str((file.parent/"outcomes.json").relative_to(HERE)),
                            reasonable=sum(r["reasonable"] for r in result),service_seconds=sum(r["worker_cpu_s"] for r in result),
                            cpu_wall=time.monotonic()-start,parser_s=sum(r.get("stage_wall",{}).get("parse_s",0) for r in result),
                            reconstruction_s=sum(r.get("stage_wall",{}).get("reconstruct_s",0) for r in result))
                events.append(record)
                print(record,flush=True)
            if len(stamps)==12 and (DATA/"generation_gpu_receipt.json").exists():
                dump(DATA/"reconstruction_receipt.json",dict(workers=len(cpus),warmup=pipeline.warm_seconds,
                    stages=events,stage_wall=time.monotonic()-since))
                return
            held=DATA/"gpu_held.json"
            if held.exists() and read(held)["exit"]:
                raise RuntimeError("GPU stage incomplete, prior output retained")
            time.sleep(2.)
        raise TimeoutError("P40 reconstruction limit")
    finally:
        pipeline.close()


if __name__=="__main__":
    main()
