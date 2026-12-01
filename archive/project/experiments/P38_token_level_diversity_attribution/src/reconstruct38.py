"""Concurrent unmodified P30/P14 reconstruction for all forced branches."""
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"repositories/SLICES-v4.0.2/src"))
import slices.core

from core38 import DATA,HERE,RUN,digest,dump,read
from pipeline30 import Pipeline,choose_cpus


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    wait=time.monotonic()+1800
    ready=DATA/"intervention_gpu_progress.json"
    receipt=DATA/"intervention_receipt.json"
    seen=set()
    data={}
    cpus=choose_cpus(0,16)
    assert len(cpus)>0
    pool=Pipeline(HERE/"runtime/intervention_cpu",len(cpus),len(cpus)*2,cpus)
    start=time.monotonic()
    try:
        while time.monotonic()<wait:
            completed=read(ready) if ready.exists() else []
            for row in completed:
                ident=row["checkpoint"]
                if ident in seen:
                    continue
                path=HERE/row["raw"]
                assert digest(path)==row["raw_sha"]
                src=read(path)
                assert len(src)==row["requests"] and len({v["sample_id"] for v in src})==len(src)
                for result in src:
                    dest=RUN/"intervention"/ident/"evaluation"
                    pool.send(dest,result)
                records=pool.drain()
                assert {v["sample_id"] for v in records}=={r["sample_id"] for r in src}
                dump(RUN/"intervention"/ident/"outcomes.json",records)
                data[ident]=dict(requests=len(records),reasonable=sum(r["reasonable"] for r in records),
                                 reconstructed=sum(r["full_reconstruction"] for r in records),
                                 service_s=sum(r.get("worker_cpu_s",0.0) for r in records))
                print("CPU",ident,data[ident],flush=True)
                seen.add(ident)
            if receipt.exists() and len(seen)==len(read(receipt)["events"]):
                dump(DATA/"intervention_cpu_receipt.json",dict(stats=data,wall_s=time.monotonic()-start,
                     workers=len(cpus),warm_s=pool.warm_seconds))
                return
            ledger=DATA/"intervention_held.json"
            if ledger.exists() and read(ledger)["exit_code"]!=0:
                raise RuntimeError("GPU intervention incomplete; existing CPU records archived")
            time.sleep(2.)
        raise TimeoutError("P38 reconstruction wait limit")
    finally:
        pool.close()


if __name__=="__main__":
    main()
