"""Read production receipts and estimate the wall time of the remaining queue."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from core86 import OUT, AUTH, METHODS, read

def get(path):
    return path.read_text().strip() if path.is_file() else None

def collect():
    now=time.time()
    states={}
    for m in METHODS:
        p=OUT/"training"/m/"done.json"
        if p.is_file():
            o=read(p)
            s=OUT/"training"/m/f"step_{o['step']}.json"
            states[m]=dict(state="TRAINED",updates=o["step"],warmup=o.get("auxiliary_warmup_updates",0),
                           final_nll=read(s)["validation"]["nll"],peak_gib=o["peak_allocated_bytes"]/2**30)
        else:
            txt=get(OUT/"candidates"/m/"status.txt")
            states[m]=dict(state="NOT STARTED" if txt is None else txt.partition(" ")[2])
            log=OUT/"logs"/f"train_{m}.log"
            if log.is_file():
                tail=[x for x in log.read_text().splitlines() if x.startswith("TRAIN ")]
                if tail:
                    states[m]["latest_training_checkpoint"]=int(tail[-1].split()[2])
    if (OUT/"logs/gpu_budget.json").exists():
        ledger=read(OUT/"logs/gpu_budget.json")
    else:
        ledger=[]
    held=sum(x.get("wall_s",now-x["wall_start"]) for x in ledger)
    active={str(q["card"]):dict(work=q["work"],elapsed_s=now-q["wall_start"],reserved_s=q["reserved_s"]) for q in ledger if q["status"] is None}
    for lease in active.values():
        work=lease["work"]
        if work[0]=="retry_train86.py":
            method=work[2]
            if states[method]["state"]!="TRAINED":
                states[method]["prior_state"]=states[method]["state"]
                states[method]["state"]="RECOVERY "+("TRAINING" if work[1]=="train" else "BENCHMARK")
                trace=OUT/"training"/method/"updates.jsonl"
                if trace.is_file() and trace.stat().st_size:
                    states[method]["latest_training_update"]=json.loads(trace.read_text().splitlines()[-1])["step"]
    phases={}
    for p in ("dev","test","c0","diag"):
        f=OUT/p/"configs/cases.json"
        if not f.is_file():
            continue
        q=OUT/p
        cases=read(f)
        n=read(f.with_name("execution_lock.json"))["requests_per_case"]
        phases[p]=dict(cases=len(cases),requests=len(cases)*n,
           decoded=sum(len(list((q/"generation"/c).glob("block_*.json")))*20 for c in cases),
           reconstruction=sum(len(list((q/"reconstruction/results"/c).glob("*.json"))) for c in cases),
           alignn=sum(len(list((q/"evaluators/alignn"/c).glob("*.json"))) for c in cases),
           statistics=(q/"analysis/cpu_receipt.json").exists())
    return dict(time=datetime.fromtimestamp(now,ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),gpu_hours=held/3600,
      active=active,control=get(OUT/"runtime/control_status.txt"),runner=get(OUT/"runtime/background_status.txt"),
      evaluation=get(OUT/"runtime/evaluation_status.txt"),reports_sealed=(OUT/"SHA256SUMS").is_file(),arms=states,panels=phases)

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--detailed",action="store_true")
    d=collect()
    if not args.parse_args().detailed:
        a=d["arms"]
        d["training"]={k:[m for m,x in a.items() if k in x["state"]] for k in
                       ("TRAINED","TRAINING","BENCHMARK","STOP","BLOCKED","NOT STARTED")}
        del d["arms"]
    print(json.dumps(d,ensure_ascii=False,indent=2))
