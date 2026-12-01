"""Enforce per-worker and total shared-card elapsed-budget bounds."""
from common101 import *
from concurrent.futures import ThreadPoolExecutor
import os
import signal
import socket
import subprocess
import sys
import time


def capture(card):
    return dict(
        gpu=subprocess.check_output(["nvidia-smi","-i",str(card),
            "--query-gpu=uuid,name,memory.free,compute_mode","--format=csv,noheader,nounits"],text=True).strip(),
        compute_apps=subprocess.check_output(["nvidia-smi","-i",str(card),
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True).strip())


def launch(card, stage, limit):
    before = capture(card)
    uuid,name,free,mode = [x.strip() for x in before["gpu"].split(",")]
    assert uuid==CARDS[card] and name=="NVIDIA H20" and mode=="Default" and int(free)>8000
    started=time.monotonic()
    e=time.time()
    log=H/"logs"/f"{stage}_gpu{card}.log"
    out=M/f"lease_{stage}_{card}.json"
    with log.open("x") as f:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
        proc=subprocess.Popen([sys.executable,"-u",str(H/"src/generate101.py"),str(card),stage],
            stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        dump(out,dict(status="RUNNING",stage=stage,uuid=uuid,card=card,started=e,reserved_seconds=limit,
                       host="compute-2",pid=proc.pid,before=before))
        try:
            status=proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=3)
            status=124
    after=capture(card)
    still_running=any(str(proc.pid)==q.split(",")[1].strip() for q in after["compute_apps"].splitlines() if "," in q)
    record=dict(status="PASS" if status==0 and not still_running else "FAIL",code=status,stage=stage,uuid=uuid,card=card,
                host="compute-2",before=before,after=after,pid=proc.pid,reserved_seconds=limit,started=e,
                seconds=time.monotonic()-started,context_released=not still_running)
    dump(out,record)
    return record


def main(stage):
    auth=read(M/"authorization.json")
    verify(M/"formal.sha256",H)
    assert stage in ("smoke","formal")
    assert socket.gethostname().split(".")[0]==auth["host"]=="compute-2"
    budget=auth[f"{stage}_worker_cap_s"]
    if stage=="formal":
        assert read(M/"smoke_acceptance.json")["status"]=="PASS"
    scheduled=2*budget
    prior=[read(f) for f in M.glob("lease_*.json")]
    assert not any(q["status"]=="RUNNING" for q in prior)
    spent=sum(q["seconds"] for q in prior)
    assert spent+scheduled+30<=auth["total_gpu_s"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda card:launch(card,stage,budget),CARDS))
    dump(M/f"{stage}_resources.json",dict(leases=results,phase_gpu_h=sum(q["seconds"] for q in results)/3600,
        cumulative_gpu_h=(spent+sum(q["seconds"] for q in results))/3600))
    assert all(q["status"]=="PASS" for q in results),results
    if stage=="smoke":
        batch_times=[]
        for key in read(M/"cases.json"):
            info=read(paths(stage,key)/"done.json")
            valid=read(paths(stage,key)/"model.json")["checks"]
            block=read(paths(stage,key)/"block_000.json")
            assert info["count"]==BATCH and valid["logit_parity_maxabs"]<=1e-4 and valid["no_future_token"]
            assert all(q["ar_steps"]==415 and len(q["token_ids"])==415 for q in block["records"])
            assert all(q["eos_prefix_legal"] or q["first_eos"] is None or q["dead_step"] is not None for q in block["records"])
            batch_times.append(info["times"][0]["held_segment_s"])
        projected=2*max(batch_times)*max(sum(c["card"]==card for c in read(M/"cases.json").values()) for card in CARDS)*N/BATCH
        assert projected<=min(3600,auth["total_gpu_s"]-spent-sum(q["seconds"] for q in results))
        dump(M/"smoke_acceptance.json",dict(status="PASS",sample_count=300,projected_gpu_s=projected,
            max_batch_s=max(batch_times),predeclared_budget_s=auth["total_gpu_s"]))
        print("SMOKE PASS",projected,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
