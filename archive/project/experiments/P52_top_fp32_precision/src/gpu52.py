"""Budgeted dual-card runner. Holds no CUDA context itself."""
from collections import deque
from pathlib import Path
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

from common52 import DATA, DESIGN, HERE, PLAN, REPORT, RUNS, digest, dump, load
from resource52 import snapshot

RECEIPTS=DATA/"gpu_ledger.jsonl"

def previous_seconds():
    if not RECEIPTS.exists():
        return 0.
    return sum(json.loads(x)["held_s"] for x in RECEIPTS.read_text().splitlines())

def job_queues(stage):
    queues={0:deque(),5:deque()}
    script="train52.py" if stage in ("smoke","train") else "sample52.py"
    if stage=="smoke":
        seeds=(42,43)
    else:
        seeds=DESIGN["seeds"]
    for s in seeds:
        card=DESIGN["card_by_seed"][str(s)]
        if stage in ("sample","controls"):
            arms=DESIGN["train_order"][str(s)] if stage=="sample" else DESIGN["arms"][2:]
        elif stage=="smoke":
            arms=DESIGN["train_order"][str(s)]
        else:
            arms=DESIGN["train_order"][str(s)]
        for arm in arms:
            cmd=[sys.executable,"-u",str(HERE/"src"/script),arm,str(s)]
            if stage=="smoke":
                cmd.append("--smoke")
            queues[card].append((f"{stage}_{s}_{arm}",cmd))
    return queues

def run(stage):
    assert socket.gethostname()==DESIGN["host"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES","")==""
    x=load(DATA/"frozen_inputs.json")
    assert digest(REPORT/"P52_preregistered_analysis.md")==x["preregistered"]
    assert digest(HERE/"config/design.json")==x["plan"]
    assert all(digest(DATA/f"requests_{s}.json")==v for s,v in x["requests"].items())
    if stage=="train":
        assert load(DATA/"smoke_result.json")["status"]=="PASS"
    if stage in ("sample","controls"):
        assert load(DATA/"train_result.json")["status"]=="PASS"
    if stage=="controls":
        assert load(DATA/"sample_result.json")["status"]=="PASS"
    result=DATA/f"{stage}_result.json"
    if result.exists():
        raise FileExistsError(result)
    queues=job_queues(stage)
    live={}
    start=time.monotonic()
    earlier=previous_seconds()
    spent=earlier
    cap=DESIGN["budget_gpu_seconds"]
    records=[]

    def account(card,job,outcome):
        nonlocal spent
        p=job["process"]
        elapsed=time.monotonic()-job["started"]
        spent+=elapsed
        record=dict(stage=stage,job=job["label"],index=card,pid=p.pid,return_code=p.returncode,
                    status=outcome,held_s=elapsed,prelaunch=job["snapshot"],started_unix=job["started_unix"])
        record["final"]=snapshot(card)
        job["stdout"].close()
        records.append(record)
        with RECEIPTS.open("a") as f:
            f.write(json.dumps(record)+"\n")
        print(record["job"],outcome,round(elapsed,2),round(spent,2),flush=True)

    stop_reason=None
    try:
        while any(queues.values()) or live:
            now=time.monotonic()
            running=spent+sum(now-j["started"] for j in live.values())
            if cap-running<6:
                raise TimeoutError("3 GPU-hour aggregate cap (6 s cleanup reserve)")
            for card,job in list(live.items()):
                p=job["process"]
                rc=p.poll()
                if rc is not None:
                    del live[card]
                    account(card,job,"PASS" if rc==0 else "FAIL")
                    if rc:
                        # Close this lane for the rest of the stage while the other paired lane finishes.
                        queues[card].clear()
                elif now-job["last_snapshot"]>25:
                    with (HERE/"logs"/f"{job['label']}_resources.jsonl").open("a") as f:
                        f.write(json.dumps(snapshot(card))+"\n")
                    job["last_snapshot"]=now
            for card,q in queues.items():
                if q and card not in live:
                    prereq=snapshot(card)
                    if prereq["free"]<DESIGN["minimum_prelaunch_free_mib"]:
                        label,_=q[0]
                        dump(DATA/f"resource_block_{label}.json",prereq)
                        q.clear()
                        stop_reason=f"GPU{card} shared free-memory minimum at {label}"
                        continue
                    label,argv=q.popleft()
                    print("START",label,prereq,flush=True)
                    out=(HERE/"logs"/f"{label}.log").open("x")
                    stamp=time.monotonic()
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=prereq["uuid"],P52_CARD=str(card),P52_DEADLINE=str(stamp+cap-running))
                    p=subprocess.Popen(argv,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    live[card]=dict(label=label,process=p,stdout=out,started=stamp,started_unix=time.time(),
                                    snapshot=prereq,last_snapshot=stamp)
            time.sleep(.15)
    except BaseException as e:
        stop_reason=repr(e)
        for j in live.values():
            if j["process"].poll() is None:
                os.killpg(j["process"].pid,signal.SIGTERM)
        for card,j in live.items():
            p=j["process"]
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
            account(card,j,"STOP")
    status="PASS" if not stop_reason and records and all(x["status"]=="PASS" for x in records) else "STOP"
    if status=="PASS" and stage in ("train","smoke"):
        try:
            from train52 import check_pairs
            check_pairs(stage=="smoke")
        except Exception as e:
            status="STOP"
            stop_reason=f"pair verification {e!r}"
    dump(result,dict(status=status,reason=stop_reason,stage=stage,cumulative_gpu_seconds=spent,
         stage_card_seconds=spent-earlier,wall_s=time.monotonic()-start,records=records))
    print(stage,status,flush=True)
    if status!="PASS":
        raise SystemExit(1)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","train","sample","controls"))
    run(p.parse_args().stage)
