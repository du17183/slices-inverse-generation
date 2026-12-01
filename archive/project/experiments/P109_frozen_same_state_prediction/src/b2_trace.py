"""Persist exact full-panel B0/B2 logits outside the measured timing window."""
from datetime import datetime,timezone
from pathlib import Path
import os
import socket
import subprocess
import sys
import time
from b2_guard import apps,query,terminate
from p109io import *

X=B/"raw_trace"

def worker():
    import numpy as np
    import torch
    from b2_acceptance import one,same
    from benchmark import compare
    from inference.locked_entrypoint import load_frozen_inputs
    lock=read(M/"b2_raw_trace_lock.json")
    assert sha(Path(__file__))==lock["source_sha256"]
    assert sha(HERE/lock["gpu_first_receipt"])==lock["gpu_first_receipt_sha256"]
    assert socket.gethostname().split(".")[0]=="compute-2"
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model,g,cfg=load_frozen_inputs()
    model=model.cuda()
    p=P107/"manifests/requests.json"
    assert sha(p)==lock["request_sha256"]
    req=[r for r in read(p) if r["split"]=="formal"]
    index={r["request_id"]:i for i,r in enumerate(req)}
    paths={}
    data={}
    for method in ("B0","B2"):
        outcome=one(method,req,model,g,cfg,trace=True)
        assert not same(read(B/f"formal_rep1_{method}.json"),outcome["records"])
        t=outcome["trace"]
        keys=sorted(t,key=lambda j:(index[j[0]],j[1]))
        legal=np.zeros((len(keys),183),np.bool_)
        for i,k in enumerate(keys):legal[i,list(t[k][3])]=True
        path=X/f"{method}.npz"
        np.savez_compressed(path,logits=np.stack([t[k][0] for k in keys]),
             filter_mask=np.packbits(np.stack([t[k][1] for k in keys]),axis=1),
             legal_mask=np.packbits(legal,axis=1),position=np.array([k[1] for k in keys],np.uint16),
             request_index=np.array([index[k[0]] for k in keys],np.uint16),
             request_id=np.array(list(index)),sampled_id=np.array([t[k][4] for k in keys],np.uint8))
        paths[method]=dict(path=str(path.relative_to(HERE)),sha256=sha(path),shape=[len(keys),183],dtype="float32")
        data[method]=outcome
        print(method,paths[method],flush=True)
    evidence=compare(data["B0"],data["B2"],"RAW_TRACE",trace=True)
    emit(X/"equivalence.csv",evidence)
    ok=all(r["equivalent"] for r in evidence)
    save(X/"identity.json",dict(status="PASS" if ok else "STOP",checkpoint_sha256=cfg.checkpoint_sha256,
        tokenizer_sha256=cfg.vocabulary_sha256,raw_trace=paths,identical_requests=len(req),
        paired_timings_affected=False,acceptance_passes=sum(r["equivalent"] for r in evidence)))
    return ok

def guard():
    assert socket.gethostname().split(".")[0]=="compute-2"
    x=read(B/"gpu_lease.json")
    assert x["status"]=="PASS" and x["release_pass"]
    lock=read(M/"b2_raw_trace_lock.json")
    assert check_protocol()==lock["protocol_sha256"]
    assert sha(__file__)==lock["source_sha256"]
    assert x["gpu_seconds"]+lock["trace_hard_cap_s"]<=1080
    X.mkdir()
    card=next(q for q in query() if q["uuid"]==x["uuid"])
    al=apps()
    if card["used_mib"]>64 or card["utilization"] or any(q["uuid"]==card["uuid"] for q in al):
        save(X/"lease.json",dict(status="BLOCKED",reason="The original acceptance card is no longer idle",gpu_h=0,
                                  initial_card=card,preflight_apps=al))
        return False
    start=time.monotonic()
    utc0=datetime.now(timezone.utc).isoformat()
    why=None
    with (L/"b2_trace_gpu.log").open("x") as log:
        p=subprocess.Popen([sys.executable,"-u",__file__,"worker"],
              env=os.environ|dict(CUDA_VISIBLE_DEVICES=card["uuid"]),stdout=log,stderr=subprocess.STDOUT,
              cwd=HERE,start_new_session=True)
        try:
            while p.poll() is None:
                if time.monotonic()-start>=lock["trace_hard_cap_s"]-8:
                    why="TRACE_TIME_LIMIT"
                    break
                if any(q["uuid"]==card["uuid"] and q["pid"]!=p.pid for q in apps()):
                    why="EXTERNAL_GPU_JOB"
                    break
                time.sleep(3)
        finally:
            terminate(p)
        released=not any(q["uuid"]==card["uuid"] and q["pid"]==p.pid for q in apps())
    took=time.monotonic()-start
    ok=why is None and p.returncode==0 and released and took<=lock["trace_hard_cap_s"]
    save(X/"lease.json",dict(status="PASS" if ok else "STOP",reason=why,release_pass=released,child_exit=p.returncode,
           physical_gpu=card["index"],uuid=card["uuid"],utc_start=utc0,utc_end=datetime.now(timezone.utc).isoformat(),
           gpu_seconds=took,gpu_h=took/3600,initial_card=card,preflight_apps=al))
    return ok

if __name__=="__main__":raise SystemExit(not (worker() if len(sys.argv)>1 else guard()))
