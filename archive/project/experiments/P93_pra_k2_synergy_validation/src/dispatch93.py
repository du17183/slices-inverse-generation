"""P93 per-card leases and two CPU reconstruction pools."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time

from prep import ROOT,SEEDS,ARMS,CARDS,AUTH,read,dump,verify

LEDGER=ROOT/"logs/gpu_budget.json"


@contextmanager
def ledger():
    with (ROOT/"runtime/budget.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        state=read(LEDGER) if LEDGER.is_file() else []
        yield state
        dump(LEDGER,state)


def launch(seed,action,target,env=None, suffix=""):
    cmd=[os.environ["ALIGNN_PY"] if action=="alignn" else sys.executable,
         "-u",str(ROOT/"src/entry.py"),str(seed),action,target]
    log=ROOT/"logs"/f"{seed}_{action}_{target}{suffix}.log"
    with log.open("a") as f:
        return subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=ROOT,start_new_session=True)


def close_own_process(job):
    if job is None or job.poll() is not None:
        return
    os.killpg(job.pid,signal.SIGTERM)
    try:
        job.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid,signal.SIGKILL)
        job.wait()


def gpu(seed,action,target,card,cap):
    assert socket.gethostname()==AUTH["host"] and card in CARDS
    uuid=CARDS[card]
    base=["nvidia-smi","-i",str(card)]
    fmt="--format=csv,noheader,nounits"
    def probe(kind):
        return subprocess.check_output([*base,kind,fmt],text=True,timeout=7).strip()
    hardware=probe("--query-gpu=uuid,name,memory.free,compute_mode")
    values=[s.strip() for s in hardware.split(",")]
    assert values[0]==uuid and "H20" in values[1] and int(values[2])>=12000 and values[3]=="Default",hardware
    before=probe("--query-compute-apps=gpu_uuid,pid,used_memory")
    with ledger() as v:
        assert not any(x["status"] is None and x["card"]==card for x in v)
        use=sum(x["reserved_s"] if x["status"] is None else x["wall_s"] for x in v)
        if use+cap>AUTH["max_gpu_seconds"]:
            raise TimeoutError(f"P93 authorized remaining GPU seconds: {AUTH['max_gpu_seconds']-use}")
        index=len(v)
        start=time.time()
        v.append(dict(seed=seed,action=action,target=target,card=card,uuid=uuid,host=socket.gethostname(),hardware=hardware,
                      status=None,reserved_s=cap,wall_start=start,processes_before=before))
    job=None
    status=1
    try:
        env=os.environ|dict(CUDA_VISIBLE_DEVICES=uuid,P86_CARD=str(card),P93_LEASE_START=str(start),
                           P76X_DEADLINE_EPOCH=str(start+cap-9))
        job=launch(seed,action,target,env,f"_gpu{card}_attempt{index+1:02d}")
        status=job.wait(timeout=max(1,cap-(time.time()-start)-5))
    except subprocess.TimeoutExpired:
        status=124
    finally:
        close_own_process(job)
        end=time.time()
        try: after=probe("--query-compute-apps=gpu_uuid,pid,used_memory")
        except (OSError,subprocess.SubprocessError) as error: after=f"QUERY_FAIL {error!r}"
        with ledger() as v:
            v[index].update(status=status,wall_s=end-start,wall_end=end,pid=job.pid if job else None,processes_after=after)
    print("GPU",seed,action,target,card,status,round(end-start,3),flush=True)
    if status!=0:
        raise RuntimeError((seed,action,target,card,status))


def cpu(seed,action,target):
    p=launch(seed,action,target)
    if p.wait():
        raise RuntimeError((seed,action,target,p.returncode))


def training(seed):
    r=ROOT/"runs"/str(seed)
    cfg=read(r/"configs/protocol.json")
    def lane(card):
        for arm in ARMS:
            if cfg["training_cards"][arm]==card and not (r/"training"/arm/"done.json").exists():
                gpu(seed,"train",arm,card,500)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane,CARDS))
    done=tuple(read(r/"training"/a/"done.json") for a in ARMS)
    assert all(q["total_updates"]==2000 for q in done)
    assert len({q["totals"]["tokens"] for q in done})==1
    dump(r/"runtime/train_complete.json",dict(seed=seed,arms=ARMS,time_epoch=time.time()))


def begin_panel(seed,name,executor):
    root=ROOT/"runs"/str(seed)/name
    if (root/"analysis/cpu_receipt.json").exists():
        return executor.submit(lambda:None)
    cpu(seed,"panel",name)
    cases=read(root/"configs/cases.json")
    reconstruction=launch(seed,"reconstruction",name)
    alignn=launch(seed,"alignn",name)
    cap={"dev":1100,"test":700,"budget":650}[name]
    def finish(card):
        expected=[k for k,q in cases.items() if q["card"]==card]
        if any(not (root/"generation"/k/"done.json").exists() for k in expected):
            gpu(seed,"generate",name,card,cap)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(finish,CARDS))
    except BaseException:
        for p in (reconstruction,alignn):
            close_own_process(p)
        raise
    def aggregate():
        for p in (reconstruction,alignn):
            if p.wait():
                close_own_process(reconstruction)
                close_own_process(alignn)
                raise RuntimeError((name,seed,"evaluation child failed",p.returncode))
        cpu(seed,"statistics",name)
        assert (root/"analysis/cpu_receipt.json").exists()
        print("PANEL DONE",seed,name,flush=True)
    return executor.submit(aggregate)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    verify(ROOT/"manifests/protocol_top.sha256")
    assert read(ROOT/"manifests/engineering_cpu.json")["status"]=="PASS"
    assert (ROOT/"reports/P93_historical_PRA_attribution.md").is_file()
    with (ROOT/"runtime/dispatch.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            probes={card:pool.submit(gpu,9301,"gpu_contract","probe",card,180)
                    for card in CARDS if not (ROOT/"manifests"/f"engineering_cuda_{card}.json").exists()}
            for p in probes.values():p.result()
            for card in CARDS:
                assert read(ROOT/"manifests"/f"engineering_cuda_{card}.json")["status"]=="PASS"
            for phase in ("dev","test","budget"):
                pending={}
                for i,seed in enumerate(SEEDS):
                    slot=i%2
                    if slot in pending:
                        pending.pop(slot).result()
                    if phase=="dev":
                        training(seed)
                    pending[slot]=begin_panel(seed,phase,pool)
                for p in pending.values():p.result()
                dump(ROOT/"runtime"/f"{phase}_complete.json",dict(phase=phase,seeds=SEEDS,time_epoch=time.time()))


if __name__=="__main__":
    main()
