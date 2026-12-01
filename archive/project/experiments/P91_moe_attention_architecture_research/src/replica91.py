"""Execute P91's conditional replication without modifying phase-I evidence."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import common91 as cfg

TOP=cfg.ROOT
SEEDS=(9111,9112,9113)
ORIGINAL_UID=cfg.uid
STAGE2=TOP/"phase2_replication"
SOURCE=TOP/"src"
LOG=STAGE2/"logs"


def eligible():
    before=cfg.read(TOP/"manifests/P91_final_decision.json")
    assert before["status"]=="PILOT GO TO REPLICATION" and 0<len(before["challengers"])<=4
    assert (TOP/"SHA256SUMS").is_file()
    ledger=cfg.read(TOP/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in ledger)
    used=sum(x["wall_s"] for x in ledger)
    remain=cfg.AUTH["max_gpu_seconds"]-used
    picks=cfg.read(TOP/"manifests/test_owners.json")
    manifests=cfg.read(TOP/"test/configs/cases.json")
    candidates=("MLE","K2",*before["challengers"])
    assert len(set(candidates))==len(candidates)
    snapshots={m:manifests[picks[m]]["step"] for m in candidates}
    return candidates,snapshots,remain


def bind(seed):
    assert seed in SEEDS
    r=STAGE2/"runs"/str(seed)
    c=cfg.read(r/"configs/protocol.json")
    cfg.ROOT=r
    cfg.D=r/"manifests"
    cfg.SEED=seed
    cfg.C=c
    cfg.AUTH=c["authorization"]
    cfg.ARMS=tuple(c["arms"])
    cfg.CARDS={m:0 if i%2==0 else 6 for i,m in enumerate(cfg.ARMS)}
    cfg.uid=lambda *args: ORIGINAL_UID("three-seed-confirmation",seed,*args)
    cfg.bind_core()
    return r


def child(seed,cmd,arg=None):
    r=bind(seed)
    if cmd=="prepare":
        from prepare91 import run
        run()
    elif cmd in {"train","generate"}:
        import worker91
        sys.argv=[sys.argv[0],cmd,arg]
        worker91.main()
    elif cmd=="panel":
        from panels91 import snapshot
        from panels86 import baseline,write
        lock=cfg.read(r/"configs/protocol.json")
        args={}
        for i,(m,k) in enumerate(lock["selected_steps"].items()):
            if k==0:
                args[m]=baseline()|{"card":i%2*6}
            else:
                args[m]=snapshot(m,f"step_{k}",i)
        write("test",args,cfg.read(cfg.D/"test_source_requests.json"))
    elif cmd in {"reconstruction","alignn","statistics"}:
        import cpu91
        sys.argv=[sys.argv[0],cmd,"test"]
        cpu91.run()
    else:
        raise ValueError(cmd)


def spawn(seed, task, argument=None, *, exe=sys.executable, env=None, path=None):
    argv=[exe,"-u",str(SOURCE/"replica91.py"),"child",str(seed),task]
    if argument is not None:
        argv.append(argument)
    with (path or LOG/f"{seed}_{task}.log").open("a") as log:
        return subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=TOP)


@contextmanager
def accounting():
    with (LOG/"gpu_budget.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        p=LOG/"gpu_budget.json"
        q=cfg.read(p) if p.exists() else []
        try:
            yield q
        finally:
            cfg.dump(p,q)


def gpu(seed,card,task,arg,cap,remaining):
    uid=cfg.AUTH["cards"][str(card)]
    h=subprocess.check_output(["nvidia-smi","-i",str(card),"--query-gpu=uuid,name,memory.free,compute_mode",
          "--format=csv,noheader,nounits"],text=True,timeout=8).strip()
    fields=[s.strip() for s in h.split(",")]
    assert fields[0]==uid and "H20" in fields[1] and int(fields[2])>=18432 and fields[3]=="Default",h
    proc_list=subprocess.check_output(["nvidia-smi","-i",str(card),"--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"],text=True,timeout=8).strip()
    with accounting() as leases:
        assert all(q["closed"] or q["card"]!=card for q in leases)
        prior=sum(q["wall_s"] if q["closed"] else q["cap"] for q in leases)
        if prior+cap>remaining:
            raise TimeoutError(f"Remaining authorized time too small: {remaining-prior}")
        start=time.time()
        idx=len(leases)
        leases.append(dict(seed=seed,card=card,uuid=uid,cap=cap,start=start,closed=False,task=task,arm=arg,gpu_at_start=h,
                           processes_at_start=proc_list))
    pid=None
    status=1
    try:
        env=os.environ|{"CUDA_VISIBLE_DEVICES":uid,"P86_CARD":str(card),"P76X_DEADLINE_EPOCH":str(start+cap-8),
                        "P91_LEASE_START_EPOCH":str(start)}
        pid=spawn(seed,task,arg,env=env,path=LOG/f"{seed}_{task}_{arg}_{card}.log")
        status=pid.wait(timeout=cap-3)
    except subprocess.TimeoutExpired:
        if pid is not None:
            pid.kill()
            pid.wait()
        status=124
    finally:
        with accounting() as leases:
            q=leases[idx]
            q.update(closed=True,wall_s=time.time()-start,status=status,process_pid=pid.pid if pid is not None else None)
    assert status==0,(seed,card,task,arg,status)


def record_seeds():
    used=cfg.read(TOP/"manifests/seed_audit.json")["observed_other_seeds"]
    assert not set(SEEDS).intersection(used)
    rosters=set()
    for tag in ("dev","test"):
        rosters.update(q["rng"] for q in cfg.read(TOP/"manifests"/f"{tag}_source_requests.json"))
    for seed in SEEDS:
        seen=set()
        for tag in ("dev","test"):
            f=STAGE2/"runs"/str(seed)/"manifests"/f"{tag}_source_requests.json"
            unique={q["rng"] for q in cfg.read(f)}
            assert len(unique) in (10,25) and not seen.intersection(unique) and not rosters.intersection(unique)
            seen.update(unique)
        rosters.update(seen)
    cfg.dump(STAGE2/"seed_attestation.json",dict(seeds=list(SEEDS),unique_rng=len(rosters),preexisting_values=len(used),verified=True))


def plan():
    arms,selected,remain=eligible()
    LOG.mkdir(parents=True,exist_ok=True)
    conf=cfg.read(TOP/"configs/protocol.json")
    work=dict(arms=arms,chosen_steps=selected,stage1_gpu_seconds=cfg.AUTH["max_gpu_seconds"]-remain,
              residual_authorized_seconds=remain,replica_seed_ids=list(SEEDS),training_job_cap_s=900,
              c2_job_cap_s=850,job_scope="C2, formation-energy proxy, matched fixed-step across seeds")
    cap=len(SEEDS)*(len(arms)*work["training_job_cap_s"]+2*work["c2_job_cap_s"])
    assert cap<=remain,(cap,remain)
    cfg.dump(STAGE2/"stage2_lock.json",work|dict(worst_case_reservation_seconds=cap))
    for seed in SEEDS:
        root=STAGE2/"runs"/str(seed)
        manifest=root/"manifests"
        path=root/"configs/protocol.json"
        if path.exists():
            continue
        manifest.mkdir(parents=True)
        child_conf=conf|dict(seed=seed,formal_n=500,arms=list(arms),selected_steps=selected,bootstrap_seed=seed*100+41)
        cfg.dump(path,child_conf)
        (manifest/"protocol.sha256").write_text(f"{cfg.sha(path)}  configs/protocol.json\n")
        for f in ("base_architecture_audit.json","components_source.sha256"):
            if f.endswith(".json"):
                shutil.copyfile(TOP/"manifests"/f,manifest/f)
                continue
            paths=[ln.split("  ",1)[1] for ln in (TOP/"manifests"/f).read_text().splitlines()]
            (manifest/f).write_text("".join(f"{cfg.sha(TOP/t)}  {TOP/t}\n" for t in paths))
        os.symlink(TOP/"manifests/cpu",manifest/"cpu",target_is_directory=True)
        assert spawn(seed,"prepare").wait()==0,seed
    record_seeds()
    return work


def execute():
    assert socket.gethostname()=="compute-2"
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    w=plan()
    arms=w["arms"]
    rem=w["residual_authorized_seconds"]
    for seed in SEEDS:
        root=STAGE2/"runs"/str(seed)
        def lane(card):
            for i,a in enumerate(arms):
                if i%2*6==card and not (root/"training"/a/"done.json").exists():
                    gpu(seed,card,"train",a,w["training_job_cap_s"],rem)
        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(lane,(0,6)))
        assert spawn(seed,"panel").wait()==0
        jobs=[spawn(seed,"reconstruction"),spawn(seed,"alignn",exe=os.environ["ALIGNN_PY"])]
        try:
            with ThreadPoolExecutor(max_workers=2) as ex:
                list(ex.map(lambda card: gpu(seed,card,"generate","test",w["c2_job_cap_s"],rem),(0,6)))
        finally:
            if sys.exc_info()[0]:
                for p in jobs:
                    if p.poll() is None:
                        p.terminate()
        for p in jobs:
            assert p.wait()==0
        assert spawn(seed,"statistics").wait()==0
    from summarize_replica91 import report
    report(STAGE2)
    return 0


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("execute","child"))
    p.add_argument("seed",type=int,nargs="?")
    p.add_argument("job",nargs="?")
    p.add_argument("argument",nargs="?")
    args=p.parse_args()
    if args.mode=="execute":
        execute()
    else:
        child(args.seed,args.job,args.argument)
if __name__=="__main__":
    main()
