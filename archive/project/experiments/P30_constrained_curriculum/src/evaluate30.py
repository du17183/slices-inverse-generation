"""CPU-only publication of curriculum end points and replay scaling receipts."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from io30 import A,B,D,HERE,MODES,SEEDS,TASKS,csv_out,dump,read
from pipeline30 import Pipeline,choose_cpus


def matcher_seconds(valid):
    start=time.monotonic()
    check=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    groups=defaultdict(list)
    unique=0
    for r in valid:
        s=Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))
        pool=groups[r["arm"],r["composition"]]
        if not any(check.fit(s,t) and check.fit(t,s) for t in pool):
            unique+=1
            pool.append(s)
    return unique,time.monotonic()-start


def run_stage_B():
    cpus=choose_cpus(48,24)
    assert len(cpus)==24
    p=Pipeline(B/"runtime"/"eval",24,48,cpus)
    meter=[]
    try:
        for seed in SEEDS:
            for s in D["B_arms"]:
                run=B/"runs"/str(seed)/s
                src=run/"raw_all.json"
                while not src.exists():
                    health=B/"logs/gpu_exit.txt"
                    if health.exists():
                        raise RuntimeError(f"B ended without {src}. Exit {health.read_text().strip()}")
                    time.sleep(2.)
                raw=read(src)
                assert len(raw)==200
                start=time.monotonic()
                for r in raw:
                    p.send(run/"evaluation"/r["arm"],r)
                complete=p.drain()
                wall=time.monotonic()-start
                assert len(complete)==200
                dump(run/"evaluation"/"outcomes.json",complete)
                meter.append(dict(seed=seed,model_arm=s,cpu_wall_s=wall))
                print("B EVAL",seed,s,len(complete),round(wall,4),flush=True)
        dump(B/"cpu_receipt.json",dict(pool_start_s=p.warm_seconds,workers=24,cores=cpus,
                                      max_queue=p.high_water,arms=meter))
    finally:
        p.close()


def scale():
    grouped=defaultdict(list)
    for arm in ("C0","C2","C3"):
        folder=A/"runs"/arm
        source=folder/"outcomes.json"
        while not source.exists():
            flag=A/"logs/gpu_exit.txt"
            if flag.exists() and flag.read_text().strip()!="0":
                raise RuntimeError(f"A exited without {source}")
            time.sleep(2)
        for r in sorted(read(source),key=lambda r:r["candidate_id"]):
            grouped[arm,r["task"],r["train_seed"]].append(r)
    expected=[(a,t,s) for a in ("C0","C2","C3") for t in TASKS for s in SEEDS]
    assert set(expected)==set(grouped)
    selected=[]
    for index in (0,1):
        for k in expected:
            frames=grouped[k]
            selected.append(frames[0 if index==0 else len(frames)//2])
    evidence=[]
    for r in selected:
        prior=read(A/"runs"/r["arm"]/r["block"]/"raw.json")
        raw=[a for a in prior if a["sample_id"]==r["sample_id"]]
        assert len(raw)==1
        evidence.append(raw[0])
    assert len(evidence)==len({r["sample_id"] for r in evidence})==54
    dump(A/"data/worker_sweep_trace.json",evidence)
    summary=[]
    baseline=None
    for n in D["worker_sweep"]:
        path=A/"data"/"scaling"/str(n)
        pool=Pipeline(A/"runtime"/f"scale_{n}",n,2*n,choose_cpus(0,n))
        try:
            start=time.monotonic()
            for r in evidence:
                pool.send(path/"evaluation"/r["arm"]/r["block"],r)
            complete=pool.drain()
            wall=time.monotonic()-start
            unique,matcher_s=matcher_seconds([r for r in complete if r["reasonable"]])
            cpu_s=sum(r["worker_cpu_s"] for r in complete)
            by_pid=defaultdict(int)
            for r in complete:
                if "worker_pid" in r:
                    pid=r["worker_pid"]
                    by_pid[pid]=max(by_pid[pid],r["worker_peak_rss_kib"])
            status={r["sample_id"]:(r["status"],r["reasonable"]) for r in complete}
            if baseline is None:
                baseline=status
            changed=[k for k,x in status.items() if x!=baseline[k]]
            q=len(complete)/(wall+matcher_s)
            item=dict(workers=n,count=len(complete),wall_s=wall,matcher_s=matcher_s,workers_cpu_s=cpu_s,
                warming_s=pool.warm_seconds,cpu_slot_util=cpu_s/(n*wall),mean_wait_s=
                sum(x["queue_wait_s"] for x in complete)/len(complete),peak_worker_rss_sum_kib=sum(by_pid.values()),
                k_resident=len(by_pid),retry_count=0,reasonable=sum(r["reasonable"] for r in complete),
                n_unique=unique,q_requests_per_s=q,discordant_clusters=changed,high_water=pool.high_water,
                parse_s=sum(r.get("stage_wall",{}).get("parse_s",0.) for r in complete),
                graph_s=sum(r.get("stage_wall",{}).get("graph_s",0.) for r in complete),
                reconstruct_s=sum(r.get("stage_wall",{}).get("reconstruct_s",0.) for r in complete))
            dump(path/"outcomes.json",complete)
            print("A SWEEP",n,len(complete),round(wall,3),"changed",len(changed),flush=True)
            summary.append(item)
        finally:
            pool.close()
    dump(A/"data/worker_sweep.json",summary)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("A_scaling","B"))
    if p.parse_args().mode=="A_scaling":
        scale()
    else:
        run_stage_B()
