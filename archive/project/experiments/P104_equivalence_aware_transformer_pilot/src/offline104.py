"""CPU-only P96, two frozen proxies and paired catalogue evaluation for 1,800 requests."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter
import os
import sys
import threading
import time

from common104 import *
from equivalence_sampler import SEEDS

N=300
BATCH=20
KEYS=[f"{seed}_{arm}" for seed in SEEDS for arm in ("MLE","REVA")]
EXPECTED=len(KEYS)*N

def check_remote():
    for p in list(M.glob("lease_train_*.json"))+list(M.glob("lease_sample_*.json")):
        if load(p)["status"]=="STOP":
            raise RuntimeError(f"retained partial evidence; formal lease stopped at {p}")

def packets():
    roster=load(M/"rosters.json")
    seen=set()
    while len(seen)<EXPECTED//BATCH:
        ready=[]
        for key in KEYS:
            seed=key.split("_",1)[0]
            for lo in range(0,N,BATCH):
                path=H/"generated"/key/f"block_{lo:03d}.json"
                if path in seen or not path.exists(): continue
                case=load(M/"cases.json")[key]
                block=load(path)
                assert block["weight_sha"]==case["sha256"]
                rs=roster[seed]["formal"][lo:lo+BATCH]
                assert len(block["records"])==len(rs)==BATCH
                for q,r in zip(block["records"],rs,strict=True):
                    assert (q["request_id"],q["rng_seed"],q["cohort_seed"],q["candidate_id"])==(
                        r["request_id"],r["rng"],int(seed),r["candidate_id"])
                    ready.append((key,q))
                seen.add(path)
        if not ready: check_remote()
        yield ready

def run_feed(items, pool, process, worker_count, label):
    started=last=time.monotonic()
    completed=Counter()
    pending=set()
    for jobs in items:
        pending.update(pool.submit(process,job) for job in jobs)
        while pending:
            finished,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for f in finished:
                outcome=f.result()
                completed[outcome[0] if isinstance(outcome,tuple) else outcome]+=1
            if finished:
                last=time.monotonic()
            if finished and sum(completed.values())%100<len(finished):
                print(label,sum(completed.values()),EXPECTED,dict(completed),flush=True)
            if len(pending)<worker_count*3:
                break
        if not pending and not jobs: time.sleep(.6)
        if time.monotonic()-last>1800:
            raise TimeoutError(f"{label} stalled for 30 minutes, retaining all successful work")
    for f in pending:
        val=f.result()
        completed[val[0] if isinstance(val,tuple) else val]+=1
    assert sum(completed.values())==EXPECTED
    save(M/f"P104_{label}_done.json",dict(count=EXPECTED,workers=worker_count,counts=dict(completed),wall_s=time.monotonic()-started))

def reconstruct_call(job):
    import reconstruct97 as alg
    return alg.job(*job)

def reconstruct(workers):
    import reconstruct97 as alg
    alg.H=H
    alg.T=D
    alg.local=threading.local()
    alg.mutex=threading.Lock()
    alg.supervisors=[]
    alg.copies()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            run_feed(packets(),pool,reconstruct_call,workers,"P96")
    finally:
        for s in alg.supervisors:
            s.stop()

def proxy_inputs(kind):
    seen=set()
    while len(seen)<EXPECTED:
        ready=[]
        for key in KEYS:
            for f in sorted((D/"reconstruction"/key).glob("*/receipt.json")):
                if f in seen: continue
                ready.append((key,kind,f))
                seen.add(f)
        if not ready: check_remote()
        yield ready

def proxy_initialize(kind):
    import proxy97 as alg
    alg.T=D
    alg.init(kind)

def proxy_call(job):
    from proxy97 import run
    return run(job)

def proxy(kind,workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=proxy_initialize,initargs=(kind,)) as pool:
        run_feed(proxy_inputs(kind),pool,proxy_call,workers,kind)

def ingest(case):
    seed,arm=case.split("_")
    roster=load(M/"rosters.json")[seed]["formal"]
    out=[]
    for lo in range(0,N,BATCH):
        packet=load(H/"generated"/case/f"block_{lo:03d}.json")
        for g,q in zip(packet["records"],roster[lo:lo+BATCH],strict=True):
            i=q["candidate_id"]
            f=D/"reconstruction"/case/f"{i:04d}"/"receipt.json"
            result=load(f)
            assert (g["request_id"],g["sample_id"],g["weight_sha"])==(result["request_id"],result["sample_id"],result["checkpoint_sha256"])
            assert th(g["slices"])==result["input_sha256"]
            result.update(seed=int(seed),arm=arm,batch=q["batch_id"],system=q["target_system"],raw=g["slices"],
                          tokens=g["content_tokens"],first_eos=g["first_eos"],normal_readout=g["readout_status"]=="OK",
                          dead_step=g["dead_step"],masked_steps=g["masked_steps"],modified_tokens=g["changed_top_choice"],
                          reasonable=result["status"]=="UNIQUE_CIF",p96_receipt=str(f),n_nodes=g["first_eos_nodes"],
                          n_covered=g["first_eos_covered"],eos_prefix_legal=g["eos_prefix_legal"],
                          first_unaddressable_node=g.get("first_unaddressable_node"))
            detail=result.get("extra_p96_receipt")
            raw=load(Path(detail)) if detail else {}
            result["cif_written"]=bool(raw.get("geometry_endpoint") or result["status"]=="UNIQUE_CIF")
            result["graph_components"]=len(raw["components"]) if raw.get("components") is not None else None
            for kind in ("ALIGNN","P0"):
                record=load(D/"proxies"/kind/case/f"{i:04d}.json")
                assert record["sample_id"]==g["sample_id"] and record["input_cif"]==result["cif_sha256"]
                assert record["input_structure"]==result.get("structure_sha256")
                result.update({kind:record["prediction"],kind+"_status":record["state"],
                               kind+"_seconds":record["wall_s"],kind+"_asset":record["weights_sha"]})
            out.append(result)
    assert len(out)==N
    return out

def match_call(case):
    import match97 as alg
    alg.H,alg.T,alg.N=H,D,N
    alg.ingest=ingest
    from equivalence_sampler import seed_for
    alg.uid=lambda *parts:seed_for("evaluation",*parts)
    return alg.match(case)

def match(workers):
    (D/"analysis").mkdir(exist_ok=True)
    link=D/"generation"
    if not link.exists():
        link.symlink_to("../generated",target_is_directory=True)
    assert link.resolve()==H/"generated"
    started=last=time.monotonic()
    seen=set()
    pending=set()
    from rematch96 import common_bank
    common_bank()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(seen)<len(KEYS) or pending:
            for k in KEYS:
                if k in seen: continue
                if (H/"generated"/k/"done.json").exists() and all(
                    len(list((D/"proxies"/p/k).glob("*.json")))==N for p in ("ALIGNN","P0")):
                    pending.add(pool.submit(match_call,k))
                    seen.add(k)
            if pending:
                done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for f in done: f.result()
                if done: last=time.monotonic()
            else:
                check_remote()
                if time.monotonic()-last>1800: raise TimeoutError("matching has no ready case")
                time.sleep(2)
    save(M/"P104_matching_done.json",dict(n=len(seen),workers=workers,wall_s=time.monotonic()-started))

if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    name,workers=sys.argv[1],int(sys.argv[2])
    if name=="P96": reconstruct(workers)
    elif name=="match": match(workers)
    elif name in ("ALIGNN","P0"): proxy(name,workers)
    else: raise ValueError(name)
