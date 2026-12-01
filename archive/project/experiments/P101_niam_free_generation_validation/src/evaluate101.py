"""Apply the unchanged P96 backend and frozen P97 property/matching routines."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import os
import sys
import threading
import time

from common101 import *


def all_packets():
    roster = rowsets()
    for case, c in read(M/"cases.json").items():
        for lo in range(0,N,BATCH):
            path=paths("formal",case)/f"block_{lo:03d}.json"
            yield case,c,roster[str(c["training_seed"])]["formal"][lo:lo+BATCH],path


def reconstruct(n):
    import reconstruct97 as backend
    backend.H=H
    backend.T=T
    backend.local=threading.local()
    backend.mutex=threading.Lock()
    backend.supervisors=[]
    backend.copies()
    packages=list(all_packets())
    observed=set()
    pending=set()
    tally=Counter()
    started=last=time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=n) as pool:
            while len(observed)<len(packages) or pending:
                if len(pending)<n*4:
                    for case,c,roster,f in packages:
                        if not f.exists() or f in observed:
                            continue
                        z=read(f)
                        assert z["weight_sha"]==c["sha256"] and len(z["records"])==len(roster)==BATCH
                        for g,q in zip(z["records"],roster,strict=True):
                            assert g["request_id"]==q["request_id"] and g["rng_seed"]==q["rng"]
                            pending.add(pool.submit(backend.job,case,g))
                        observed.add(f)
                        if len(pending)>=n*6:
                            break
                if pending:
                    done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                    for f in done:
                        state,created=f.result()
                        tally[state]+=1
                    if done:
                        last=time.monotonic()
                    if sum(tally.values())%100<len(done):
                        print("P96",sum(tally.values()),15*N,dict(tally),flush=True)
                else:
                    if (M/"formal_resources.json").exists() and any(
                        l["status"]!="PASS" for l in read(M/"formal_resources.json")["leases"]) and len(observed)<len(packages):
                        raise RuntimeError("Generation incomplete; keep existing P96 evidence")
                    if time.monotonic()-last>1800:
                        raise TimeoutError("No new frozen generation block or P96 progress in 30 minutes")
                    time.sleep(.75)
    finally:
        for p in backend.supervisors:
            p.stop()
    assert sum(tally.values())==15*N
    dump(M/"p96_done.json",dict(count=15*N,statuses=tally,workers=n,wall_s=time.monotonic()-started))


def proxy_initialize(kind):
    import proxy97 as backend
    backend.T=T
    backend.init(kind)


def proxy_job(job):
    from proxy97 import run
    return run(job)


def proxy(kind,n):
    assert kind in ("ALIGNN","P0")
    todo=[(case,kind,T/"reconstruction"/case/f"{i:04d}"/"receipt.json")
           for case in read(M/"cases.json") for i in range(N)]
    seen=set()
    pending=set()
    tally=Counter()
    started=last=time.monotonic()
    with ProcessPoolExecutor(max_workers=n,initializer=proxy_initialize,initargs=(kind,)) as pool:
        while len(seen)<len(todo) or pending:
            if len(pending)<n*4:
                for q in todo:
                    if q in seen or not q[2].exists():
                        continue
                    seen.add(q)
                    pending.add(pool.submit(proxy_job,q))
                    if len(pending)>=n*8:
                        break
            if pending:
                done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for q in done:
                    tally[q.result()]+=1
                if done:
                    last=time.monotonic()
                if sum(tally.values())%200<len(done):
                    print(kind,sum(tally.values()),15*N,dict(tally),flush=True)
            else:
                if time.monotonic()-last>1800:
                    raise TimeoutError(f"No {kind} input progress for 30 minutes")
                time.sleep(2)
    assert sum(tally.values())==15*N
    dump(M/f"{kind}_done.json",dict(count=15*N,statuses=tally,workers=n,wall_s=time.monotonic()-started))


def ingest(case):
    seed,arm=case.split("_",1)
    rs=rowsets()[seed]["formal"]
    observed=[]
    for lo in range(0,N,BATCH):
        packet=read(paths("formal",case)/f"block_{lo:03d}.json")
        for g,q in zip(packet["records"],rs[lo:lo+BATCH],strict=True):
            i=q["candidate_id"]
            assert g["request_id"]==q["request_id"]
            f=T/"reconstruction"/case/f"{i:04d}"/"receipt.json"
            r=read(f)
            assert (g["request_id"],g["sample_id"],g["weight_sha"])==(r["request_id"],r["sample_id"],r["checkpoint_sha256"])
            assert hashlib.sha256(g["slices"].encode()).hexdigest()==r["input_sha256"]
            r.update(seed=int(seed),arm=arm,batch=q["batch_id"],system=q["target_system"],raw=g["slices"],
                tokens=g["content_tokens"],first_eos=g["first_eos"],normal_readout=g["readout_status"]=="OK",
                dead_step=g["dead_step"],masked_steps=g["masked_steps"],modified_tokens=g["changed_top_choice"],
                reasonable=r["status"]=="UNIQUE_CIF",p96_receipt=str(f),n_nodes=g["first_eos_nodes"],
                n_covered=g["first_eos_covered"],head_sha256=g["head_sha256"])
            detail=r.get("extra_p96_receipt")
            raw=read(detail) if detail else {}
            r["cif_written"]=bool(raw.get("geometry_endpoint") or r["status"]=="UNIQUE_CIF")
            r["graph_components"]=len(raw["components"]) if raw.get("components") is not None else None
            r["eos_prefix_legal"]=g["eos_prefix_legal"]
            r["first_unaddressable_node"]=g["first_unaddressable_node"]
            for p in ("ALIGNN","P0"):
                record=read(T/"proxies"/p/case/f"{i:04d}.json")
                assert record["sample_id"]==g["sample_id"] and record["input_cif"]==r["cif_sha256"]
                assert record["input_structure"]==r.get("structure_sha256")
                r[p]=record["prediction"]
                r[p+"_status"]=record["state"]
                r[p+"_seconds"]=record["wall_s"]
                r[p+"_asset"]=record["weights_sha"]
            observed.append(r)
    assert len(observed)==N
    return observed


def match(job):
    import match97 as matcher
    matcher.H=H
    matcher.T=T
    matcher.N=N
    matcher.ingest=ingest
    matcher.uid=lambda *parts:uid("P101",*parts)
    return matcher.match(job)


def match_all(n):
    from rematch96 import common_bank
    common_bank()
    (T/"analysis").mkdir(parents=True,exist_ok=True)
    junction=T/"generation"
    if not junction.exists():
        junction.symlink_to("../generated",target_is_directory=True)
    assert junction.resolve()==H/"generated"
    cases=list(read(M/"cases.json"))
    started=last=time.monotonic()
    active=set()
    completed=set()
    with ProcessPoolExecutor(max_workers=n) as pool:
        while len(completed)<len(cases):
            for k in cases:
                if k in completed:
                    continue
                if (paths("formal",k)/"done.json").exists() and all(
                    len(list((T/"proxies"/p/k).glob("*.json")))==N for p in ("ALIGNN","P0")):
                    active.add(pool.submit(match,k))
                    completed.add(k)
            if not active:
                if time.monotonic()-last>1800:
                    raise TimeoutError("No fully evaluated case for 30 minutes")
                time.sleep(3)
            else:
                done,active=wait(active,timeout=3,return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
                if done:
                    last=time.monotonic()
        for f in active:
            f.result()
    dump(M/"matching_done.json",dict(count=len(completed),workers=n,wall_s=time.monotonic()-started))


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    verify(M/"formal.sha256",H)
    mode=sys.argv[1]
    n=int(sys.argv[2])
    {"p96":reconstruct,"match":match_all}.get(mode,lambda n:proxy(mode,n))(n)
