"""Finish a disjoint late-seed CPU shard with immutable, atomic receipt publication."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter
from pathlib import Path
import os
import threading
import time

from common97 import *
import reconstruct97 as original


def publish(key,q):
    i=q["candidate_id"]
    actual=T/"reconstruction"/key/f"{i:04d}"/"receipt.json"
    if actual.is_file():
        found=read(actual)
        assert found["sample_id"]==q["sample_id"]
        return found["status"],False
    status,new=original.job(key,q)
    so=original.T/"reconstruction"/key/f"{i:04d}"/"receipt.json"
    found=read(so)
    assert found["sample_id"]==q["sample_id"] and found["status"]==status
    actual.parent.mkdir(parents=True,exist_ok=True)
    try:
        os.link(so,actual)
    except FileExistsError:
        existing=read(actual)
        assert (found["status"],found["cif_sha256"],found["graph_cert_sha256"])==(existing["status"],existing["cif_sha256"],existing["graph_cert_sha256"])
        return status,False
    return status,True


def main(seed=9303, arms=(), n=22):
    verify(M/"formal_requests.sha256")
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    stem="tail" if seed==9303 else "tail_9302_pra"
    original.T=T/(stem+"_work")
    original.local=threading.local()
    original.mutex=threading.Lock()
    original.supervisors=[]
    original.copies()
    keys={k:x for k,x in original.options().items() if x[0]["training_seed"]==seed and (not arms or x[0]["method"] in arms)}
    assert len(keys)==4*(len(arms) if arms else 4)
    start=time.monotonic()
    seen=set()
    waiting=set()
    counts=Counter()
    n_published=0
    try:
        with ThreadPoolExecutor(max_workers=n,thread_name_prefix=f"late_{seed}") as pool:
            while len(seen)<len(keys)*N//BATCH or waiting:
                for k,(c,ti,r) in keys.items():
                    for f in sorted((T/"generation"/k).glob("block_*.json")):
                        if f in seen or len(waiting)>n*6:
                            continue
                        lower=int(f.stem.split("_")[1])
                        payload=read(f)
                        assert payload["weight_sha"]==c["sha256"] and len(payload["records"])==BATCH
                        for q,p in zip(payload["records"],r[lower:lower+BATCH],strict=True):
                            assert q["request_id"]==p["request_id"] and q["rng_seed"]==p["rng"] and q["condition"]==p["condition"]
                            waiting.add(pool.submit(publish,k,q))
                        seen.add(f)
                if waiting:
                    done,waiting=wait(waiting,timeout=1,return_when=FIRST_COMPLETED)
                    for f in done:
                        status,pub=f.result()
                        counts[status]+=1
                        n_published+=int(pub)
                    total=sum(counts.values())
                    if done and total%100<len(done):
                        print("TAIL",total,len(keys)*N,dict(counts),flush=True)
                else:
                    summary=M/"gpu_generation_summary.json"
                    if summary.exists() and any(read(summary)["exit_codes"]):
                        raise RuntimeError("GPU source incomplete")
                    time.sleep(1)
    finally:
        for p in original.supervisors:
            p.stop()
    assert sum(counts.values())==len(keys)*N
    dump(M/(f"reconstruction_{stem}_done.json"),dict(status="PASS",seed=seed,processed=sum(counts.values()),published=n_published,
        workers=n,wall_s=time.monotonic()-start,counts=counts))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--late-9302",action="store_true")
    args=p.parse_args()
    if args.late_9302:
        main(9302,("PRA","PRA-K2"),16)
    else:
        main()
