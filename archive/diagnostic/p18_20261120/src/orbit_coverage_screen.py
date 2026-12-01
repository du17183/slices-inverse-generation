"""S0-only archive check, separate from registered main cohort."""
import hashlib
import json
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

from orbit_initialization import detect_orbit
from periodic_graph_equivalence import equivalent
from periodic_graph_validator import parse_text
from p18_common import OUT,P16,P17,load_manifest,put,read_csv,store_csv
from prepare_dataset import archive_index,p1_cif,signature,strict_hash


def worker(row):
    try:
        s=p1_cif(Path(row["stage0"]))
        orbit,reason=detect_orbit(s,row["crystal_system"],row["encoded"])
        return {**row,"status":"OPERATIONS_VERIFIED" if orbit else "UNAVAILABLE","reason":reason,
                "observed_tol":orbit.tol if orbit else None}
    except Exception as e:
        return {**row,"status":"FAIL","reason":f"{type(e).__name__}: {e}"}


def main():
    warnings.filterwarnings("ignore")
    records=load_manifest()
    existing={r["candidate_id"] for r in records}
    source=P17/"results/p17/A_eval"
    p17=archive_index(P17)
    p16=archive_index(P16)
    strict_hash(source/"request_outcomes.csv",P17,p17)
    strict_hash(source/"decode/decode_progress.jsonl",P17,p17)
    outcomes=read_csv(source/"request_outcomes.csv")
    # The decoder receipt is used solely as the identity and path map for S0.
    with (source/"decode/decode_progress.jsonl").open() as f:
        saved={r["candidate_id"]:r["structures"][0] for r in (json.loads(l) for l in f) if r.get("structures")}
    bins=defaultdict(deque)
    seen=set()
    lookup=defaultdict(list)
    for r in records:
        node=parse_text(r["text"])
        seen.add(r["text"])
        lookup[signature(node)].append(node)
    ordering=lambda row:hashlib.sha256(("P18-coverage:"+row["candidate_id"]).encode()).hexdigest()
    for r in sorted(outcomes,key=ordering):
        if r["arm"]=="Reserve" and r["full_structure"]=="True" and r["candidate_id"] not in existing:
            bins[r["train_seed"],r["crystal_system"]].append(r)
    queue=[]
    while len(queue)<120 and any(bins.values()):
        for key in sorted(bins):
            if len(queue)==120 or not bins[key]:
                continue
            r=bins[key].popleft()
            text=r["SLICES"]
            if text in seen:
                continue
            node=parse_text(text)
            if any(equivalent(x,node)=="EQUIVALENT" for x in lookup[signature(node)]):
                continue
            path=Path(saved[r["decode_id"]])
            parent,index=(P17,p17) if path.is_relative_to(P17) else (P16,p16)
            queue.append({k:r[k] for k in ("candidate_id","crystal_system","train_seed")}|
                         dict(stage0=str(path),sha256=strict_hash(path,parent,index),encoded=node.space_group))
            seen.add(text)
            lookup[signature(node)].append(node)
    with ProcessPoolExecutor(max_workers=8) as pool:
        result=list(pool.map(worker,queue))
    counts=Counter(r["status"] for r in result)
    put(OUT/"supplemental_orbit_availability.json",dict(n=len(result),counts=counts,used_for_decision=False))
    store_csv(OUT/"supplemental_orbit_availability.csv",result)
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
