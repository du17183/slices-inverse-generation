"""Verify released GPU contexts and seal only stable artifacts after drivers exit."""
import csv
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from core86 import AUTH, OUT, sha, dump, read

def main():
    assert (OUT/"runtime/evaluation_status.txt").read_text().strip().endswith(" COMPLETE")
    ledger=read(OUT/"logs/gpu_budget.json")
    assert all(row["status"] is not None for row in ledger)
    held=sum(row["wall_s"] for row in ledger)
    assert held<=AUTH["max_gpu_seconds"]
    allowed=set(AUTH["cards"].values())
    assert {q["uuid"] for q in ledger} <= allowed
    identities={d["pid"] for line in (OUT/"logs/gpu_observations.jsonl").read_text().splitlines() if "pid" in (d:=json.loads(line))}
    listing=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],
        timeout=8,text=True)
    active=[v for v in listing.splitlines() if v.split(",")[0].strip() in allowed]
    still={int(v.split(",")[1].strip()) for v in active if v.count(",")==2}&identities
    assert not still, still
    dump(OUT/"manifests/resource_release.json",dict(time=time.time(),cards=AUTH["cards"],p86_gpu_seconds=held,
        p86_child_pids=sorted(identities),p86_contexts_remaining=sorted(still),occupied_entries_from_other_pids=active))
    frozen=sorted((OUT/"manifests").glob("*freeze.sha256"))
    frozen.extend(OUT/"manifests"/f"{n}.sha256" for n in ("user_protocol","round1_contract","architecture_transfer_lock","allocator_recovery_contract","evaluation_contract"))
    for f in frozen:
        for line in f.read_text().splitlines():
            expect,name=line.split("  ",1)
            assert sha(OUT/name)==expect,(f,name)
    exclude={"SHA256SUMS","SHA256SUMS.partial","logs/gpu_budget.lock","logs/seal.log"}
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and
        not str(p.relative_to(OUT)).startswith("runtime/") and str(p.relative_to(OUT)) not in exclude)
    with ThreadPoolExecutor(max_workers=10) as pool:
        sums=list(pool.map(sha,paths))
    text="".join(f"{v}  {p.relative_to(OUT)}\n" for p,v in zip(paths,sums,strict=True))
    f=OUT/"SHA256SUMS.partial"
    f.write_text(text)
    f.replace(OUT/"SHA256SUMS")
    print("Verified identity freezes and context release. Sealed",len(paths),"records",flush=True)

if __name__=="__main__":
    main()
