"""Seal completed artifacts after checking lease release and constituent freezes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
from common87 import *

def verify(f,root):
    for line in f.read_text().splitlines():
        expected,name=line.split("  ",1)
        assert sha(root/name)==expected,(f,name)

def run():
    assert (ROOT/"runtime/stage.txt").read_text().strip().endswith(" COMPLETE")
    for f in ("protocol","input_freeze","evaluation_stage"):
        verify(ROOT/"manifests"/f"{f}.sha256",ROOT)
    for seed in RUNS:
        directory_seed=directory(seed)
        for f in sorted((directory_seed/"manifests").glob("*_freeze.sha256")):
            verify(f,directory_seed)
    ledger=read(ROOT/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in ledger)
    used=sum(x["wall_s"] for x in ledger)
    assert 0<used<=AUTH["max_gpu_seconds"]
    uuids=set(AUTH["cards"].values())
    assert {x["uuid"] for x in ledger}<=uuids
    own=set()
    for f in (ROOT/"runs").rglob("gpu_observations.jsonl"):
        own.update(x["pid"] for line in f.read_text().splitlines() if "pid" in (x:=json.loads(line)))
    devices=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"],text=True,timeout=10)
    here=[row for row in devices.splitlines() if row.split(",")[0].strip() in uuids]
    busy={int(row.split(",")[1].strip()) for row in here if row.count(",")==2}&own
    assert not busy,busy
    dump(ROOT/"manifests/resource_release.json",dict(cards=AUTH["cards"],gpu_seconds=used,child_pids=sorted(own),
         P87_contexts_remaining=[],left_on_device_from_other_jobs=here,checked_at_epoch=time.time()))
    skip={"SHA256SUMS","SHA256SUMS.partial","logs/seal.log","logs/gpu_budget.lock"}
    paths=[]
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
            continue
        name=p.relative_to(ROOT)
        if "runtime" in name.parts or str(name) in skip:
            continue
        paths.append(p)
    paths.sort()
    with ThreadPoolExecutor(max_workers=10) as ex:
        values=list(ex.map(sha,paths))
    f=ROOT/"SHA256SUMS.partial"
    f.write_text("".join(f"{h}  {p.relative_to(ROOT)}\n" for p,h in zip(paths,values,strict=True)))
    f.replace(ROOT/"SHA256SUMS")
    print("P87 SEALED",len(paths),used,flush=True)

if __name__=="__main__":
    run()
