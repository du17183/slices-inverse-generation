"""Check handoff receipts, release P91 contexts and seal stable artifacts."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import time

from common91 import *

def run():
    q=read(ROOT/"runtime/evaluation_stage.json")
    assert q["stage"]=="complete"
    m=ROOT/"manifests"
    for track in ("protocol","baseline_source","data_freeze","component_registry","components_source","evaluation_source",
                  "replication_gate","dev_freeze","test_freeze","c0_freeze","budget_freeze"):
        verify(m/f"{track}.sha256")
    for file in m.glob("P91_mask_plan_*.sha256"):
        verify(file)
    ledger=read(ROOT/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in ledger)
    total=sum(x["wall_s"] for x in ledger)
    assert 0<total<=AUTH["max_gpu_seconds"]
    expected=set(AUTH["cards"].values())
    assert {x["uuid"] for x in ledger}<=expected
    usage=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True,timeout=10)
    here=[x for x in usage.splitlines() if x.split(",")[0].strip() in expected]
    observed={q["pid"] for s in (ROOT/"logs/gpu_observations.jsonl").read_text().splitlines() if "pid" in (q:=json.loads(s))}
    alive={int(x.split(",")[1].strip()) for x in here if x.count(",")==2}&observed
    assert not alive,alive
    dump(m/"resource_release.json",dict(gpu_seconds=total,P91_contexts_remaining=[],checked_at_epoch=time.time(),
        observed_by_card=AUTH["cards"],other_processes=here))
    out=ROOT/"SHA256SUMS"
    paths=sorted(p for p in ROOT.rglob("*") if p.is_file() and "runtime" not in p.relative_to(ROOT).parts and "__pycache__" not in p.parts
                 and p not in (out,ROOT/"logs/seal.log") and not p.name.endswith((".partial",".lock")))
    with ThreadPoolExecutor(max_workers=10) as ex:
        data=list(ex.map(sha,paths))
    tmp=out.with_suffix(".partial")
    tmp.write_text("".join(f"{h}  {p.relative_to(ROOT)}\n" for p,h in zip(paths,data,strict=True)))
    tmp.replace(out)
    print("P91 SEALED",len(paths),total,flush=True)

if __name__=="__main__":
    run()
