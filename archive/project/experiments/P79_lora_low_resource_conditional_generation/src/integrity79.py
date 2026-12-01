"""Check each arm, physical sample, object receipt, and endpoint chain."""
from pathlib import Path
import math
import os

from common79 import ARMS, NEW, OLD, OPTIONS, OUT, P78, arm_manifest, load_training, phase, read, roster, sha


def panel(name,occupied):
    common=roster(name)
    ids={q["request_id"] for q in common}
    seeds={q["rng"] for q in common}
    assert not occupied["ids"]&ids and not occupied["seeds"]&seeds
    assert len(ids)==len(common) and len(seeds)==len(common)//20
    assert all(q["condition"]["formation_energy_per_atom"]==-1 for q in common)
    occupied["ids"].update(ids)
    occupied["seeds"].update(seeds)
    root=phase(name)
    count=0
    merges=[]
    for k,entry in arm_manifest(name).items():
        assert sha(Path(entry["path"]))==entry["sha256"],k
        base=root/"generation"/k
        g=read(base/"done.json")
        assert g["count"]==len(common) and g["weight_sha"]==entry["sha256"]
        assert g["temperature"]==entry["temperature"]
        assert g["kv_max_abs"]<=1e-4
        if g["merge_max_abs"] is not None:
            merges.append(g["merge_max_abs"])
        assert len(list(base.glob("block_*.json")))==len(common)//20
        match=read(root/"analysis"/f"rows_{k}.json")
        for i in range(0,len(common),20):
            req=common[i:i+20]
            z=read(base/f"block_{i:03}.json")
            assert z["weight_sha"]==entry["sha256"]
            for q,r in zip(req,z["records"],strict=True):
                j=q["candidate_id"]
                a=read(root/"reconstruction/results"/k/f"{j:04}.json")
                b=read(root/"evaluators/alignn"/k/f"{j:04}.json")
                assert q["request_id"]==r["request_id"]==a["request_id"]==match[j]["request"]
                assert r["sample_id"]==a["sample_id"]==b["sample_id"]==match[j]["id"]
                assert q["batch_id"]==r["batch_id"]==a["batch_id"]
                assert q["rng"]==r["rng_seed"]==a["rng_seed"]
                assert r["arm"]=="C2" and r["temperature"]==entry["temperature"]
                assert r["train_seed"]==(None if entry["step"]==0 else OPTIONS["train_seed"])
                assert r["condition"]==q["condition"] and q["target_system"]==r["target_system"]
                if a["reasonable"]:
                    assert a["structure_json"] and (Path(a["evidence_dir"])/a["structure_json"]).stat().st_size>0
                if b["prediction"] is not None:
                    assert a["reasonable"] and math.isfinite(b["prediction"]) and not b["error"]
                count+=1
    assert count==len(common)*len(arm_manifest(name))
    reconstruction=read(root/"reconstruction/formal_receipt.json")
    evaluation=read(root/"evaluators/receipt_78.json")
    assert count==evaluation["count"]==reconstruction["n"]==reconstruction["total"]
    return dict(physical_cases=len(arm_manifest(name)),n_per_case=len(common),audited_requests=count,
                max_adapter_merge_difference=max(merges,default=None),frozen_evaluator_sha256=evaluation["weights_sha"])


def run():
    d,t=load_training("D25")
    b,_=load_training("D100")
    assert len(d)==462 and len(b)==1847
    assert {r["group"] for r in d}<{r["group"] for r in b}
    assert t.shape==(2000,32)
    log=read(OUT/"logs/gpu_budget.json")
    assert all(j["status"] is not None for j in log) and sum(j["wall_s"] for j in log)<OPTIONS["total_gpu_s"]
    assert {j["card"] for j in log}=={5,6} and {j["host"] for j in log}=={"compute-2"}
    p=OUT/"manifests/selected_steps.json"
    assert sha(p)==p.with_suffix(".sha256").read_text().split()[0]
    for a,test in read(OUT/"manifests/test_arms.json").items():
        if a in ARMS:
            chosen=read(p)["selected"][a]
            assert (test["step"],test["sha256"])==(chosen["step"],chosen["sha256"])
    n=read(OUT/"configs/test_dispatch.json")["n"]
    assert n>=96
    stages={}
    predecessor=read(OLD/"manifests/requests.json")+read(P78/"manifests/dev_requests.json")+read(P78/"manifests/test_requests.json")
    tester=read(OUT/"runtime/bench_6_A4/done.json")["smoke"]
    used=dict(ids={q["request_id"] for q in predecessor+tester["benchmark_requests"]},
              seeds={q["rng"] for q in predecessor+tester["benchmark_requests"]}|{90794312})
    used["seeds"].update(q["rng_seed"] for q in read(OLD/"generation/benchmark/block_000.json")["records"])
    for name in ("dev","test","comparability"):
        stages[name]=panel(name,used)
    assert len({v["frozen_evaluator_sha256"] for v in stages.values()})==1
    for a in NEW:
        item=read(OUT/"training"/a/"done.json")
        assert item["totals"]["exposures"]==64000
    from common79 import dump
    dump(OUT/"manifests/integrity_receipt.json",dict(status="PASS",panels=stages,data_group_count=[len(d),len(b)],
           test_n=n,actual_gpu_hours=sum(j["wall_s"] for j in log)/3600))
    print("INTEGRITY PASS", stages,flush=True)


if __name__=="__main__":
    run()
