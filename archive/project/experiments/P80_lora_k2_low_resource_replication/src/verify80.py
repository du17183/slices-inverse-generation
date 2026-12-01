"""Verify immutable inputs, restored training schedules and every result chain."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch

from common79 import seen_sampling as old_seeds
from common80 import ARMS,GPU,OUT,P79,SETTINGS,dump,read,sha,train_seed,training
from lease80_dual import CARDS
from panel80 import PHASES,phase_manifest,phase_roster

read_hash=lru_cache(maxsize=128)(sha)


def audit_phase(name):
    root=OUT/name
    roster=phase_roster(name)
    cases=phase_manifest(name)
    devices=read(root/"configs/device_dispatch.json")
    planned={c:int(k) for k,v in devices["allocation"].items() for c in v}
    assert set(planned)==set(cases) and devices["parity_pass"]
    hashes=[]
    merges=[]
    audited=0
    for case,conf in cases.items():
        assert read_hash(Path(conf["path"]))==conf["sha256"]
        orig=conf["arm"] in ("F0","F1")
        done=read(root/"generation"/case/"done.json")
        assert done["weight_sha"]==conf["sha256"] and done["count"]==len(roster)
        assert done["kv_delta"]<1e-4
        allocation=read(root/"generation"/case/"device_receipt.json")
        assert allocation==dict(card=planned[case],uuid=CARDS[planned[case]],sha256=conf["sha256"])
        if done["merge_delta"] is not None:
            merges.append(done["merge_delta"])
        rows=read(root/"analysis"/f"rows_{case}.json")
        assert len(rows)==len(roster)
        for g in range(0,len(roster),20):
            block=read(root/"generation"/case/f"block_{g:03d}.json")
            assert block["weight_sha"]==conf["sha256"]
            for one,req in zip(block["records"],roster[g:g+20],strict=True):
                k=req["candidate_id"]
                assert k==one["candidate_id"] and req["request_id"]==one["request_id"]==rows[k]["request"]
                assert one["sample_id"]==rows[k]["id"] and req["rng"]==one["rng_seed"]
                assert one["arm"]=="C2" and one["train_seed"]==(None if orig else train_seed(conf["arm"]))
                assert req["condition"]==one["condition"] and req["target_system"]==one["target_system"]
                assert one["temperature"]==conf["temperature"] and one["case"]==case
                rec=read(root/"reconstruction/results"/case/f"{k:04d}.json")
                ev=read(root/"evaluators/alignn"/case/f"{k:04d}.json")
                assert one["sample_id"]==rec["sample_id"]==ev["sample_id"]
                assert rec["reasonable"]==rows[k]["reasonable"]
                assert rows[k]["ALIGNN"]==ev["prediction"] and rows[k]["P0"]==rec.get("eform_proxy")
                if ev["prediction"] is not None:
                    assert rec["reasonable"] and math.isfinite(ev["prediction"]) and ev["error"] is None
                if rec["reasonable"]:
                    p=Path(rec["evidence_dir"])/rec["structure_json"]
                    assert p.is_file() and p.stat().st_size>0
                audited+=1
                hashes.append(ev["weights_sha"])
    cap=len(cases)*len(roster)
    recon=read(root/"reconstruction/formal_receipt.json")
    alignn=read(root/"evaluators/receipt_80.json")
    assert audited==alignn["count"]==recon["n"]==recon["total"]==cap
    assert set(hashes)=={alignn["weights_sha"]}
    result=dict(phase=name,n_per_case=len(roster),cases=len(cases),audited_requests=audited,
                alignn_sha256=alignn["weights_sha"],max_merge_delta=max(merges,default=None))
    print(result,flush=True)
    return result


def check_resume():
    torch.set_num_threads(1)
    results={}
    for a in ARMS:
        root=OUT/"training"/a
        snapshot=torch.load(root/"step_2000.pt",map_location="cpu",weights_only=True)
        resume=torch.load(root/"resume.pt",map_location="cpu",weights_only=True)
        assert resume["step"]==snapshot["step"]==2000 and resume["seed"]==train_seed(a)
        assert resume["totals"]==snapshot["totals"] and resume["model"].keys()==snapshot["model"].keys()
        assert all(torch.equal(v,resume["model"][n]) for n,v in snapshot["model"].items())
        assert all(resume[k].dtype==torch.uint8 and resume[k].numel()>0 for k in ("cpu_rng","cuda_rng"))
        generator=torch.Generator(device="cpu")
        generator.set_state(resume["cpu_rng"])
        assert torch.equal(generator.get_state(),resume["cpu_rng"])
        state=resume["optimizer"]["state"]
        assert state and all(int(q["step"])==2000 for q in state.values())
        results[a]=dict(step=2000,tensor_count=len(snapshot["model"]),optimizer_count=len(state),cuda_rng_n=resume["cuda_rng"].numel())
        del snapshot,resume
    return results


def run():
    receipt=read(OUT/"manifests/data_lock.json")
    for n,v in receipt["P79_inputs"].items():
        assert sha(P79/n)==v
    for z in (1,2,3):
        left,tape=training(f"{z}1")
        right,copy=training(f"{z}2")
        full,_=training(f"{z}3")
        assert left==right and np.array_equal(tape,copy)
        assert {r["group"] for r in left} < {r["group"] for r in full}
        assert len(left)==462 and len(full)==1847
    used=old_seeds()|{read(OUT/"manifests/benchmark.json")["12"]["smoke"]["benchmark_seed"]}
    used|=set(read(OUT/"manifests/gpu0_parity.json")["seed"])
    ids=set()
    for n in PHASES:
        rs=phase_roster(n)
        seeds={q["rng"] for q in rs}
        new_ids={q["request_id"] for q in rs}
        assert len(new_ids)==len(rs) and len(seeds)==len(rs)//20 and not (used&seeds or ids&new_ids)
        used|=seeds
        ids|=new_ids
    p=OUT/"manifests/selection.json"
    assert sha(p)==p.with_suffix(".sha256").read_text().split()[0]
    owners=read(OUT/"manifests/test_arms.json")
    conf=phase_manifest("test")
    for a,q in read(p)["selected"].items():
        assert conf[owners[a]]["sha256"]==q["sha256"] and conf[owners[a]]["step"]==q["step"]
    jobs=read(OUT/"logs/gpu_budget.json")
    assert all(q["status"] is not None and q["uuid"]==CARDS[q["card"]] for q in jobs)
    assert all(q["card"]==0 for q in jobs if q["work"][0]=="train80.py")
    spent=sum(q["wall_s"] for q in jobs)
    assert spent<=14400
    with ProcessPoolExecutor(max_workers=3) as pool:
        endpoints=list(pool.map(audit_phase,PHASES))
    assert len({q["alignn_sha256"] for q in endpoints})==1
    resumes=check_resume()
    dump(OUT/"manifests/integrity.json",dict(status="PASS",hardware={"hostname":"compute-2","training_card":0,"evaluation_cards":CARDS},
       endpoints=endpoints,spent_gpu_s=spent,resume_payloads=resumes,verified_historical_files=len(receipt["P79_inputs"])))
    print("P80 INTEGRITY PASS",flush=True)


if __name__=="__main__":
    run()
