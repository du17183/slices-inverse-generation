"""Bind CIF artifacts, deduplicate each arm across training seeds, and account timing."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import time

import numpy as np
from pymatgen.core import Structure
from reference65 import matcher,pair

from core115 import *


def endpoint_data(stage):
    src={}
    for root,dec in ((D/stage,"C0"),(P113/"data"/stage,"C2")):
        rep=read(root/"evaluation/work/endpoint_records.json")
        for r in rep:
            if (dec=="C0" and r["policy"]=="C0") or (dec=="C2" and r["policy"]=="MLE"):
                assert r["row_id"] not in src
                src[r["row_id"]]=r
    return src


def distinct(stage,raw):
    pool=read(D/stage/"selection_rows.json")
    first=matcher()
    data={}
    memo={}
    outcomes=[]
    errors=[]
    counts=Counter()

    def parse(e):
        geo=raw[e]["geometry"]
        h=geo["structure_sha256"]
        if h not in data:
            check(geo["structure_json"],h)
            data[h]=Structure.from_dict(read(geo["structure_json"]))
        return h

    for cell in ("A","B","C","D"):
        b=defaultdict(list)
        for r in sorted((r for r in pool if r["cell"]==cell),key=lambda v:(v["target"],v["seed"])):
            s=r["seed"]
            for j,(rid,ok) in enumerate(zip(r["selected_ids"],r["selected_valid"],strict=True),1):
                if ok:
                    assert raw[rid]["geometry"]["parsed"] and raw[rid]["geometry"]["valid"]
                    b[r["target"]].append((rid,s,j))
        for target, ar in sorted(b.items()):
            reps=[]
            for rid,s,j in ar:
                k=parse(rid)
                chosen=None
                for ix,(rep,h) in enumerate(reps):
                    key=tuple(sorted([k,h]))
                    if k==h:
                        same=True
                    elif key in memo:
                        same=memo[key]
                    else:
                        try:
                            same,uncertain=pair(first,data[k],data[h])
                            if uncertain:
                                errors.append(dict(candidate=rid,representative=rep,reason="one-direction match"))
                        except (ValueError,RuntimeError,ArithmeticError,TypeError) as e:
                            same=False
                            errors.append(dict(candidate=rid,representative=rep,reason=repr(e)))
                        memo[key]=same
                    if same:
                        chosen=rep
                        cls=ix+1
                        break
                if chosen is None:
                    chosen=rid
                    reps.append((rid,k))
                    cls=len(reps)
                    counts[cell]+=1
                outcomes.append(dict(cell=cell,target=target,seed=s,rank=j,id=rid,e3_pooled_class=cls,
                                     representative=chosen,structure_sha256=k))
    if outcomes:
        emit(D/stage/"global_unique_ledger.csv",outcomes)
    if errors:
        emit(D/stage/"global_match_diagnostics.csv",errors)
    return {a:counts[a] for a in "ABCD"},len(errors)


def verify_cifs(stage,raw):
    path=D/stage/"paired_candidate_index.csv"
    rr=rows(path)
    ret={}
    old=digests(P113)
    rejected=Counter()
    for a in rr:
        for dc in ("c0","c2"):
            r=raw[a[f"{dc}_id"]]["geometry"]
            f,h=a[f"{dc}_cif"],a[f"{dc}_cif_sha"]
            assert f==(r["cif"] or "") and h==(r["cif_sha256"] or "")
            if not f:
                if h:
                    rejected[r["status"]]+=1
                continue
            p=Path(f)
            if dc=="c2":
                assert old[str(p.relative_to(P113))]==h
            else:
                assert p.is_relative_to(H)
            assert ret.setdefault(p,h)==h
    def verify(x):
        check(*x)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for _ in ex.map(verify,ret.items()):
            pass
    emit(D/stage/"cif_asset_index.csv",[dict(path=str(p),sha256=h) for p,h in sorted(ret.items())])
    return len(ret),dict(rejected)


def cost(stage,raw,global_counts):
    root=D/stage
    new=read(root/"generation_receipt.json")
    old=read(P113/"data"/stage/"generation_receipt.json")
    oldall=sum(x["sampling_seconds"] for q in old["timings"] for x in q["chunks"])
    oldmle=[x for x in old["timings"] if x["model"]["method"]=="MLE"]
    c2_seconds=sum(x["sampling_seconds"] for q in oldmle for x in q["chunks"])
    new_l=read(M/f"{stage}_lease.json")
    old_l=read(P113/"manifests"/("test_completed_lease.json" if stage=="test" else "pilot_lease.json"))
    assert new_l["status"]=="PASS" and new_l["device_released"]
    results=[]
    alloc_by={"C0":new_l["gpu_h"],"C2":old_l["gpu_h"]*c2_seconds/oldall}
    seconds_by={"C0":new["sampling_seconds"],"C2":c2_seconds}
    times=read(root/"selector_time.json")
    summ={r["label"]:r for r in read(root/"summary.json")}
    cpu={}
    for dec,p in (("C0",root),("C2",P113/"data"/stage)):
        q=p/"evaluation/work"
        all_=read(q/"geometry_receipt.json")
        eval_wall=max(read(q/k/"receipt.json")["wall_s"] for k in ("p0","alignn"))
        fingerprint=read(p/"metric_receipt.json")["seconds"]
        full=all_["seconds"]+eval_wall+fingerprint
        fraction=len([r for r in raw.values() if r["policy"]==("C0" if dec=="C0" else "MLE")])/all_["input"]
        cpu[dec]=dict(full_s=full,allocated_s=fraction*full,source_path=str(p),
                      p96_s=all_["seconds"],eval_critical_s=eval_wall,fingerprints_s=fingerprint)
    for cell in "ABCD":
        dec="C0" if cell in "AB" else "C2"
        name="C0" if dec=="C0" else "MLE"
        rr=[r for r in raw.values() if r["policy"]==name]
        q=summ[cell]
        seconds=seconds_by[dec]
        held=alloc_by[dec]
        lat=[r["completion_s"] for r in rr]
        valid=q["counts"]["valid"]
        unique=round(q["unique_ratio"]*q["slots"])
        u=global_counts[cell]
        e2e=held*3600+cpu[dec]["allocated_s"]+times[cell]
        results.append(dict(cell=cell,candidate_requests=len(rr),selected_requests=q["slots"],valid=valid,
                           local_unique=unique,global_unique=u,global_unique_rate=u/q["slots"],
                           sampling_GPU_s=seconds,model_heat_and_diagnostics_s=(new["full_runner_wall_s"] if dec=="C0" else None),
                           allocated_hold_gpu_h=held,decode_host=new_l["host"] if dec=="C0" else "compute-2",
                           p50_generation_request_s=float(np.median(lat)),p95_generation_request_s=float(np.quantile(lat,.95)),
                           selector_seconds=times[cell],selector_us_per_pool=1e6*times[cell]/q["pools"],
                           e2e_amortized_s=e2e,
                           valid_CIF_per_GPU_min=60*valid/seconds,valid_CIF_per_e2e_min=60*valid/e2e,
                           global_unique_per_GPU_h=u/held,local_unique_per_GPU_h=unique/held,
                           gpu_service_s_per_valid=seconds/valid if valid else None,
                           gpu_service_s_per_unique_global=seconds/u if u else None,
                           e2e_s_per_valid=e2e/valid if valid else None,
                           e2e_s_per_unique_global=e2e/u if u else None))
    emit(root/"compute_by_cell.csv",results)
    save(root/"compute_by_cell.json",results)
    save(root/"cost_receipt.json",dict(C0_new_lease=new_l,C2_historical_full_lease=old_l,C2_mle_proportional_gpu_h=alloc_by["C2"],
               historical_c2_cpu_attribution=cpu["C2"],new_c0_cpu=cpu["C0"],
               timing_causal_comparison_supported=False,reason="different hosts and lease windows; exact K/R and decoding RNG supported"))
    return results


def main(stage):
    raw=endpoint_data(stage)
    assert len(raw)==(512 if stage=="pilot" else 4992)
    n,rejected=verify_cifs(stage,raw)
    t0=time.monotonic()
    counts,warnings=distinct(stage,raw)
    cost(stage,raw,counts)
    material=read(D/stage/"metric_receipt.json")
    check(D/stage/"fingerprints.npz",material["fp_sha"])
    save(M/f"{stage}_delivery_evidence.json",dict(status="PASS",paired_requests=len(raw)//2,verified_cif_files=n,
        rejected_with_checksum_but_no_published_cif=rejected,global_unique=counts,global_match_warnings=warnings,
        global_dedup_s=time.monotonic()-t0,
        held_new_gpu_h=read(M/f"{stage}_lease.json")["gpu_h"],c0_metric_sha=sha(D/stage/"pools.json"),
        c2_metric_sha=sha(P113/"data"/stage/"pools.json"),all_selection_recomputable=True))
    print(stage,"CIF verified",n,"global E3",counts,flush=True)


if __name__=="__main__":
    import sys
    main(sys.argv[1])
