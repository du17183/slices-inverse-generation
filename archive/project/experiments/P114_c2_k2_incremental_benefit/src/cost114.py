"""Keep training, historical GPU leases and inference resources separate."""
from collections import defaultdict
from math import sqrt

import numpy as np
from scipy.stats import t

from core114 import *


def main():
    resources={}
    p93idx=archived_hashes(P93)
    def frozen(path):
        require_hash(path,p93idx[str(path.relative_to(P93))])
        resources[str(path)]=p93idx[str(path.relative_to(P93))]
        return path

    dispatch=frozen(P93/"logs/dispatch.log")
    leases={}
    for line in dispatch.read_text().splitlines():
        fields=line.split()
        if len(fields)!=7 or fields[0]!="GPU":
            continue
        _,s,phase,arm,card,result,sec=fields
        if phase=="train" and result=="0":
            assert (int(s),arm) not in leases
            leases[int(s),arm]=(int(card),float(sec))
    training=[]
    for seed in SEEDS:
        for arm in ARMS:
            p=P93/f"runs/{seed}/training/{arm}"
            d=read(frozen(p/"done.json"))
            stats=read(frozen(p/"step_2000.json"))
            assert d["total_updates"]==stats["step"]==2000
            totals=stats["totals"]
            assert d["totals"]==totals
            card,seconds=leases[seed,arm]
            assert d["physical_card"]==card
            training.append(dict(seed=seed,model=arm,physical_gpu=card,updates=2000,main_tokens=totals["tokens"],
              auxiliary_tokens=totals["auxiliary_tokens"],total_labels=totals["tokens"]+totals["auxiliary_tokens"],
              parameters=d["parameters"],head_parameters=d["head_parameters"],cuda_update_s=totals["gpu_event_s"],
              cuda_ms_per_update=totals["gpu_event_s"]/2,training_loop_ms_per_update=totals["step_wall_s"]/2,
              train_full_clock_s=stats["complete_training_clock_s"],gpu_hold_s=seconds,gpu_hold_h=seconds/3600,
              peak_allocated_bytes=d["peak_allocated_bytes"]))
    emit(OUT/"training_resources.csv",training)

    archive=read(TEST/"generation_receipt.json")
    inference=[]
    for a in archive["timings"]:
        m=a["model"]
        arm,s=m["method"],m["training_seed"]
        secs=sum(r["sampling_seconds"] for r in a["chunks"])
        inference.append(dict(seed=s,model=arm,candidates=a["requests"],checkpoint_sha=m["sha256"],
          gpu_service_s=secs,gpu_service_h=secs/3600,average_service_ms_per_candidate=1000*secs/a["requests"],
          decode_rows=sum(r["physical_rows"] for r in a["chunks"]),
          batch_iterations=sum(r["token_iterations"] for r in a["chunks"]),
          original_stopped_but_preserved=a["replayed_from_previous_lease"],
          dense_parity=a["chunks"][0]["parity"]["max_abs"],peak_allocated_bytes=a["peak_allocated_bytes"],
          peak_reserved_bytes=a["peak_reserved_bytes"]))
    emit(OUT/"inference_resources_by_seed.csv",inference)

    hist=[]
    profiles={"updates":"step_2000","tokens":"tokens","clock":"full120"}
    for s in SEEDS:
        root=P93/f"runs/{s}"
        d=read(frozen(root/"budget/analysis/metrics.json"))
        for scope,stem in profiles.items():
            for a in ("MLE","K2"):
                q=d[f"{a}-{scope}"]
                p=root/f"training/{a}/{stem}.json"
                f=read(frozen(p))
                assert q["n"]==100 and q["step"]==f["step"]
                hist.append(dict(study="P93",budget=scope,seed=s,model=a,n=q["n"],
                   step=q["step"],main_tokens=f["totals"]["tokens"],auxiliary_tokens=f["totals"]["auxiliary_tokens"],
                   clock_s=f["complete_training_clock_s"],event_s=f["totals"]["gpu_event_s"],
                   alignn_joint_pp=q["metrics"]["ALIGNN"]["joint"],p0_joint_pp=q["metrics"]["P0"]["joint"],
                   reasonable_pp=q["metrics"]["ALIGNN"]["reasonable"],unique_pp=q["metrics"]["ALIGNN"]["unique"],
                   source=str(root/"budget/analysis/metrics.json"),snapshot_sha256=p93idx[str(p.with_suffix(".pt").relative_to(P93))]))
    p83=P83/"reports/P83_experiment_summary.csv"
    require_hash(p83,archived_hashes(P83)[str(p83.relative_to(P83))])
    resources[str(p83)]=sha(p83)
    for r in rows(p83):
        hist.append(dict(study="P83",budget=r["budget"],seed=int(r["seed"]),model=r["method"],n=int(r["requests"]),
          step=int(r["step"]),main_tokens=int(r["main_tokens"]),auxiliary_tokens=int(r["auxiliary_tokens"]),
          clock_s=None,event_s=float(r["event_s"]),alignn_joint_pp=float(r["ALIGNN_joint_pp"]),
          p0_joint_pp=float(r["P0_joint_pp"]),reasonable_pp=float(r["reasonable_pp"]),unique_pp=float(r["unique_pp"]),
          source=str(p83),snapshot_sha256=None))
    emit(OUT/"historical_budget_panel.csv",hist)
    ci=defaultdict(dict)
    for r in hist:
        key=(r["study"],r["budget"])
        ci[key].setdefault(r["seed"],{})[r["model"]]=r
    differences=[]
    for (study,budget),block in ci.items():
        assert len(block)==3 and all(set(v)=={"K2","MLE"} for v in block.values())
        for field in ("alignn_joint_pp","p0_joint_pp","reasonable_pp","unique_pp"):
            d=np.array([block[s]["K2"][field]-block[s]["MLE"][field] for s in sorted(block)])
            mu,sd=float(d.mean()),float(d.std(ddof=1))
            half=float(t.ppf(.975,2)*sd/sqrt(3))
            differences.append(dict(study=study,budget=budget,metric=field,effect=mu,seed_sd=sd,
                                    seed_ids=sorted(block),seed_differences=d.tolist(),seed_ci95=[mu-half,mu+half]))
    emit(OUT/"historical_budget_differences.csv",differences)
    save(OUT/"historical_budget_differences.json",differences)
    save(MANIFESTS/"cost_source_identities.json",resources)
    print("Cost",len(training),len(inference),"derived",len(differences),"budget contrasts",flush=True)


if __name__=="__main__":
    main()
