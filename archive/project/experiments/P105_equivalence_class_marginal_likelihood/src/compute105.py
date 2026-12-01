"""Count archive prefix sharing and estimate per-arm costs from P104, without model inference."""
from collections import Counter
from itertools import combinations
import math
from statistics import mean,median
import numpy as np
from common105 import *

def prefix(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y: return i
    return min(len(a),len(b))

def nodes(seqs):
    # A trie with token dictionaries: equal graph is insufficient, exact token history is key.
    top={}
    n=0
    for seq in seqs:
        z=top
        for token in seq[:-1]:
            if token not in z:
                z[token]={}
                n+=1
            z=z[token]
    return n

def run():
    train=load(asset(81,"manifests/D20000_rows.json"))
    opts=load(asset(104,"data/P104_training_views_token_ids.json"))
    test=load(asset(62,"equivalent_views/test.json"))
    receipts=rows(asset(104,"reports/P104_training_by_seed.csv"))
    base=load(asset(104,"data/P104_summary.json"))
    cases=[("train",k,v) for k,v in opts.items()]+[("test",r["group"],[r["A0"],r["A1"]]) for r in test]
    out=[]
    for fold,g,x in cases:
        counts=[len(a)-1 for a in x]
        assert len(set(counts))==1 and len(x)==len(set(map(tuple,x)))
        ls=[prefix(a[:-1],b[:-1]) for a,b in combinations(x,2)]
        size=nodes(x)
        out.append(dict(fold=fold,group=g,views=len(x),targets=counts[0],shared_prefix_min=min(ls),shared_prefix_max=max(ls),
           pairwise_prefix_lengths=ls,trie_nodes=size,full_forward_token_positions=sum(counts),
           saved_prefix_positions=sum(counts)-size,saved_prefix_positions_pct=100*(sum(counts)-size)/sum(counts)))
    emit(R/"P105_prefix_budget_by_structure.csv",out)
    n=len(train)
    t=sum(len(x["ids"])-1 for x in train)
    assert t==2876001 and n==20000
    factor_results={}
    def bucket(f):
        r=[x for x in out if x["fold"]==f]
        count=sum(x["full_forward_token_positions"] for x in r)
        shared=sum(x["saved_prefix_positions"] for x in r)
        return dict(groups=len(r),n_scored_views=sum(x["views"] for x in r),target_positions=count,
          exact_trie_positions_saved=shared,ideal_saved_fraction=shared/count,
          shared_prefix_min=int(min(x["shared_prefix_min"] for x in r)),
          shared_prefix_median=float(median(x["shared_prefix_max"] for x in r)),
          shared_prefix_p95=float(np.percentile([x["shared_prefix_max"] for x in r],95)),
          sequence_tokens_median=float(median(x["targets"] for x in r)))
    active={a:mean(float(r["update_cuda_s"]) for r in receipts if r["arm"]==a) for a in ARMS}
    wall={a:mean(float(r["training_wall_s"]) for r in receipts if r["arm"]==a) for a in ARMS}
    peak={a:max(float(r["training_peak_allocated_bytes"])/2**30 for r in receipts if r["arm"]==a) for a in ARMS}
    pr={a:max(float(r["training_peak_reserved_bytes"])/2**30 for r in receipts if r["arm"]==a) for a in ARMS}
    pair_all={x["group"]:x for x in train}
    val=0
    handled=0
    for g,vs in opts.items():
        lengths=len(pair_all[g]["ids"])-1
        assert lengths==len(vs[0])-1
        val+=lengths*(len(vs)-1)
        handled+=lengths
    rowsout=[]
    for method,seq,tokens,estim,assumptions in (
        ("MLE",n,t,active["MLE"],"measured P104 average of 3 seeds"),
        ("REVA",n,t,active["REVA"],"measured P104 average of 3 seeds"),
        ("FVML_all_known",n+1869,t+val,active["MLE"]*(t+val)/t,"extrapolation, same complete 20k pass, token-proportional only"),
        ("FVML_cap2_with_singleton",n+1844,t+handled,active["MLE"]*(t+handled)/t,"extrapolation, K=2 on audited groups else singleton"),
        ("FVML_K2_only_supported_groups",3688,2*handled,active["MLE"]*(2*handled)/t,"not comparable on exposure: domain only 1844"),
        ("IW_ECML_8_hypothetical",8*n,8*t,8*active["MLE"],"requires full q; assumes equal length and 8 distinct scored copies"),
        ("Variational_fixed_q_1",n,t,active["MLE"],"same fixed-q gradient as single-draw REVA; posterior proposal not available"),
        ("Variational_learned_q",None,None,None,"proposal cost, support and score-function variance unknown")):
        measured=method in ARMS
        rowsout.append(dict(method=method,groups=(1844 if method.endswith("only_supported_groups") else n),
            sequences_scored=seq,mean_sequences_per_group=seq/(1844 if method.endswith("only_supported_groups") else n) if seq else None,
            valid_target_tokens=tokens,estimated_token_ratio=tokens/t if tokens else None,
            average_CUDA_update_s=estim,cuda_update_GPU_h=estim/3600 if estim else None,observed=measured,
            measured_training_wall_s=wall[method] if measured else None,
            measured_peak_allocated_GiB=peak[method] if measured else None,measured_peak_reserved_GiB=pr[method] if measured else None,
            matched_equal_token_structure_exposure_equivalent=min(n, t/tokens*(1844 if method.endswith("only_supported_groups") else n)) if tokens else None,
            assumptions=assumptions))
    emit(R/"P105_compute_comparison.csv",rowsout)
    save(D/"P105_compute_summary.json",dict(prefix_train=bucket("train"),prefix_test=bucket("test"),
       token_exposure=t,adv_training_views=1869,extra_view_tokens=val,eligible_original_tokens=handled,training_groups=n,
       full_one_pass_mean_tokens=t/n,history_measured_lease_gpu_h=base["gpu_h"],estimates=rowsout))
    print("P105 CPU prefix and cost PASS",len(out),val,flush=True)

if __name__=="__main__":
    run()
