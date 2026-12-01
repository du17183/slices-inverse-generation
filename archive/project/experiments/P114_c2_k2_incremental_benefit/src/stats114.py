"""Independent fixed-seed and target-paired analyses from the frozen eight pools."""
from collections import defaultdict
import json
from math import sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t
from select111 import measure, take

from core114 import *

RATES=("parsed","valid","native","relax","natural_eos","complete_prefix","endpoint_reference_legal",
       "eos_decision_legal","empty_support","token_limit","eform_hit","gap_hit","joint","unique_ratio",
       "max_cluster_share","cluster_coverage","e3_coverage","h1_top1","h1_c2_top1","endpoint_top1",
       "endpoint_c2_top1","eos_recall","eos_c2_recall","continue_specificity","continue_c2_specificity",
       "eos_balanced","eos_c2_balanced","h1_top1_outside","h2_top1","h2_top1_outside")
FINAL=RATES[:17]+("geometry","unique_conditional_geometry","nearest","median_pairwise","angle_geometry",
                 "geometry_clusters","eform_mae","gap_mae","generated_tokens")
CONTRASTS={
    "D2 (G010−G000)": {"G010":1,"G000":-1},
    "D4 (G011−G001)": {"G011":1,"G001":-1},
    "K2 main (PRA off)": {"G010":.5,"G000":-.5,"G011":.5,"G001":-.5},
    "K2×D4 (PRA off)": {"G011":1,"G001":-1,"G010":-1,"G000":1},
    "PRA stratum D2": {"G110":1,"G100":-1},
    "PRA stratum D4": {"G111":1,"G101":-1},
    "PRA stratum interaction": {"G111":1,"G101":-1,"G110":-1,"G100":1},
}
POOL_DIFF={"All K, PRA off":{"K2":1,"MLE":-1},"All K, PRA on":{"PRA-K2":1,"PRA":-1}}
TCRIT=float(t.ppf(.975,2))
NCP80=brentq(lambda d:nct.sf(TCRIT,2,d)+nct.cdf(-TCRIT,2,d)-.8,0,20)


def frac(n,d):
    return n/d if d else None


def audit_stats(records):
    n=len(records)
    eos=sum(int(q["natural_eos"]) for q in records)
    eospart=sum(int(q["empty_support"]) for q in records)
    eos_bad=sum(int(q["eos_invalid"]) for q in records)
    ep=sum(int(q["endpoint_n"]) for q in records)
    invalid=sum(int(q["endpoint_bad"]) for q in records)
    return dict(natural_eos=eos/n, complete_prefix=sum(int(q["complete_prefix"]) for q in records)/n,
                endpoint_reference_legal=frac(ep-invalid,ep),eos_decision_legal=frac(eos,eos+eospart+eos_bad),
                empty_support=eospart/n,token_limit=sum(q["terminal"]=="TOKEN_LIMIT" for q in records)/n,
                generated_tokens=np.mean([int(q["generated_tokens"]) for q in records]).item(),
                address_count=ep,address_violations=invalid,eos_natural_n=eos,eos_sentinel_n=eospart,eos_invalid_n=eos_bad)


def semantic_layer():
    raw=rows(OUT/"candidate_c2_replay_and_cif_index.csv")
    by={r["record_id"]:r for r in raw}
    selections={(r["seed"],r["target"],r["group"]):r for r in read(TEST/"eight_group_selection.json")}
    groups=defaultdict(dict)
    pools=defaultdict(dict)
    for q in read(TEST/"pools.json"):
        s,z,arm=q["seed"],q["target_id"],q["policy"]
        r=q["rows"]
        assert len(r)==8 and [v["draw"] for v in r]==list(range(8))
        for v in r:
            p=by[v["id"]]
            assert (p["model"],int(p["seed"]),p["target"],int(p["draw"]))==(arm,s,z,v["draw"])
            assert (p["cif"] or None,p["cif_sha"] or None)==(v["cif"],v["cif_sha"])
            assert (p["parsed"]=="True",p["native_graph"]=="True")== (bool(v["parsed"]),bool(v["native"]))
        qstat=measure(q,range(8),8)|audit_stats([by[v["id"]] for v in r])
        qstat.update(eligible_n=sum(v["valid"] and v["fingerprint"] and v["score"] is not None and v["P0_error"]<=.35 for v in r))
        pools[s,z][arm]=qstat
        for code in GROUPS:
            chosen=selections[s,z,code]
            if chosen["model"]!=arm:
                continue
            idx, log=take(r,q["distance"],chosen["method"],3,s,z)
            ev=measure(q,idx,8)
            for k,v in ev.items():
                assert json.loads(json.dumps(v))==chosen[k],(s,z,code,k,v,chosen[k])
            assert sum(t["reason"]=="quality-fallback" for t in log)==chosen["quality_fallback"]
            groups[s,z][code]=chosen|audit_stats([by[r[j]["id"]] for j in idx])
    assert len(pools)==len(groups)==312
    assert all(set(q)==set(GROUPS) for q in groups.values())
    assert all(set(q)==set(ARMS) for q in pools.values())
    return groups,pools


def teacher_layer():
    result=defaultdict(dict)
    for r in rows(OUT/"teacher_c2_replay_diagnostic.csv"):
        s,z,arm=int(r["seed"]),r["target"],r["model"]
        def counts(k):
            return int(r.get(k) or 0)
        h1, ep, eos, neg, h2=(counts(k) for k in ("h1_n","endpoints","eos_positive_n","eos_eligible_continue_n","h2_n"))
        h1_recall=frac(counts("eos_raw_true_positive"),eos)
        h1_masked_recall=frac(counts("eos_masked_true_positive"),eos)
        tnr=frac(counts("eos_raw_true_negative"),neg)
        tnr_masked=frac(counts("eos_masked_true_negative"),neg)
        result[s,z][arm]=dict(h1_top1=frac(counts("h1_raw_correct"),h1),
          h1_c2_top1=frac(counts("h1_masked_correct"),h1),
          h1_top1_outside=frac(counts("h1_outside_c2"),h1),
          endpoint_top1=frac(counts("endpoint_raw_correct"),ep),
          endpoint_c2_top1=frac(counts("endpoint_masked_correct"),ep),
          eos_recall=h1_recall,eos_c2_recall=h1_masked_recall,continue_specificity=tnr,continue_c2_specificity=tnr_masked,
          eos_balanced=(h1_recall+tnr)/2 if tnr is not None else None,
          eos_c2_balanced=(h1_masked_recall+tnr_masked)/2 if tnr_masked is not None else None,
          h2_top1=frac(counts("h2_raw_correct"),h2),
          h2_top1_outside=frac(counts("h2_outside_after_true_intervening"),h2))
    return result


def infer(data, terms, fields, target_order, boot, layer):
    out=[]
    for contrast, weights in terms.items():
        assert sum(weights.values())==0
        for metric in fields:
            vals=np.array([[[data[s,z][name][metric] for name in weights] for z in target_order]
                           for s in SEEDS],dtype=float)
            w=np.array(list(weights.values()),dtype=float)
            ok=np.isfinite(vals).all(-1)
            if not ok.any():
                continue
            x=np.where(ok,(np.nan_to_num(vals)*w).sum(-1),np.nan)
            xp=np.where(ok,(np.nan_to_num(vals)*np.maximum(w,0)).sum(-1),np.nan)
            xm=np.where(ok,(-np.nan_to_num(vals)*np.minimum(w,0)).sum(-1),np.nan)
            pairs=ok.sum(0)
            avail=pairs>0
            dmean=np.divide(np.nansum(x,axis=0),pairs,out=np.zeros(len(pairs)),where=avail)
            z=EMAIL_REDACTED(float)
            boot_diff=np.divide(boot@dmean,z,out=np.full(len(z),np.nan),where=z>0)
            valid_seed=[frac(np.nansum(a),i) for a,i in zip(x,ok.sum(1),strict=True)]
            obs=[s for s in valid_seed if s is not None]
            mean=float(np.mean(obs))
            sd=float(np.std(obs,ddof=1)) if len(obs)>1 else None
            ci=[mean-TCRIT*sd/sqrt(3),mean+TCRIT*sd/sqrt(3)] if len(obs)==3 else None
            lo,hi=np.nanquantile(boot_diff,[.025,.975])
            # This matches the old target-first analysis for complete target/seed tables.
            both=np.isfinite(boot_diff)
            assert both.any()
            ni=float(np.nanquantile(boot_diff, .05/4))
            out.append(dict(layer=layer,contrast=contrast,metric=metric,unit="pp" if metric in RATES else "native",
                       effect=mean,seed_sd=sd,seed_ci95=ci,seed_values=valid_seed,
                       target_effect=float(np.mean(dmean[avail])),target_ci95=[float(lo),float(hi)],
                       simultaneous_four_lcb_target_bootstrap=ni,
                       seed80_mde=NCP80*sd/sqrt(3) if sd and len(obs)==3 else None,
                       seeds=len(obs),targets=int(avail.sum()),seed_target_pairs=int(ok.sum()),
                       weighted_positive_mean=float(np.nanmean(xp)),weighted_negative_mean=float(np.nanmean(xm))))
    return out


def arm_values(data, fields, target_order, layer):
    out=[]
    for arm in next(iter(data.values())):
        for metric in fields:
            vals=[]
            for seed in SEEDS:
                rr=[data[seed,z][arm][metric] for z in target_order]
                obs=[v for v in rr if v is not None]
                vals.append(float(np.mean(obs)) if obs else None)
            observed=[f for f in vals if f is not None]
            out.append(dict(layer=layer, arm=arm,metric=metric,unit="percent" if metric in RATES else "native",
               mean=float(np.mean(observed)) if observed else None,
               seed_sd=float(np.std(observed,ddof=1)) if len(observed)>1 else None,
               **{f"seed_{s}":v for s,v in zip(SEEDS,vals,strict=True)}))
    return out


def compare_archived(effects):
    pool={(d["contrast"],d["metric"]):d for d in rows(TEST/"pool_paired_effects.csv")}
    proof=[]
    for x in effects:
        historical=None
        if x["layer"]=="all-candidates" and x["contrast"]=="All K, PRA off":
            historical=pool.get(("K2-MLE",x["metric"]))
        if historical is None or x["seed_target_pairs"]!=312:
            continue
        assert np.isclose(float(historical["effect"]),x["effect"],atol=1e-10,rtol=0)
        assert np.allclose(json.loads(historical["ci95"]),x["target_ci95"],atol=1e-10,rtol=0)
        proof.append(x["metric"])
    assert len(proof)>=12
    return proof


def main():
    assert read(MANIFESTS/"replay_verification.json")["status"]=="PASS"
    groups,pools=semantic_layer()
    titles=sorted({z for _,z in groups})
    boot=np.random.default_rng(1132026).multinomial(104,np.repeat(1/104,104),size=20000).astype(float)
    teach=teacher_layer()
    teacher_fields=RATES[17:]
    effects=infer(groups,CONTRASTS,FINAL,titles,boot,"selected")
    effects+=infer(pools,POOL_DIFF,(*FINAL,"eligible_n"),titles,boot,"all-candidates")
    effects+=infer(teach,POOL_DIFF,teacher_fields,titles,boot,"teacher")
    arm=arm_values(groups,FINAL,titles,"selected")+arm_values(pools,(*FINAL,"eligible_n"),titles,"all-candidates")+arm_values(teach,teacher_fields,titles,"teacher")
    proof=compare_archived(effects)
    emit(OUT/"paired_statistics.csv",effects)
    save(OUT/"paired_statistics.json",effects)
    emit(OUT/"arm_mean_sd_by_seed.csv",arm)
    save(OUT/"arm_mean_sd_by_seed.json",arm)
    emit(OUT/"selected_by_target_seed.csv",[(dict(seed=s,target=z)|q) for (s,z),arms in groups.items()
          for q in arms.values()])
    emit(OUT/"raw_pool_by_target_seed.csv",[dict(seed=s,target=z,model=a,**q) for (s,z),arms in pools.items()
          for a,q in arms.items()])
    save(MANIFESTS/"statistics_verification.json",dict(status="PASS", targets=len(titles),training_seeds=list(SEEDS),
          target_bootstrap_repetitions=20000,selected_cells=sum(map(len,groups.values())),full_pool_cells=sum(map(len,pools.values())),
          reproduced_p113_full_pool_estimates=proof,recounted_p113_selected_metrics=True))
    print("Effects",len(effects),"verified P113 matches",len(proof),flush=True)


if __name__=="__main__":
    main()
