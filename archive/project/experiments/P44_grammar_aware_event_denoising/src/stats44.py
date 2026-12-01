"""Statistical readout on a fixed single-training-seed, paired request cohort."""
from collections import Counter
from pathlib import Path

import numpy as np

from data44 import *


def quant(x):
    x=np.asarray(x,dtype=float)
    keep=x[np.isfinite(x)]
    return [float(y) for y in np.quantile(keep,[.025,.975])] if len(keep) else None


def ratio(x,y):
    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)
    return np.divide(x,y,out=np.full(np.broadcast(x,y).shape,np.nan),where=y>0)


def pair_metric(a,b,counts):
    av,aa=a
    bv,bb=b
    v=float(ratio(av.sum(),aa.sum()))
    w=float(ratio(bv.sum(),bb.sum()))
    va=ratio(counts@av,counts@aa)
    vb=ratio(counts@bv,counts@bb)
    delta=v-w
    ok=bool(np.isfinite(delta))
    return dict(left=v if np.isfinite(v) else None,right=w if np.isfinite(w) else None,
        delta=delta if ok else None,ci=quant(va-vb),relative=delta/w if ok and w else None,
        relative_ci=quant(ratio(va-vb,vb)),denom_left=float(aa.sum()),denom_right=float(bb.sum()))


def boot(n,tag):
    rng=np.random.default_rng(derived("boot",PLAN["bootstrap_seed"],tag))
    return rng.multinomial(n,np.full(n,1./n),size=PLAN["bootstrap_draws"]).astype(float)


def preparation(arm,dec):
    p=HERE/"runs"/arm/dec
    rr=sorted(data(p/"endpoints.json"),key=lambda r:r["candidate_id"])
    g=data(p/"decode_timing.json")
    c=data(p/"cpu_timing.json")
    mt=data(p/"matching.json")
    assert len(rr)==128 and len({r["request_id"] for r in rr})==128
    by={r["batch_id"]:r["wall_with_pack_s"] for r in g["blocks"]}
    cpu={r["batch_id"]:r["cpu_wall_s"] for r in c["batches"]}
    for r in rr:
        b=r["batch_id"]
        r["runtime_s"]=(by[b]+cpu[b]+mt["batch_clock"][str(b)])/PLAN["sampling_batch"]
    stage_times={k:sum(r.get("stage_wall",{}).get(k,0.) for r in rr) for k in ("syntax_s","parse_s","graph_s","reconstruct_s")}
    num=len(rr)
    rough=sum(x["reasonable"] for x in rr)
    eligible=sum(x["eligible"] for x in rr)
    unique=sum(x["unique_rep"] for x in rr)
    excludes=sum(x["testing_match"] for x in rr)
    errors=[x["condition_proxy_error"] for x in rr if x["eligible"] and x["condition_proxy_error"] is not None]
    n_hit=sum(x["proxy_hit_eligible"] for x in rr)
    first_lengths=[x["first_eos"] for x in rr if x["first_eos"] is not None]
    n_long=sum(x["long_sequence"] for x in rr)
    close=sum(x["long_sequence"] and not x["eos_error"] for x in rr)
    full=sum(x["full_reconstruction"] for x in rr)
    t=g["gpu_decode_s"]+c["cpu_wall_s"]+mt["seconds"]
    assert abs(t-sum(r["runtime_s"] for r in rr))<1e-7
    pres=data(HERE/"runs"/arm/"pretrain/training.json")
    cond=data(HERE/"runs"/arm/"conditional/training.json")
    arm_gpu_s=next(r["wall_s"] for r in data(D/"gpu_receipt.json")["subprocesses"] if r["arm"]==arm and
                    r["script"]=="train44")
    vals=dict(arm=arm,decode=dec,requests=num,syntax=sum(r["syntax_valid"] for r in rr),
         parsed=sum(r["parse_ok"] for r in rr),periodic_graph=sum(r["native_graph_ok"] for r in rr),
         reconstructed=full,reasonable_raw=rough,reasonable=eligible,reasonable_rate=eligible/num,
         reasonable_of_reconstructed=rough/full if full else None,unique=unique,
         actual_training_matches=sum(x["actual_training_match"] for x in rr),
         actual_train_excluded_unique=sum(x["actual_train_excluded_unique"] for x in rr),
         novel=sum(x["novel_unique"] for x in rr),novel_of_unique=sum(x["novel_unique"] for x in rr)/unique if unique else None,
         testing_matches=excludes,training_matches=sum(r["training_match"] for r in rr),
         validation_matches=sum(r["validation_match"] for r in rr),
         duplicate_strings=sum(r["duplicate_string"] for r in rr),nonstring_structure_repeats=sum(
           r["eligible"] and not r["unique_rep"] and not r["duplicate_string"] for r in rr),
         eos_errors=sum(x["eos_error"] for x in rr),long_n=n_long,long_closed=close,long_rate=close/n_long if n_long else None,
         mean_eos_len=np.mean(first_lengths).item() if first_lengths else None,
         eos_seen=len(first_lengths),proxy_mae=float(np.mean(errors)) if errors else None,proxy_denominator=len(errors),proxy_hits=n_hit,
         hits_per_request=n_hit/num,hits_per_reasonable=n_hit/eligible if eligible else None,
         **mt["geometry"],gpu_decode_s=g["gpu_decode_s"],cpu_wall_s=c["cpu_wall_s"],match_s=mt["seconds"],
         cpu_service_s=c["cpu_service_s"],**stage_times,train_gpu_s=arm_gpu_s,
         end_to_end_s=t,unique_min=unique*60/t,unique_total_min=unique*60/(t+arm_gpu_s),
         decoder_token_s=sum(a["calculated_row_tokens"] for a in g["blocks"])/g["gpu_decode_s"],
         autoregressive_model_calls=sum(a["physical_steps"] for a in g["blocks"]),
         failure_counts=dict(Counter(r["status"] for r in rr)))
    geom=np.load(p/"structure_distances.npz",allow_pickle=False)
    return rr,vals,geom


def metrics(rows,groups):
    i={g:j for j,g in enumerate(groups)}
    b={k:np.zeros((2,len(groups))) for k in ("reasonable","unique","novel","rate","proxy_mae","hit","long","eos")}
    for r in rows:
        j=i[r["crystal_group"]]
        for k,field in (("reasonable","eligible"),("unique","unique_rep"),("novel","novel_unique"),
                        ("hit","proxy_hit_eligible"),("eos","eos_error")):
            b[k][:,j]+=(int(r[field]),1.)
        b["rate"][:,j]+=(60*int(r["unique_rep"]),r["runtime_s"])
        e=r["condition_proxy_error"]
        if e is not None and r["eligible"]:
            b["proxy_mae"][:,j]+=(e,1)
        if r["long_sequence"]:
            b["long"][:,j]+=(int(not r["eos_error"]),1)
    return b


def geom_draws(d,tag):
    if len(d)<2:
        return np.full(PLAN["bootstrap_draws"],np.nan)
    n=len(d)
    weights=boot(n,tag)
    valid=np.isfinite(d)&~np.eye(n,dtype=bool)
    nd=np.where(valid,d,0.)
    num=((weights@nd)*weights).sum(1)
    den=((EMAIL_REDACTED(float))*weights).sum(1)
    return ratio(num,den)


def val_effect(left,right,phase,view):
    ci=[]
    pref="pretrain" if phase=="B" else "conditional"
    epoch=PLAN["pretrain_epochs"] if phase=="B" else PLAN["finetune_epochs"]
    for arm in (left,right):
        rows=sorted(data(HERE/"runs"/arm/pref/f"validation_{epoch}"/f"{view}_rows.json"),key=lambda r:r["group"])
        ci.append(rows)
    assert [r["group"] for r in ci[0]]==[r["group"] for r in ci[1]]
    weights=boot(len(ci[0]),f"{phase}-{view}")
    effects={}
    for name,nu,de in (("nll","nll","tokens"),("token_accuracy","correct","tokens"),
                       ("edge_exact","complete_edge_correct","complete_edge_n")):
        a,b=(tuple(np.array([r[k] for r in rows],dtype=float) for k in (nu,de)) for rows in ci)
        effects[name]=pair_metric(a,b,weights)
    return effects


def main():
    records={}
    table=[]
    source={}
    groups=sorted({x["crystal_group"] for x in data(D/"evaluation_roster.json")})
    weights=boot(len(groups),"requests")
    for arm in ARMS:
        for mode in ("C0","C2"):
            rr,v,geom=preparation(arm,mode)
            records[f"{arm}_{mode}"]=metrics(rr,groups)
            table.append(v)
            source[f"{arm}_{mode}"]=geom
            print(arm,mode,v["unique"],v["mean_pair_distance"] if "mean_pair_distance" in v else None,flush=True)
    assert len(groups)==32
    from io27 import tab
    union=list(dict.fromkeys(k for r in table for k in r if k!="failure_counts"))
    tab(HERE/"reports/P44_experiment_summary.csv",[dict((k,r.get(k)) for k in union) for r in table])
    effects={}
    for mode in ("C0","C2"):
        for baseline in ("M0","M1"):
            left,right=f"M2_{mode}",f"{baseline}_{mode}"
            result={key:pair_metric(records[left][key],records[right][key],weights) for key in records[left]}
            xa=next(r for r in table if r["arm"]=="M2" and r["decode"]==mode)
            xb=next(r for r in table if r["arm"]==baseline and r["decode"]==mode)
            for name,kind in (("mean_pair_distance","p30"),("angular_distance","angular")):
                a=xa.get(name);b=xb.get(name)
                ha=geom_draws(source[left][kind],left+kind)
                hb=geom_draws(source[right][kind],right+kind)
                result[name]=dict(left=a,right=b,delta=None if a is None or b is None else a-b,
                                   ci=quant(ha-hb),ratio=None if a is None or not b else a/b,ratio_ci=quant(ratio(ha,hb)))
            effects[f"M2-{baseline}:{mode}"]=result
    val={f"M2-{k}":{f"{phase}:{view}":val_effect("M2",k,phase,view) for phase,views in
                    (("B",ARMS),("A",("conditional_mle",))) for view in views} for k in ("M0","M1")}
    trains={a:{part:data(HERE/"runs"/a/part/"training.json") for part in ("pretrain","conditional")} for a in ARMS}
    for phase in ("pretrain","conditional"):
        for k in ("updates","input_tokens","target_tokens","padding_tokens","effective_supervised_tokens"):
            assert len({trains[a][phase][k] for a in ARMS})==1,(phase,k)
    active={a:{phase:sum(trains[a][pt][phase] for pt in ("pretrain","conditional")) for phase in ("step_s","validation_s")}
            for a in ARMS}
    clock_error=max(x["step_s"] for x in active.values())/min(x["step_s"] for x in active.values())-1
    recovery=val["M2-M1"]["B:M2"]["nll"]
    genes={k:effects[f"M2-{k}:C2"] for k in ("M0","M1")}
    good_recovery=recovery["delta"]<=-.02 and recovery["ci"][1]<0
    strict_condition=all(v["A:conditional_mle"]["nll"]["ci"][1]<=PLAN["conditional_nll_noninferiority_nat"] for v in val.values())
    improves_condition=all(v["A:conditional_mle"]["nll"]["ci"][1]<0 for v in val.values())
    checks={}
    for k,r in genes.items():
        checks[k]=dict(unique=r["unique"]["delta"]>0 and r["unique"]["ci"][0]>0,
          throughput=(r["rate"]["relative"] is not None and r["rate"]["relative"]>=PLAN["c2_throughput_min_relative_gain"]
                      and r["rate"]["ci"] is not None and r["rate"]["ci"][0]>0),
          reasonable=r["reasonable"]["ci"][0]>=PLAN["reasonable_noninferiority_pp"]/100,
          geometry=(r["mean_pair_distance"]["ratio"] is not None and r["mean_pair_distance"]["ratio"]>=PLAN["diversity_min_ratio"])
                   if k=="M0" else True,
          novelty=r["novel"]["delta"]>=0,
          proxy_mae=r["proxy_mae"]["delta"] is not None and r["proxy_mae"]["delta"]<=PLAN["max_proxy_mae_increase_ev"])
    go=good_recovery and strict_condition and all(all(x.values()) for x in checks.values())
    caution=good_recovery and improves_condition and all(g["unique"]["delta"]>0 and g["rate"]["delta"]>0 for g in genes.values()) and all(
         all(v for k,v in cx.items() if k not in {"unique","throughput"}) for cx in checks.values())
    judgement="GO" if go else "CONDITIONAL GO" if caution else "STOP"
    dump(D/"analysis.json",dict(kind="one training seed, paired by crystal group",metrics=table,generation_effects=effects,
         validation_effects=val,active_compute=active,relative_clock_gap=clock_error,
         close_clock=clock_error<=PLAN["gpu_compute_match_relative_tolerance"],go_checks=checks,
         recovery_pass=bool(good_recovery),conditional_noninferiority=bool(strict_condition),decision=judgement))
    print("P44 decision",judgement,checks,good_recovery,strict_condition,flush=True)

if __name__=="__main__":
    main()
