"""P82 paired inference, common-library sets, and balanced condition intervention."""
import argparse
from collections import Counter
from functools import cache
import json
import math
import warnings

import numpy as np
from scipy import stats

from core82 import *
from panels82 import manifest,roster
import match79
from graph65 import graph,equivalent

KEYS=("joint","novel","reasonable","unique","hits")
PROXIES=("ALIGNN","P0")
CONTRASTS=(("A3","A2"),("A3","F1"),("A4","A3"))
MODALL=("F0","F1",*arms())
DRAWS=np.random.default_rng(uid("hierarchical_ci")).integers(0,len(SEEDS),(BOOT,len(SEEDS)))
T95=float(stats.t.ppf(.975,len(SEEDS)-1))
match79.DESIGN=dict(bootstrap_reps=BOOT,bootstrap_seed=BOOT_SEED)


@cache
def scores(phase):
    return read(OUT/phase/"analysis/metrics.json")

@cache
def owners(phase):
    return read(OUT/"manifests"/("test_arms.json" if phase=="test" else "matched_arms.json"))

@cache
def cases(phase):
    return manifest(phase)

@cache
def joined(phase,case):
    q=read(OUT/phase/"analysis"/f"rows_{case}.json")
    assert len(q)==len(roster(phase))
    return q

@cache
def raw(phase,case):
    root=OUT/phase/"generation"/case
    return [r for p in sorted(root.glob("block_*.json")) for r in read(p)["records"]]

def q95(a):
    return [float(v) for v in np.quantile(a,[.025,.975])]

def interval(point,tape):
    return dict(point=float(point),raw95=q95(tape),centered95=q95(tape-tape.mean()+point))

def group_interval(values,tapes=None):
    vals=np.asarray(values,float)
    avg=float(vals.mean())
    sd=float(vals.std(ddof=1))
    assert vals.shape==(3,)
    out=dict(points=vals.tolist(),mean=avg,seed_sd=sd,seed95=[avg-T95*sd/math.sqrt(3),avg+T95*sd/math.sqrt(3)])
    if tapes is not None:
        q=np.asarray(tapes,float).T
        assert q.shape==(BOOT,3)
        centered=q-q.mean(0)+vals
        out["hierarchical95"]=q95(centered[np.arange(BOOT)[:,None],DRAWS].mean(1))
    return out

def keyed(method,seed):
    return f"{method}-{seed}" if method in MODES else method

def phase_comparisons(phase,owner,z):
    result={}
    for left,right in CONTRASTS:
        if any(keyed(m,s) not in owner for m in (left,right) for s in SEEDS):
            continue
        relation=f"{left}-{right}"
        cells={}
        for m in PROXIES:
            for y in KEYS:
                points=[]; pairs=[]; dictionaries=[]
                for seed in SEEDS:
                    a,b=owner[keyed(left,seed)],owner[keyed(right,seed)]
                    u,v=scores(phase)[a]["metrics"][m][y],scores(phase)[b]["metrics"][m][y]
                    p=u-v
                    draws=z[f"{a}/{m}/{y}"]-z[f"{b}/{m}/{y}"]
                    dictionaries.append(dict(seed=seed,a_case=a,b_case=b,left=u,right=v,relative_pct=100*p/abs(v) if v else None,
                                             **interval(p,draws)))
                    points.append(p)
                    pairs.append(draws)
                cells.setdefault(m,{})[y]=dict(seed=dictionaries,**group_interval(points,pairs))
        result[relation]=cells
    return result

def physical_record(phase,logical,case,panel):
    c=cases(phase)[case]
    r=scores(phase)[case]
    a,p0=[r["metrics"][p] for p in PROXIES]
    artifact=read(OUT/phase/"generation"/case/"done.json")
    return dict(panel=panel,arm=logical,case=case,method=logical.split("-")[0],
          nominal_training_n=arm_size(logical) if "-" in logical else 0,
          training_seed=seed_of(logical) if "-" in logical else 0,selected_step=c["step"],temperature=c["temperature"],
          checkpoint_sha256=c["sha256"],n_requests=r["n"],reasonable_pp=a["reasonable"],unique_pp=a["unique"],
          common_novel_pp=a["novel"],ALIGNN_joint_pp=a["joint"],P0_joint_pp=p0["joint"],ALIGNN_hits_all_pp=a["hits"],
          P0_hits_all_pp=p0["hits"],ALIGNN_coverage_pp=a["coverage"],P0_coverage_pp=p0["coverage"],
          ALIGNN_valid_hit_pct=a["valid_hit_pct"],P0_valid_hit_pct=p0["valid_hit_pct"],
          ALIGNN_MAE=a["mae"],P0_MAE=p0["mae"],
          duplicates_pp=r["duplicate_pp"],actual_finetune_match_pp=r["own_train_match"],
          E2_unique=r["graph"]["e2_unique"],geometry_mean=r["graph"]["geometry_mean"],
          training_cuda_s=c["gpu_event_s"],effective_main_tokens=c["tokens"],exposures=c["exposures"],
          gpu_inference_card=artifact["card"],sampling_wall_s=r["decode_s"],
          sampling_cuda_event_s=sum(q["gpu_event_s"] for q in artifact["times"]),
          physical_batch_forwards=sum(q["physical_steps"] for q in artifact["times"]),
          CPU_reconstruct_worker_s=r["cpu_worker_s"],status_counts=json.dumps(r["status_counts"],sort_keys=True))

def bootstrap_context(records):
    return match79.grouped_boot(records,BOOT_SEED)

def evaluate(records,desired):
    q=[dict(r,target=desired) for r in records]
    n=len(q)
    good=[r for r in q if r["reasonable"]]
    w,idx=bootstrap_context(q)
    metrics={}
    tapes={}
    for m in PROXIES:
        p,z=match79.get_tape(q,m,.35,None,"common",w,idx)
        has=[float(r[m]) for r in good if r[m] is not None]
        v=np.asarray(has)
        quant=np.quantile(v,[.1,.5,.9]).tolist() if len(v) else [None]*3
        metrics[m]=dict(**p,coverage_pp=100*len(v)/n,scored_n=len(v),mean=float(v.mean()) if len(v) else None,
                        p10=quant[0],median=quant[1],p90=quant[2],bias=float((v-desired).mean()) if len(v) else None,
                        mae=float(np.abs(v-desired).mean()) if len(v) else None,
                        valid_hit_pct=float(100*np.mean(np.abs(v-desired)<=.35)) if len(v) else None)
        for k in KEYS:
            tapes[m,k]=z[k]
    return metrics,tapes

def lin(x,y):
    vals=[(a,b) for a,b in zip(x,y,strict=True) if b is not None and math.isfinite(b)]
    if len(vals)<2:
        return dict(slope=None,intercept=None,spearman=None,pearson=None,n=len(vals))
    a,b=np.asarray(vals).T
    if np.ptp(a)==0:
        return dict(slope=None,intercept=None,spearman=None,pearson=None,n=len(vals))
    slope,intercept=np.polyfit(a,b,1)
    return dict(slope=float(slope),intercept=float(intercept),n=len(a),
      pearson=float(stats.pearsonr(a,b).statistic) if np.ptp(b)>0 else None,
      spearman=float(stats.spearmanr(a,b).statistic) if np.ptp(b)>0 else None)

def summary_effect(rows,target,rawrows):
    good=[r for r in rows if r["reasonable"]]
    paired=[r for r in good if r["ALIGNN"] is not None and r["Ridge"] is not None]
    comp=[r["formula"] for r in good]
    counts=Counter(comp)
    diversity=-sum((n/len(comp))*math.log(n/len(comp)) for n in counts.values()) if good else None
    aligned=[r["ALIGNN"] for r in paired]
    ridge=[r["Ridge"] for r in paired]
    residual=[a-b for a,b in zip(aligned,ridge,strict=True)]
    q=lambda values:dict(mean=float(np.mean(values)),p10=float(np.quantile(values,.1)),median=float(np.median(values)),
                         p90=float(np.quantile(values,.9))) if values else dict(mean=None,p10=None,median=None,p90=None)
    return dict(total=len(rows),reasonable_n=len(good),ALIGNN_Ridge_paired=len(paired),unique_formula_n=len(counts),
             formula_entropy=diversity,composition_frequency=counts,element_frequency=Counter(e for r in good for e in r["elements"]),
             decoded_node_count=Counter(str(r["n_nodes"]) for r in rawrows),
             structure_natoms=Counter(str(r["natoms"]) for r in good),
             ALIGNN_same_subset=q(aligned),Ridge=q(ridge),residual=q(residual),
             status_counts=Counter(r["status"] for r in rows))

@cache
def graph_id(s):
    return graph(s)

def topology_pairs(lo,hi,raw_lo,raw_hi):
    keys=Counter()
    for a,b,p,q in zip(lo,hi,raw_lo,raw_hi,strict=True):
        if not (a["reasonable"] and b["reasonable"]):
            keys["both_reasonable_failed"]+=1
            continue
        if a["formula"]!=b["formula"] or a["natoms"]!=b["natoms"]:
            keys["composition_or_node_change"]+=1
            continue
        keys["equal_formula_and_nodes"]+=1
        try:
            verdict=equivalent(graph_id(p["slices"]),graph_id(q["slices"])).verdict
        except (ValueError,ArithmeticError,TypeError,IndexError,KeyError) as exc:
            verdict="INDETERMINATE:"+type(exc).__name__
        keys[str(verdict)]+=1
    return keys

def all_targets():
    phases={-1.:"test"}|{v:f"energy{i}" for i,v in enumerate(ANCHORS)}
    ref=roster("test")[:MULTI_N]
    for t,phase in phases.items():
        rr=roster(phase)[:MULTI_N]
        assert [(x["rng"],x["target_system"],x["batch_id"]) for x in rr]==[(x["rng"],x["target_system"],x["batch_id"]) for x in ref]
        assert all(r["condition"]["formation_energy_per_atom"]==t for r in rr)
    result={}
    boot={}
    source_rows=[]
    for case in dict.fromkeys(owners("test").values()):
        response={}
        numerators={}
        values={}
        rgen={}
        for t,phase in phases.items():
            values[t]=joined(phase,case)[:MULTI_N]
            rgen[t]=raw(phase,case)[:MULTI_N]
            assert all(r["target"]==t for r in values[t])
            assert [r["request"] for r in values[t]]==[r["request_id"] for r in rgen[t]]
            assert all(rr["rng_seed"]==q["rng"] and rr["target_system"]==q["target_system"] for rr,q in zip(rgen[t],ref,strict=True))
            for w in rgen[t]:
                assert len(w["token_ids"])==415
        for t,rows in values.items():
            correct,a=evaluate(rows,t)
            shuffled,b=evaluate(values[SWAP[t]],t)
            response[t]=dict(actual=correct,swap=shuffled,composition=summary_effect(rows,t,rgen[t]),input_for_swap=SWAP[t])
            for p in PROXIES:
                z={}
                for y in KEYS:
                    k=p,y
                    dval=correct[p][y]-shuffled[p][y]
                    z[y]=interval(dval,a[k]-b[k])
                    boot[f"{case}/{p}/{t}/{y}/correct"]=a[k]
                    boot[f"{case}/{p}/{t}/{y}/swap"]=b[k]
                response[t].setdefault("swap_diff",{})[p]=z
            for row in rows:
                rgba=row["reasonable"]
                source_rows.append(dict(case=case,target=t,request=row["request"],reasonable=rgba,
                    ALIGNN=row["ALIGNN"],P0=row["P0"],Ridge=row["Ridge"],formula=row["formula"],n_atoms=row["natoms"]))
        models={}
        for p in PROXIES:
            c=[response[t]["actual"][p] for t in TARGETS]
            s=[response[t]["swap"][p] for t in TARGETS]
            jd=float(np.mean([x["joint"] for x in c]))
            js=float(np.mean([x["joint"] for x in s]))
            da=np.mean([boot[f"{case}/{p}/{t}/joint/correct"] for t in TARGETS],axis=0)
            db=np.mean([boot[f"{case}/{p}/{t}/joint/swap"] for t in TARGETS],axis=0)
            models[p]=dict(fit=lin(TARGETS,[x["mean"] for x in c]),
                equal_target_macro_joint=jd,swap_equal_target_macro=js,swap_gain=interval(jd-js,da-db),
                equal_target_macro_cov=float(np.mean([x["coverage_pp"] for x in c])),
                equal_target_macro_mae=float(np.mean([x["mae"] for x in c])) if all(x["mae"] is not None for x in c) else None,
                macro_with_primary500=float(np.mean([scores("test")[case]["metrics"][p]["joint"] if t==-1. else response[t]["actual"][p]["joint"] for t in TARGETS])))
            for suffix,data in (("macro_joint",da),("macro_swap",db),("macro_gain",da-db)):
                boot[f"{case}/{p}/{suffix}"]=data
        for key in ("Ridge","residual","ALIGNN_same_subset"):
            models[key]=dict(fit=lin(TARGETS,[response[t]["composition"][key]["mean"] for t in TARGETS]))
        response_slopes=[models[k]["fit"]["slope"] for k in ("ALIGNN_same_subset","Ridge","residual")]
        if all(x is not None for x in response_slopes):
            a,b,c=response_slopes
            assert abs(a-b-c)<1e-10,case
        topology={f"{t}:{w}":topology_pairs(values[t],values[w],rgen[t],rgen[w]) for t,w in SWAP.items() if t<w}
        result[case]=dict(targets=response,model=models,paired_topology=topology)
        print("CONDITIONS",case,[result[case]["targets"][t]["actual"]["ALIGNN"]["joint"] for t in TARGETS],flush=True)
    save_csv(OUT/"manifests/conditional_distribution_source.csv",source_rows)
    return result,boot

def condition_compare(mech,boot):
    o=owners("test")
    z={}
    for a,b in CONTRASTS:
        q={}
        for p in PROXIES:
            for k,field in (("macro_joint","equal_target_macro_joint"),("macro_gain","swap_gain")):
                pts=[];draws=[]
                for s in SEEDS:
                    l,r=o[keyed(a,s)],o[keyed(b,s)]
                    u,v=(mech[c]["model"][p][field] for c in (l,r))
                    if field=="swap_gain":
                        u,v=u["point"],v["point"]
                    pts.append(u-v)
                    draws.append(boot[f"{l}/{p}/{k}"]-boot[f"{r}/{p}/{k}"])
                q.setdefault(p,{})[k]=group_interval(pts,draws)
            for field,vals in (("slope",lambda c:mech[c]["model"][p]["fit"]["slope"]),
                               ("MAE",lambda c:mech[c]["model"][p]["equal_target_macro_mae"])):
                w=[(vals(o[keyed(a,s)]),vals(o[keyed(b,s)])) for s in SEEDS]
                q.setdefault(p,{})[field]=group_interval([u-v for u,v in w]) if all(u is not None and v is not None for u,v in w) else None
            for t in TARGETS:
                l=[]
                k=[]
                for s in SEEDS:
                    x,y=o[keyed(a,s)],o[keyed(b,s)]
                    u,v=(mech[c]["targets"][t]["actual"][p]["joint"] for c in (x,y))
                    l.append(u-v)
                    k.append(boot[f"{x}/{p}/{t}/joint/correct"]-boot[f"{y}/{p}/{t}/joint/correct"])
                q.setdefault(p,{}).setdefault("target_joint",{})[t]=group_interval(l,k)
        z[f"{a}-{b}"]=q
    return z

def nll_and_tokens():
    req=read(OUT/"manifests/heldout_condition_inputs.json")
    g=np.random.default_rng(NLL_SEED).multinomial(len(req),[1/len(req)]*len(req),size=BOOT)
    result={}
    tapes={}
    for case in dict.fromkeys(owners("test").values()):
        if case=="F1": continue
        src=read(OUT/"diagnostic"/f"{case}.json")
        q=src["rows"]
        assert [r["group"] for r in q]==[r["group"] for r in req]
        nt=np.array([r["n_tokens"] for r in q])
        a,b=(np.array([r[f"nll_{h}_sum"] for r in q]) for h in ("correct","wrong"))
        point=(b-a).sum()/nt.sum()
        tape=(g@(b-a))/(g@nt)
        tapes[case]=tape
        roles={}
        for role in q[0]["roles"]:
            r=[x["roles"][role] for x in q]
            by={k:sum(h[k] for h in r) for k in ("positions","multi","forced","zero_support","actual_target_outside_mask")}
            for label,denom in (("metrics_raw","positions"),("metrics_same_prefix_multichoice_raw","multi"),
                                ("metrics_c2_multichoice","multi"),("metrics_c2_forced","forced")):
                by[label]={m:sum(x[label][m] for x in r)/by[denom] if by[denom] else None for m in r[0][label]}
            roles[role]=by
        result[case]=dict(n=len(q),total_tokens=int(nt.sum()),correct_nll=float(a.sum()/nt.sum()),wrong_nll=float(b.sum()/nt.sum()),
                           nll_diff=interval(point,tape),physical_forwards=src["physical_forwards"],roles=roles)
    return result,tapes

def run():
    summary=[]
    comparisons={}
    for phase in ("test","matched"):
        path=OUT/phase/"analysis/boot_tapes.npz"
        codes={"early_stop":owners(phase)} if phase=="test" else owners(phase)
        with np.load(path,allow_pickle=False) as z:
            for tag,ro in codes.items():
                summary.extend(physical_record(phase,k,v,tag) for k,v in ro.items())
                comparisons[tag]=phase_comparisons(phase,ro,z)
    save_csv(OUT/"reports/P82_experiment_summary.csv",summary)
    dump(OUT/"manifests/primary_and_matched_comparisons.json",comparisons)
    condition,bt=all_targets()
    dump(OUT/"manifests/multitarget_and_condition_swap.json",condition)
    compare=condition_compare(condition,bt)
    dump(OUT/"manifests/condition_group_comparisons.json",compare)
    nll,bn=nll_and_tokens()
    dump(OUT/"manifests/heldout_NLL_and_token_sensitivity.json",nll)
    archive=OUT/"manifests/condition_bootstraps.npz"
    with archive.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,**bt,**{f"nll/{k}":v for k,v in bn.items()})
    archive.with_suffix(".partial").replace(archive)
    print("P82 analysis complete",len(summary),len(condition),len(nll),flush=True)

if __name__=="__main__":
    run()
