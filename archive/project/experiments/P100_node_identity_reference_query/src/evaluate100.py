"""Blind-held-out scoring of native probabilities and locked reference heads."""
import gzip
import io
import math
import socket
import statistics
import time
from collections import defaultdict

from metrics100 import *

TCRIT=4.302652729696142
CONTROLS={"NIAM":"NIAM_Control","RCRQ":"RCRQ_Control","ICRA":"ICRA_Control"}

def bins(a):
    sets=[("overall","ALL",np.ones(len(a["gold"]),bool))]
    for cfg,k,name in (("distance_bins","gap","distance"),("node_bins","n","candidate_count"),
                       ("declaration_bins","declaration","declaration_position")):
        these=CFG[cfg]
        for lo,hi in these:
            label=f"{lo}–{hi}" if (lo,hi)!=(129,415) else ">128"
            sets.append((name,label,(a[k]>=lo)&(a[k]<=hi)))
    sets.extend([("role","U",a["role"]==2),("role","V",a["role"]==3),
                 ("element","same_element_competitors",a["same_element"]),
                 ("element","unique_element",~a["same_element"]),
                 ("repeat","first_reference",~a["repeat"]),
                 ("repeat","repeat_reference",a["repeat"]),
                 ("legal_support","only_endpoints",a["nonendpoint"]==0),
                 ("legal_support","multiple_roles",a["nonendpoint"]>0)])
    return sets


def metrics(output,a,q,seed,arm,variant,readout):
    dims=[(k,name,f) for k,name,f in bins(a) if f.any()]
    for k,name,f in dims:
        m=score(a,q,f)
        if m["n"]<1000:
            m["ece10"]="NOT AVAILABLE (n<1000)"
        output.append(dict(seed=seed,arm=arm,variant=variant,readout=readout,stratum_type=k,stratum=name,**m))

def repeated_pairs(a,q,seed,arm,variant):
    occurrences=defaultdict(list)
    for i,(g,node) in enumerate(zip(a["group_index"],a["gold"],strict=True)):
        occurrences[(int(g),int(node))].append(i)
    pairs=np.asarray([v[:2] for v in occurrences.values() if len(v)>=2])
    assert len(pairs)>0
    first,second=pairs.T
    top=q.argmax(1)
    ok=top==a["gold"]
    return dict(seed=seed,arm=arm,variant=variant,distinct_repeated_nodes=len(pairs),
                first_top1=float(ok[first].mean()),second_top1=float(ok[second].mean()),
                both_correct=float((ok[first]&ok[second]).mean()),
                same_predicted_node=float((top[first]==top[second]).mean()))

def analyze():
    assert socket.gethostname()=="compute-2"
    lock=read(M/"heldout_lock.json")
    assert sha(M/"heldout_lock.json")== (M/"heldout_lock.sha256").read_text().split()[0]
    assert lock["analysis_config_sha"]==sha(M/"analysis_config.json") and not lock["test_used_for_selection"]
    started=time.monotonic()
    output=[]
    effects=[]
    alpha_sens=[]
    complements=[]
    repeat=[]
    alpha_sens+=rows(M/"development_original_alpha.csv")
    for s in SEEDS:
        reference=archive(s,"PRA","test")
        for arm in ARMS:
            a=reference if arm=="PRA" else archive(s,arm,"test")
            aligned(reference,a)
            qv=cond_log(a,"vocab")
            qf=cond_log(a,"fused")
            metrics(output,a,qv,s,arm,"Vocabulary","vocab")
            metrics(output,a,qf,s,arm,"Original","fused")
            if arm in ("PRA","PRA-K2"):
                assert np.array_equal(a["legal"],a["visible"])
                p=p_log(a)
                assert np.allclose(np.exp(native_gate_readout(a,p)),np.exp(qf),atol=2e-6,rtol=3e-5)
                metrics(output,a,p,s,arm,"Original","pointer")
                repeat.append(repeated_pairs(a,p,s,arm,"Original"))
                alpha=lock["models"][f"{s}_{arm}_Original"]["selected_alpha"]
                q=blend(qv,p,alpha)
                metrics(output,a,q,s,arm,"Original","fixed_mix")
                for al in CFG["alpha_grid"]:
                    alpha_sens.append(dict(seed=s,arm=arm,split="test",variant="Original_PRA",alpha=al,selected=al==alpha,
                                           **score(a,blend(qv,p,al))))
                for kind,name,f in bins(a):
                    if not f.any(): continue
                    vv=qv.argmax(1)==a["gold"]
                    pp=p.argmax(1)==a["gold"]
                    complements.append(dict(seed=s,arm=arm,stratum_type=kind,stratum=name,n=int(f.sum()),
                                            pointer_rescue=float((pp[f]&~vv[f]).mean()),vocab_rescue=float((vv[f]&~pp[f]).mean()),
                                            both_wrong=float((~vv[f]&~pp[f]).mean()),oracle_top1=float((vv[f]|pp[f]).mean())))
        for variant in lock["variants"]:
            hist=read(D/f"head_{s}_{variant}.json")
            info=read(D/f"test_{s}_{variant}.json")
            pp=HOME/info["file"]
            assert sha(pp)==info["sha256"] and hist["checkpoint_sha256"]==info["checkpoint_sha256"]
            with np.load(pp,allow_pickle=False) as f:
                q=f["logp"].astype(float)
            assert q.shape==reference["legal"].shape and np.array_equal(np.isfinite(q),reference["legal"])
            repeat.append(repeated_pairs(reference,q,s,"PRA",variant))
            qv=cond_log(reference,"vocab")
            alpha=lock["models"][f"{s}_{variant}"]["selected_alpha"]
            assert hist["selected_alpha"]==alpha
            for readout,value in (("pointer",q),("fused",native_gate_readout(reference,q)),("fixed_mix",blend(qv,q,alpha))):
                metrics(output,reference,value,s,"PRA",variant,readout)
            for r in hist["dev_alpha_sensitivity"]:
                alpha_sens.append(dict(seed=s,arm="PRA",split="dev",variant=variant,selected=r["alpha"]==alpha,**r))
            for al in CFG["alpha_grid"]:
                alpha_sens.append(dict(seed=s,arm="PRA",split="test",variant=variant,alpha=al,selected=al==alpha,
                                       **score(reference,blend(qv,q,al))))
    overall={(r["seed"],r["arm"],r["variant"],r["readout"]):r for r in output if r["stratum"]=="ALL"}
    for seed in SEEDS:
        for variant in lock["variants"]:
            for readout in ("pointer","fused","fixed_mix"):
                ctrl=CONTROLS.get(variant)
                for compare in dict.fromkeys(x for x in ("Original","B0",ctrl,"Vocabulary") if x and x!=variant):
                    if compare=="Vocabulary" and readout=="pointer":
                        continue
                    a=overall[(seed,"PRA",variant,readout)]
                    b=overall[(seed,"PRA",compare,"vocab" if compare=="Vocabulary" else readout)]
                    effects.append(dict(seed=seed,arm="PRA",variant=variant,comparator=compare,readout=readout,
                                        **{m:a[m]-b[m] for m in ("nll","top1","top3","top5","mrr","brier")},n=a["n"]))
        for arm in ("PRA","PRA-K2"):
            for readout in ("fused","fixed_mix","pointer"):
                a=overall[(seed,arm,"Original",readout)]
                b=overall[(seed,arm,"Vocabulary","vocab")]
                effects.append(dict(seed=seed,arm=arm,variant="Original",comparator="Vocabulary",readout=readout,
                                    **{m:a[m]-b[m] for m in ("nll","top1","top3","top5","mrr","brier")},n=a["n"]))
    paired={}
    for r in effects:
        key=tuple(r[k] for k in ("arm","variant","comparator","readout"))
        paired.setdefault(key,[]).append(r)
    summary=[]
    for (arm,variant,compare,readout),rr in paired.items():
        assert [x["seed"] for x in rr]==list(SEEDS)
        for q in ("nll","top1","top3","top5","mrr","brier"):
            dd=[r[q] for r in rr]
            avg=statistics.mean(dd)
            sd=statistics.stdev(dd)
            h=TCRIT*sd/math.sqrt(3)
            summary.append(dict(arm=arm,variant=variant,comparator=compare,readout=readout,metric=q,
                                s9301=dd[0],s9302=dd[1],s9303=dd[2],mean=avg,sd=sd,CI95_lo=avg-h,CI95_hi=avg+h))
    csvout(R/"P100_node_identity_results.csv",[r for r in output if r["readout"]=="pointer"])
    csvout(R/"P100_reference_query_results.csv",[r for r in output if r["stratum_type"] in ("overall","role","legal_support")])
    csvout(R/"P100_distance_stratification.csv",[r for r in output if r["stratum_type"]=="distance"])
    csvout(R/"P100_candidate_count_results.csv",[r for r in output if r["stratum_type"]=="candidate_count"])
    csvout(R/"P100_seed_level_results.csv",summary)
    csvout(R/"P100_alpha_sensitivity.csv",alpha_sens)
    csvout(M/"heldout_complementarity.csv",complements)
    csvout(M/"first_second_reference_consistency.csv",repeat)
    csvout(M/"all_heldout_strata.csv",output)
    csvout(M/"paired_effects.csv",effects)
    judgments={}
    for v in CONTROLS:
        rr=[r for r in effects if (r["variant"],r["readout"])==(v,"pointer") and r["comparator"] in ("B0",CONTROLS[v])]
        if not rr:
            judgments[v]=dict(status="NOT_ADMITTED")
            continue
        strict=all(r["nll"]<0 and r["top1"]>=0 and r["top3"]>=0 and max(r["top1"],r["top3"])>0 for r in rr)
        three=[r for r in rr if r["comparator"]==CONTROLS[v]]
        judgments[v]=dict(status="GO" if strict else "NO_GO",all_negative_nll_vs_control=all(r["nll"]<0 for r in three),
                          all_negative_nll_vs_b0=all(r["nll"]<0 for r in rr if r["comparator"]=="B0"))
    verdict="GO" if any(v["status"]=="GO" for v in judgments.values()) else (
            "CONDITIONAL GO" if any(v.get("all_negative_nll_vs_control") and v.get("all_negative_nll_vs_b0") for v in judgments.values())
            else "STOP")
    dump(M/"heldout_decision.json",dict(verdict=verdict,mechanism_assessment=judgments,
                                      sealed_lock_sha256=sha(M/"heldout_lock.json"),evaluation_wall_s=time.monotonic()-started))
    print(read(M/"heldout_decision.json"),flush=True)


if __name__=="__main__":
    analyze()
