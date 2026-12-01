"""Seed-level and request-group inference on the frozen P87 experiment."""
import csv
from collections import defaultdict
from functools import cache
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student

from common87 import *
from stats79 import statx as match79

CANDIDATES=METHODS[2:]
BASES=("MLE","K2","Frozen","FrozenT1.08")
MODES=("selected","tokens","clock","clock120","full60","full120","amort60","amort120","shared60","shared120")
PROXIES=("ALIGNN","P0")
SET_METRICS=("joint","reasonable","unique","novel","hits")
REPS=LOCK["boot_reps"]

def md(name,text):
    f=ROOT/"reports"/f"P87_{name}.md"
    t=f.with_suffix(".partial")
    t.write_text(text.rstrip()+"\n")
    t.replace(f)

def table(cols,rows):
    return "\n".join("| "+" | ".join(map(str,q))+" |" for q in (cols,["---"]*len(cols),*rows))

def fb(x,d=2,signed=False):
    return f"{x:{'+' if signed else ''}.{d}f}" if x is not None else "—"

def vector(x):
    return " / ".join(fb((v if v is not None else None),2,True) for v in x)

def fmt(a):
    if not a:
        return "—"
    b=a.get("seed95")
    return fb(a["mean"],2,True)+" "+("["+fb(b[0],2,True)+", "+fb(b[1],2,True)+"]" if b else "区间缺失")

def sd_ci(vals):
    arr=np.asarray(vals,dtype=np.float64)
    n=len(arr)
    mu=float(arr.mean()) if n else None
    std=float(arr.std(ddof=1)) if n>1 else None
    if n!=3:
        return dict(n=n,mean=mu,sd=std,seed95=None,p_one_sided=None)
    if std==0:
        return dict(n=n,mean=mu,sd=std,seed95=[mu,mu],p_one_sided=0. if mu>0 else 1. if mu<0 else .5)
    se=std/math.sqrt(n)
    width=float(student.ppf(.975,n-1))*se
    return dict(n=n,mean=mu,sd=std,seed95=[mu-width,mu+width],p_one_sided=float(student.sf(mu/se,n-1)))

def holm(p):
    adj={}
    running=0.
    for i,(m,prob) in enumerate(sorted(p.items(),key=lambda q:(q[1],q[0]))):
        running=max(running,min(1.,prob*(len(p)-i)))
        adj[m]=running
    return adj

def verifiable(phase,seed):
    p=directory(seed)/phase/"analysis/cpu_receipt.json"
    if not p.exists():
        return False
    d=p.parents[1]
    cases=read(d/"configs/cases.json")
    lock=read(d/"configs/execution_lock.json")
    n=len(cases)*lock["requests_per_case"]
    assert sha(d/"configs/cases.json")==lock["cases_sha256"]
    roster=directory(seed)/"manifests"/f"{phase}_requests.json"
    assert sha(roster)==lock["roster_sha256"]
    req=read(roster)
    assert read(d/"reconstruction/formal_receipt.json")["n"]==n
    pred=read(d/"evaluators/receipt_87.json")
    assert pred["count"]==n and pred["weights_sha"]=="8cac6193945de611ad9dbfb71b9ebb28a3bdadfd06b9cc409fb34a9c2801e3a6"
    for case,conf in cases.items():
        g=d/"generation"/case
        assert read(g/"done.json")["count"]==len(req)
        ids=[]
        for f in sorted(g.glob("block_*.json")):
            packet=read(f)
            assert packet["weight_sha"]==conf["sha256"]
            for r in packet["records"]:
                assert r["sample_id"].startswith(f"P87:{seed}:{phase}:{case}:") and r["cohort_seed"]==seed
                ids.append(r["request_id"])
        assert ids==[q["request_id"] for q in req]
    return True

@cache
def assets(seed,phase):
    d=directory(seed)/phase
    if not (d/"analysis/cpu_receipt.json").exists():
        return None
    return read(d/"analysis/metrics.json"),np.load(d/"analysis/boot_tapes.npz",allow_pickle=False),read(d/"configs/cases.json")

@cache
def test_subset(seed,key,n):
    d=directory(seed)/"test/analysis"/f"rows_{key}.json"
    q=read(d)[:n]
    assert len(q)==n and all(all(j<i for j in r["assoc"]) for i,r in enumerate(q))
    rs=read(directory(seed)/"manifests/test_requests.json")[:n]
    assert [r["request_id"] for r in rs]==[r["request"] for r in q]
    boot_seed=seed+870017
    match79.DESIGN=dict(bootstrap_reps=REPS,bootstrap_seed=boot_seed)
    w,i=match79.grouped_boot(q,boot_seed)
    ans={}
    for proxy in PROXIES:
        metric,tapes=match79.get_tape(q,proxy,.35,None,"common",w,i)
        valid=[abs(x[proxy]-x["target"]) for x in q if x["reasonable"] and x[proxy] is not None]
        ans[proxy]=(dict(**metric,coverage=100*len(valid)/len(q),mae=float(np.mean(valid)) if valid else None),tapes)
    return ans

def available(seed,m,mode):
    p=directory(seed)/"manifests"
    if mode=="selected":
        f=p/"test_owners.json"
        key=read(f).get(m) if f.exists() else None
        return ("test",key,False,{}) if key else None
    if mode=="c0":
        f=p/"c0_owners.json"
        key=read(f).get(m) if f.exists() else None
        return ("c0",key,False,{}) if key else None
    if m in ("Frozen","FrozenT1.08"):
        a=available(seed,m,"selected")
        return (*a[:2],True,{}) if a else None
    f=p/"budget_owners.json"
    if not f.exists():
        return None
    budget=read(f).get(mode,{})
    if mode.startswith(("amort","shared")) and m!="AdaMTP":
        return available(seed,m,"full"+mode[-3:] if mode.endswith("120") else "full60")
    q=budget.get(m)
    return (q["phase"],q["key"],q["phase"]=="test",q) if q and "missing" not in q else None

@cache
def point(seed,ref,mode,subset_override=False):
    a=available(seed,ref,mode)
    if not a:
        return None
    phase,key,subset,info=a
    data=assets(seed,phase)
    if data is None:
        return None
    v,k,q=data
    h=v[key]
    sub=subset or subset_override
    n=LOCK["budget_n"] if sub else h["n"]
    result={}
    for proxy in PROXIES:
        if sub:
            xy=test_subset(seed,key,n)[proxy]
            result[proxy]=xy[0],xy[1]
        else:
            result[proxy]=h["metrics"][proxy],{m:k[f"{key}/{proxy}/{m}"] for m in SET_METRICS}
    return dict(phase=phase,key=key,subset=sub,n=n,metrics=h,snapshot=q[key],clock=info,result=result)

def contrast(left,right,proxy,metric):
    a,b=left["result"][proxy],right["result"][proxy]
    assert left["n"]==right["n"]
    d=a[0][metric]-b[0][metric]
    arr=a[1][metric]-b[1][metric]
    center=arr-arr.mean()+d
    return float(d),center

def summarize_paired(mode,m,baseline,proxy,metric,sub=False):
    trials={}
    draws=[]
    effects=[]
    for s in RUNS:
        a,b=point(s,m,mode,sub),point(s,baseline,mode,sub)
        if not a or not b:
            trials[str(s)]=None
            continue
        y,x=contrast(a,b,proxy,metric)
        effects.append(y)
        draws.append(x)
        trials[str(s)]=dict(difference=y,request95=np.quantile(x,[.025,.975]).tolist(),
                            A=a["result"][proxy][0][metric],B=b["result"][proxy][0][metric])
    if not effects:
        return None,None
    sd=sd_ci(effects)
    arr=np.mean(np.stack(draws),axis=0)
    comparator=np.mean([r["B"] for r in trials.values() if r is not None])
    return dict(seeds=trials,seed_differences=[r["difference"] if r else None for r in trials.values()],
                **sd,request95=np.quantile(arr,[.025,.975]).tolist(),direction=[int(np.sign(v)) for v in effects],
                relative_pct=float(100*sd["mean"]/abs(comparator)) if comparator else None),arr

def full_match(m):
    return all((q:=available(s,k,"full120")) and q[3].get("reached",False) for s in RUNS for k in (m,"MLE","K2"))

def analyze():
    comparisons={}
    raw={}
    for mode in MODES:
        comparative=MODES[0]==mode or mode in ("tokens","clock","clock120","full60","full120")
        for m in (*CANDIDATES,"K2"):
            if not comparative and m!="AdaMTP":
                continue
            for b in (("MLE",) if m=="K2" else BASES):
                for proxy in PROXIES:
                    for metric in SET_METRICS:
                        t=f"{mode}/{m}/{b}/{proxy}/{metric}"
                        q,x=summarize_paired(mode,m,b,proxy,metric)
                        if q:
                            comparisons[t]=q
                            raw[t]=x
    values={}
    for m in METHODS[1:]:
        contrast_rows=[]
        tapes=[]
        for seed in RUNS:
            a,b=point(seed,m,"c0"),point(seed,"MLE","c0")
            aa,bb=point(seed,m,"selected",True),point(seed,"MLE","selected",True)
            if any(q is None for q in (a,b,aa,bb)):
                continue
            x,y=contrast(a,b,"ALIGNN","unique")
            xx,yy=contrast(aa,bb,"ALIGNN","unique")
            contrast_rows.append(dict(seed=seed,c0=x,c2=xx,interaction=xx-x))
            tapes.append(yy-y)
        if tapes:
            values[m]=dict(rows=contrast_rows,**sd_ci([z["interaction"] for z in contrast_rows]),
                request95=np.quantile(np.mean(np.stack(tapes),axis=0),[.025,.975]).tolist())
    p=ROOT/"manifests"
    dump(p/"paired_statistics.json",comparisons)
    dump(p/"decoder_interaction.json",values)
    np.savez_compressed(p/"paired_request_bootstrap.npz",**raw)
    return comparisons

def goal(m):
    return LOCK["decision"]["primary_budget"][m]

def get(cr,mode,m,ref="MLE",proxy="ALIGNN",metric="joint"):
    return cr.get(f"{mode}/{m}/{ref}/{proxy}/{metric}")

def adjudicate(cr,finish=False):
    plans={m:get(cr,goal(m),m) for m in CANDIDATES}
    ps={m:(q["p_one_sided"] if q and q["n"]==3 else 1.) for m,q in plans.items()}
    adjust=holm(ps)
    labels={}
    for m,q in plans.items():
        mode=goal(m)
        if not q or q["n"]!=3:
            labels[m]=dict(status="BLOCKED",primary=mode,reason="Missing comparable seed",experiment=q,holm=adjust[m])
            continue
        k2=get(cr,mode,m,"K2")
        guard={k:get(cr,mode,m,metric=k) for k in ("reasonable","novel")}
        p0=get(cr,mode,m,proxy="P0")
        effect=q["mean"]>=3 and min(q["seed_differences"])>0 and q["seed95"][0]>0 and adjust[m]<.05
        competitive=bool(k2 and k2["n"]==3 and k2["mean"]>=0 and k2["seed95"][0]>-2)
        structure=all(v and v["n"]==3 and v["mean"]>=-2 and v["seed95"][0]>=-2 for v in guard.values())
        proxy=bool(p0 and p0["n"]==3 and p0["mean"]>=-2 and p0["seed95"][1]>=0)
        extra=True
        if m=="MTPCurriculumReverse":
            aux=[get(cr,"selected",m,metric=k) for k in ("joint","reasonable","novel")]
            extra=full_match(m) and all(v and v["n"]==3 and v["mean"]>=-2 and v["seed95"][1]>=-2 for v in aux)
        if m=="MegaEMA":
            throughput=[]
            for seed in RUNS:
                a,b=point(seed,m,"selected"),point(seed,"MLE","selected")
                if a and b:
                    v,w=a["metrics"],b["metrics"]
                    throughput.append(v["decode_s"]/w["decode_s"])
            extra=len(throughput)==3 and all(x<=1.5 for x in throughput)
        z=dict(holmed_generation=effect,competitive_K2=competitive,structural_NI=structure,P0_guard=proxy,method_specific=extra)
        base=all(z.values())
        if m=="SATFormer" and finish:
            receipt=ROOT/"manifests/sat_intervention_decision.json"
            fit=receipt.exists() and read(receipt).get("status")=="PASS"
            z["gate_intervention"]=fit
        if all(z.values()):
            status="GO"
        elif base or (q["mean"]>=3 and sum(d>0 for d in q["seed_differences"])>=2) or (q["mean"]>0 and all(d>0 for d in q["seed_differences"])):
            status="CONDITIONAL GO"
        else:
            status="STOP"
        labels[m]=dict(status=status,primary=mode,experiment=q,holm=adjust[m],gates=z,competitive=k2,structure=guard,P0=p0,
                       mechanism_admitted=base,reason="PASS" if status=="GO" else ", ".join(k for k,v in z.items() if not v))
    return labels

@cache
def trace_for(seed,phase,key,n):
    base=directory(seed)/phase/"generation"/key
    result=[r for f in sorted(base.glob("block_*.json")) for r in read(f)["records"]][:n]
    assert len(result)==n
    masked=sum(r.get("masked_steps",0) for r in result)
    changes=sum(r.get("changed_top_choice",0) for r in result)
    return dict(requests=n,masked_steps=masked,blocked_argmax_steps=changes,
                changed_share=changes/masked if masked else None,
                dead_prefixes=sum(r.get("dead_step") is not None for r in result))

def score_rows():
    rows=[]
    accuracy_file=ROOT/"manifests/validation_accuracy.json"
    accuracy=read(accuracy_file) if accuracy_file.exists() else {}
    ledger=read(ROOT/"logs/gpu_budget.json")
    for seed in RUNS:
        for mode in (*MODES,"c0"):
            if mode=="selected" or mode=="c0":
                variants=("Frozen","FrozenT1.08",*METHODS) if mode=="selected" else ("Frozen",*METHODS)
            elif mode.startswith(("amort","shared")):
                variants=METHODS[:3]
            else:
                variants=(*METHODS,"Frozen","FrozenT1.08")
            for method in variants:
                q=point(seed,method,mode)
                if not q:
                    rows.append(dict(seed=seed,mode=mode,method=method,status="BLOCKED",n=None))
                    continue
                x=q["metrics"];a=q["result"]["ALIGNN"][0];b=q["result"]["P0"][0]
                case=x["graph"]
                d=directory(seed)/q["phase"]/"generation"/q["key"]
                g=read(d/"done.json")
                training=directory(seed)/"training"/method/"done.json"
                info=read(training) if training.exists() else {}
                bv=q["snapshot"].get("validation") or {}
                other=accuracy.get(str(seed),{}).get(method,{}) if mode=="selected" else {}
                training_lease=next((r["wall_s"] for r in ledger if r["work"]==["train",str(seed),method] and r["status"]==0),None)
                labels=q["clock"].get("snapshot",q["snapshot"])
                trace=trace_for(seed,q["phase"],q["key"],q["n"])
                how=g["times"][:q["n"]//20]
                decode_seconds=sum(v["held_segment_s"] for v in how)
                warm=50 if method=="AdaMTP" and q["snapshot"]["method"]!="Frozen" else 0
                updates=q["snapshot"]["step"]+warm
                row=dict(seed=seed,mode=mode,method=method,status="EVALUATED",n=q["n"],physical_panel=q["phase"],case=q["key"],
                    snapshot=labels.get("origin","frozen"),step=q["snapshot"]["step"],total_optimizer_updates=updates,update_forward_calls=updates,update_backward_calls=updates,sha=q["snapshot"]["sha256"],
                    reasonable=a["reasonable"],unique=a["unique"],common_novel=a["novel"],alignn_joint=a["joint"],p0_joint=b["joint"],
                    alignn_mae=a.get("mae"),p0_mae=b.get("mae"),alignn_coverage=a.get("coverage"),p0_coverage=b.get("coverage"),
                    e2_unique=case["e2_unique"] if not q["subset"] else None,e3_unique=case["e3_unique"] if not q["subset"] else None,
                    geometry=case["geometry_mean"] if not q["subset"] else None,repeat_pp=a["reasonable"]-a["unique"],
                    own_train_match=x["own_train_match"] if not q["subset"] else None,main_tokens=q["snapshot"]["tokens"],
                    aux_tokens=q["snapshot"].get("auxiliary_tokens",0),exposures=q["snapshot"]["exposures"],
                    update_cuda_s=q["snapshot"]["gpu_event_s"],lease_training_s=training_lease,parameters=info.get("parameters"),
                    added=info.get("new_parameters"),training_peak_gib=info.get("peak_allocated_bytes",0)/2**30 if info else None,
                    decode_case_wall_s=g["wall_s"] if not q["subset"] else None, decode_batch_median_s=float(np.median([v["held_segment_s"] for v in how])),
                    decode_actual_s=decode_seconds, reasonable_unique_per_decode_s=q["n"]*a["unique"]/100/decode_seconds,
                    alignn_joint_per_decode_gpu_hour=3600*q["n"]*a["joint"]/100/decode_seconds, c2_masked_steps=trace["masked_steps"],
                    c2_blocked_argmax=trace["blocked_argmax_steps"],c2_changed_share=trace["changed_share"],dead_prefixes=trace["dead_prefixes"],
                    decoder_KV_bytes=g["times"][0]["kv_bytes"],extra_cache_bytes=g["times"][0]["additional_cache_bytes"],
                    decoder_peak_gib=g["peak_allocated_bytes"]/2**30,cpu_reconstruction_worker_s=x["cpu_worker_s"] if not q["subset"] else None,
                    classification_counts=json.dumps(x["status_counts"],sort_keys=True),validation_nll=bv.get("nll",other.get("nll")),
                    token_accuracy=other.get("accuracy"),full_reached=q["clock"].get("reached"),
                    allocated_calibration_s=q["clock"].get("allocated_calibration_s"),realized_full_s=q["clock"].get("realized_full_s"),
                    budget_gap_s=q["clock"].get("gap_to_target_s"))
                rows.append(row)
    return rows

def write_csv(name,rows):
    f=ROOT/"reports"/f"P87_{name}.csv"
    keys=tuple(dict.fromkeys(k for row in rows for k in row))
    tmp=f.with_suffix(".partial")
    with tmp.open("w") as file:
        writer=csv.DictWriter(file,keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(f)

def performance_table(rows,mode):
    first={}
    for m in ("Frozen","FrozenT1.08",*METHODS):
        group=[r for r in rows if r["mode"]==mode and r["method"]==m and r["status"]=="EVALUATED"]
        value=lambda k:float(np.mean([v[k] for v in group if v.get(k) is not None])) if any(v.get(k) is not None for v in group) else None
        first[m]=[m,len(group),*(fb(value(k),4 if k.endswith("mae") else 2) for k in
            ("reasonable","unique","common_novel","alignn_joint","p0_joint","alignn_mae","p0_mae","alignn_coverage","geometry"))]
    return table(("方法","Seed 数","合理%","合理唯一%","库外合理唯一%","ALIGNN 联合%","P0 联合%","ALIGNN MAE","P0 MAE","ALIGNN覆盖%","几何"),first.values())

def main_report(cr,labels,rows):
    mrows=[]
    for m in ("Frozen","FrozenT1.08",*METHODS):
        values={r["seed"]:r["alignn_joint"] for r in rows if r["mode"]=="selected" and r["method"]==m and r["status"]=="EVALUATED"}
        stat=sd_ci(list(values.values()))
        diff=get(cr,"selected",m)
        mrows.append([m,*(fb(values.get(s)) for s in RUNS),fb(stat["mean"])+"±"+fb(stat["sd"]),fmt(diff)])
    unadjust=[]
    for m,q in labels.items():
        r=q["experiment"]
        unadjust.append([m,q["primary"],vector(r["seed_differences"]) if r else "—",fmt(r),
              fb(r.get("p_one_sided"),5) if r else "—",fb(q["holm"],5),
              fmt(q.get("competitive")),fmt(q.get("structure",{}).get("novel")),fmt(q.get("P0")),q["status"]])
    md("three_seed_results","# 三个独立训练 Seed\n\n"+table(
       ("方法","8701","8702","8703","均值±SD","相对 MLE Seed95，pp"),mrows)+"\n\n"+
        performance_table(rows,"selected")+"\n\n"+table(
        ("方法","预设主预算","三 Seed 差 pp","均值及 Seed95","单侧 p","Holm p","对 K2","库外对 MLE","P0 对 MLE","裁决"),unadjust)
       +"\n\n选步后的正式 C2 各 500 条，失败保留。逆向课程的确认主终点为完整 120 秒子集 100 条。两种形成能评分为代理。请求组区间单列，不是训练 Seed 区间。")
    md("equal_budget_and_cost","# 同监督、训练时钟与完整成本\n\n"+table(
        ("方法","预算","Seed 差 pp","Seed 区间","请求组95%"),
        ([m,b,vector(q["seed_differences"]),fmt(q),str([round(t,2) for t in q["request95"]])]
         for m in (*CANDIDATES,"K2") for b in MODES if (q:=get(cr,b,m))))
        +"\n\n同一个训练 Seed 的预算面板使用统一 100 条正式请求。同一物理状态按 SHA/更新时间复用。完整预算按租约墙钟与 Ada 冷校准收费，回退点和时钟差保留。"
         "历史冷校准是 20,000 条、313 次传统联合前向、完整持卡 "+fb(LOCK["calibration"]["reference_hold_s"],3)+" 秒。"
         "原记录未将 CPU 与 GPU 计算时间分别计时。P87 缓存复用新增 GPU 校准 0 秒，若将原一次准备分摊到三 Seed，按每 Seed "
         +fb(LOCK["calibration"]["reference_hold_s"]/3,3)+" 秒记账。冷预算 60 秒不足完成校准时回到原权重。\n\n"
         +table(("Seed","方法","预算","距预算秒","完整已用秒","近窗命中","选定更新"),
          ([r["seed"],r["method"],r["mode"],fb(r.get("budget_gap_s")),fb(r.get("realized_full_s")),r.get("full_reached"),r["step"]]
           for r in rows if r["status"]=="EVALUATED" and r.get("full_reached") is not None))
        +"\n\n[资源及逐候选原值](P87_experiment_summary.csv) · [校准身份](../manifests/calibration_receipt.json)。")
    ci0=read(ROOT/"manifests/decoder_interaction.json")
    matched=[]
    for seed in RUNS:
        for m in METHODS:
            a,b=point(seed,m,"c0"),point(seed,m,"selected",True)
            if not a or not b:
                continue
            A,B=a["result"]["ALIGNN"][0],b["result"]["ALIGNN"][0]
            t=trace_for(seed,"test",b["key"],b["n"])
            matched.append([seed,m,A["unique"],B["unique"],A["novel"],B["novel"],A["joint"],B["joint"],fb(t["changed_share"],5),t["dead_prefixes"]])
    md("C0_C2_complementarity","# 同请求子集上的解码交互\n\n"+performance_table(rows,"c0")+"\n\n"+table(
        ("Seed","方法","C0 合理唯一%","C2 合理唯一%","C0 库外%","C2 库外%","C0 联合%","C2 联合%","C2 拒原首选比","C2 死前缀"),matched)+"\n\n"+table(
        ("方法","C0 差 pp","同样本 C2 差 pp","差上差及 Seed95","请求组95%"),
        ([m,vector([r["c0"] for r in q["rows"]]),vector([r["c2"] for r in q["rows"]]),fmt(q),str(q["request95"])] for m,q in ci0.items()))
        +"\n\n合理唯一差比较同一 Seed 同样本首 100 条。差上差为相对 MLE 的 C2 减 C0 效应。冻结权重回退独立记账，相关变化不能归因新模块。")

def final_report(cr,labels,rows):
    main_report(cr,labels,rows)
    elig=[m for m,v in labels.items() if v["status"] in ("GO","CONDITIONAL GO")]
    elig.sort(key=lambda m:(labels[m]["status"]!="GO",-labels[m]["experiment"]["mean"]))
    family=lambda m:"MTP" if m in ("AdaMTP","MTPCurriculumReverse") else m
    choices=[]
    for m in elig:
        if len(choices)==2:
            break
        if family(m) not in [family(x) for x in choices]:
            choices.append(m)
    ledger=read(ROOT/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in ledger)
    cost=sum(r["wall_s"] for r in ledger)
    assert 0<cost<=AUTH["max_gpu_seconds"]
    status="GO" if any(v["status"]=="GO" for v in labels.values()) else "CONDITIONAL GO" if elig else "STOP" if any(v["status"]=="STOP" for v in labels.values()) else "BLOCKED"
    notes={
      "AdaMTP":"做相同未来标签数及距离分布的随机匹配/固定覆盖掩码，分离熵选位和额外监督。只有通过后再比较可见 SLICES 结构事件与原预测跨度。",
      "SATFormer":"基于早层 value 门的动态作用。正式训练静态门和 ResFormer 作强对照，匹配新增参数、尺度与训练预算，再证伪前缀的结构角色能否提供额外贡献。",
      "MegaEMA":"分离状态和滤波尺度改动。以相同因果窗、参数和每次请求预算比较固定 EMA、原 EMA 和已完成结构事件重置，并与 Canon 对照。",
      "MTPCurriculumReverse":"用等总辅助监督及相同训练成本对照反向课程、普通 K2 和静态辅助权重。要确认课程顺序贡献之后，才考虑以可观测辅助学习误差调度预测跨度。"}
    md("second_innovation_recommendation","# 论文第二算法方向\n\n"+("最多两个候选方向 "+ "、".join(choices)+"。\n\n" if choices else "当前配置没有足够的独立复验信号。\n\n")+
       "\n".join(f"- **{m} · {labels[m]['status']}**。{notes[m]}" for m in choices)
       +"\n\n沿用成熟机制的迁移结果不能证明针对 SLICES 的新增机制。CONDITIONAL GO 的方案需要先补证，候选的已观察取舍列于主比较、等预算和机制报告。")
    stat=table(("方法","主预算","ALIGNN 相对 MLE 与 Seed95","Holm p","对 K2 及 Seed95","护栏与缺口","裁决"),
       ([m,q["primary"],fmt(q["experiment"]),fb(q["holm"],5),fmt(q.get("competitive")),q["reason"],q["status"]] for m,q in labels.items()))
    ada="AdaMTP"
    sat="SATFormer"
    rev="MTPCurriculumReverse"
    mega="MegaEMA"
    diagnostic=ROOT/"manifests/sat_intervention_decision.json"
    sat_receipt=read(diagnostic) if diagnostic.exists() else {}
    ci0=read(ROOT/"manifests/decoder_interaction.json")
    main_questions=[
        f"**AdaMTP 对 MLE**　{fmt(get(cr,'selected',ada))} pp，三 Seed 差 {vector(labels[ada]['experiment']['seed_differences']) if labels[ada]['experiment'] else '未齐'}。",
        f"**AdaMTP 对 K2**　{fmt(get(cr,'selected',ada,'K2'))} pp。强基线护栏 {labels[ada].get('gates',{}).get('competitive_K2','未齐')}。",
        f"**AdaMTP 的 P0**　选步后相对 MLE {fmt(get(cr,'selected',ada,proxy='P0'))} pp。ALIGNN 和 P0 均是形成能代理。",
        f"**AdaMTP 的完整成本**　冷起点等 120 秒 {fmt(get(cr,'full120',ada))} pp，三 Seed 分摊 {fmt(get(cr,'amort120',ada))} pp，已有缓存 {fmt(get(cr,'shared120',ada))} pp。仅更新时钟 {fmt(get(cr,'clock120',ada))} pp。",
        f"**SATFormer 的独立生成复验**　{fmt(get(cr,'selected',sat))} pp，{labels[sat]['status']}。",
        f"**动态 value 门**　P87 干预状态 {sat_receipt.get('status','未核验')}。历史 P86 的训练后干预单列。",
        f"**MegaEMA**　{fmt(get(cr,'selected',mega))} pp，{labels[mega]['status']}。局部核、附加缓存与预测角色误差另报。",
        f"**逆向课程**　完整 120 秒 {fmt(get(cr,'full120',rev))} pp，等 Token {fmt(get(cr,'tokens',rev))} pp。严格时钟三 Seed 齐备 {full_match(rev)}。",
        "**C0/C2 差上差**　"+"，".join(f"{m} {fmt(ci0.get(m))} pp" for m in CANDIDATES)+"。指标为合理唯一率，C2 与 C0 同请求首 100 条。",
        "**复验后研究方向**　"+("、".join(choices) if choices else "无")+"。仅确认性 GO 可直接进入针对性研发。",
        "**成熟方法的缺口**　按实际候选缺失门、结构差异与完整成本表判断，候选筛选与独立创新分开。",
        "**下一阶段实验**　"+(" ".join(notes[m] for m in choices) if choices else "保留 C2 作为解码基线，等待能与 MLE/K2 独立配对的新增机制假设。"),
    ]
    bounds="\n\n".join(f"{i}. {q}" for i,q in enumerate(main_questions,1))
    summary=f"""# P87 · {status}

三训练 Seed 8701/8702/8703。累计实际 {cost/3600:.5f} GPU·h，硬上限 6 GPU·h。全部正式结论按预先指定的独立选步或完整 120 秒口径。两个形成能评分器均为代理。

{stat}

## 结论边界

- AdaMTP 的 P86 +10 pp 复验见主比较，K2 与 P0 证据和冷、摊销、实付三种成本分开。等更新时钟只比较更新过程。
- SATFormer 稳定收益、同权重关门与匹配均值静态干预分别由实际准入与机制报告提供。旧 P86/ResFormer 只作背景。
- MegaEMA 查看生成、附加缓存与吞吐。逆向课程以完整 120 秒为主，等 Token 和更新时钟辅助解释。若窗口错过，保留实际快照及时间差。
- C0/C2 的共同请求子集报告差上差与配对区间。三 Seed 的区间较宽时保留不确定性。候选的观测缺陷和可证伪后续方案见下。

## 逐项答复

{bounds}

[三 Seed 完整表](P87_three_seed_results.md) · [等预算](P87_equal_budget_and_cost.md) · [机制](P87_mechanism_and_ablation.md) · [C0/C2](P87_C0_C2_complementarity.md) · [论文方向](P87_second_innovation_recommendation.md) · [完整 CSV](P87_experiment_summary.csv)。
"""
    md("final_decision",summary)
    dump(ROOT/"manifests/final_decision.json",dict(status=status,arms=labels,choices=choices,gpu_seconds=cost))
    (ROOT/"README.md").write_text("# P87 · "+status+"\n\n[结论](reports/P87_final_decision.md) · [逐臂指标](reports/P87_experiment_summary.csv) · [冻结协议](reports/P87_protocol.md)。\n")
    print("FINAL",status,choices,cost,flush=True)

def main():
    mode=sys.argv[1]
    if mode=="main":
        phase_receipts={str(s):{p:verifiable(p,s) for p in ("dev","test","budget","c0")} for s in RUNS}
        dump(ROOT/"manifests/verified_panels.json",phase_receipts)
        cr=analyze()
        labels=adjudicate(cr)
        dump(ROOT/"manifests/preliminary_decision.json",labels)
        rows=score_rows()
        main_report(cr,labels,rows)
        print("PRELIM",[(m,q["status"]) for m,q in labels.items()],flush=True)
    elif mode=="final":
        cr=read(ROOT/"manifests/paired_statistics.json")
        labels=adjudicate(cr,finish=True)
        rows=score_rows()
        write_csv("experiment_summary",rows)
        final_report(cr,labels,rows)
    else:
        raise ValueError(mode)

if __name__=="__main__":
    main()
