"""Report frozen 2×2 results and request/seed uncertainty from the shared held-out panels."""
from collections import Counter
import csv
import json
from math import sqrt

import numpy as np
from scipy.stats import t

from prep import ARMS, ROOT, SEEDS, dump, read, sha, verify

LABELS={"MLE":"MLE","K2":"K2","PRA":"PRA-MLE","PRA-K2":"PRA-K2"}
PLUS={
    "主比较 · PRA-K2−K2": (0,-1,0,1),
    "次要 · PRA-K2−PRA-MLE": (0,0,-1,1),
    "次要 · PRA-K2−MLE": (-1,0,0,1),
    "次要 · 交互": (1,-1,-1,1),
    "描述 · PRA-MLE−MLE": (-1,0,1,0),
    "描述 · K2−MLE": (-1,1,0,0),
}
PROXIES=("ALIGNN","P0")
FIELDS={"alignn":("ALIGNN","joint"),"p0":("P0","joint"),"novel":("ALIGNN","novel"),
        "unique":("ALIGNN","unique"),"reasonable":("ALIGNN","reasonable")}
BUDGETS=("updates","tokens","clock")
REF=(ROOT/"manifests/references")


def f(x,d=2):
    return "—" if x is None else f"{x:.{d}f}"


def pm(x,d=2):
    return "—" if x is None else f"{x:+.{d}f}"


def ints(seq):
    return "—" if seq is None else "["+", ".join(pm(q) for q in seq)+"]"


def md(name, value):
    p=ROOT/"reports"/f"P93_{name}.md"
    temp=p.with_suffix(".partial")
    temp.write_text(value.strip()+"\n")
    temp.replace(p)


def table(headers,rows):
    rows=[headers,["---"]*len(headers),*rows]
    return "\n".join("| "+" | ".join(str(a).replace("|","/") for a in r)+" |" for r in rows)+"\n"


def arm_records(run,phase,case):
    q=read(run/phase/"analysis"/f"rows_{case}.json")
    rs=read(run/"manifests"/f"{phase}_requests.json")
    assert [r["request"] for r in q]==[r["request_id"] for r in rs]
    return q


def selected(seed,phase,budget=None):
    run=ROOT/"runs"/str(seed)
    verify(run/"manifests"/f"{phase}_freeze.sha256",run)
    config=read(run/phase/"configs/cases.json")
    owners=(read(run/"manifests/test_owners.json") if phase=="test" else read(run/"manifests/budget_owners.json")["owners"][budget])
    metrics=read(run/phase/"analysis/metrics.json")
    n=500 if phase=="test" else 100
    result={}
    with np.load(run/phase/"analysis/boot_tapes.npz",allow_pickle=False) as boot:
        for a,case in owners.items():
            q=metrics[case]
            cfg=config[case]
            d=read(run/phase/"generation"/case/"done.json")
            assert d["count"]==q["n"]==n and d["weight_sha"]==cfg["sha256"]
            assert sum(q["status_counts"].values())==q["n"]
            v=dict(seed=seed,arm=LABELS[a],case=case,step=cfg["step"],sha256=cfg["sha256"],n=n,
                   **{k:q["metrics"][p][tag] for k,(p,tag) in FIELDS.items()},
                   for_each_proxy=q["metrics"],peak_allocated_bytes=d["peak_allocated_bytes"],peak_reserved_bytes=d["peak_reserved_bytes"],
                   decode_s=q["decode_s"],cpu_worker_s=q["cpu_worker_s"],generation_wall_s=d["wall_s"],
                   device_event_s=sum(x["gpu_event_s"] for x in d["times"]),
                   pointer_cache_bytes=max(x["additional_cache_bytes"] for x in d["times"]),
                   clock_s=cfg.get("complete_training_clock_s",0),main_tokens=cfg["tokens"],
                   aux_tokens=cfg.get("auxiliary_tokens",0),update_cuda_s=cfg["gpu_event_s"],
                   graph=q["graph"],train_match=q["own_train_match"],unknown_reference=q["common_reference_unknown"],
                   duplicates=q["duplicate_pp"],states=q["status_counts"])
            for label,(proxy,key) in FIELDS.items():
                v["boot_"+label]=np.array(boot[f"{case}/{proxy}/{key}"])
            result[a]=v
    return result


def seed_interval(vals):
    z=np.asarray(vals)
    center=float(z.mean())
    if len(z)<2:
        return center,None,None,None
    sd=float(z.std(ddof=1))
    se=sd/sqrt(len(z))
    margin=float(t.ppf(.975,len(z)-1)*se)
    p=2*float(t.sf(abs(center/se),len(z)-1)) if se else (0. if center else 1.)
    return center,sd,[center-margin,center+margin],p


def statistic(bundles,weights,metric):
    required=[a for a,w in zip(ARMS,weights,strict=True) if w]
    if any(any(a not in rows for a in required) for rows in bundles):
        return dict(status="BLOCKED")
    points=np.array([sum(w*rows[a][metric] for a,w in zip(ARMS,weights,strict=True) if w) for rows in bundles])
    samples=np.array([sum(w*rows[a]["boot_"+metric] for a,w in zip(ARMS,weights,strict=True) if w) for rows in bundles])
    pool=samples.mean(axis=0)
    mean,sd,seed_ci,p=seed_interval(points)
    request_ci=np.quantile(pool-pool.mean()+mean,[.025,.975]).tolist()
    base=np.mean([s[required[0]][metric] for s in bundles])
    return dict(status="OK",mean=mean,sd=sd,seeds=points.tolist(),seed_ci=seed_ci,p_seed=p,request_ci=request_ci,
                relative_pct=100*mean/base if sum(w!=0 for w in weights)==2 and base else None,
                request_raw=np.quantile(pool,[.025,.975]).tolist(),
                request_per_seed=[np.quantile(ww-ww.mean()+v,[.025,.975]).tolist() for ww,v in zip(samples,points,strict=True)])


def all_effects(bundles):
    z={k:{m:statistic(bundles,w,m) for m in FIELDS} for k,w in PLUS.items()}
    subs=[k for k in PLUS if k.startswith("次要") and z[k]["alignn"]["status"]=="OK"]
    if len(subs)==3:
        ordered=sorted(subs,key=lambda a:z[a]["alignn"]["p_seed"])
        highest=0.
        for i,k in enumerate(ordered):
            q=z[k]["alignn"]
            highest=max(highest,(len(subs)-i)*q["p_seed"])
            q["holm_p"]=min(1.,highest)
    return z


def effect_table(comparisons):
    lines=[]
    for name,audit in comparisons.items():
        for metric,q in audit.items():
            if q["status"]!="OK":
                lines.append((name,metric,"BLOCKED","—","—","—","—","—","—","—"))
                continue
            lines.append((name,metric,pm(q["mean"]),pm(q["relative_pct"]),", ".join(map(pm,q["seeds"])),f(q["sd"]),ints(q["seed_ci"]),
                          ints(q["request_ci"]),f(q["p_seed"],4),f(q.get("holm_p"),4)))
    return table(("效应","指标","均值 pp","相对%","各 Seed pp","Seed SD pp","Seed 95%","请求95%","Seed p","Holm p"),lines)


def metrics_table(bundle):
    rows=[]
    for v in (r[a] for r in bundle for a in ARMS if a in r):
        a,p=(v["for_each_proxy"][key] for key in PROXIES)
        rows.append((v["seed"],v["arm"],v["step"],v["n"],*(f(v[k]) for k in ("reasonable","unique","novel","alignn","p0")),
                     f(a["mae"],4),f(p["mae"],4),f(a["coverage"]),f(p["coverage"]),f(v["train_match"]),f(v["duplicates"]),
                     v["unknown_reference"],v["graph"]["e2_unique"],v["graph"]["e3_unique"],f(v["graph"]["geometry_mean"],4)))
    return table(("Seed","方法","选步","请求","合理%","合理唯一%","共同库外%","ALIGNN联合%","P0联合%","ALIGNN MAE",
                  "P0 MAE","ALIGNN覆盖%","P0覆盖%","训练匹配%","重复%","参考未决","E2","E3","几何距离"),rows)


def costs(bundle,ledger):
    rows=[]
    for r in bundle:
        for a in ARMS:
            v=r[a]
            seed=v["seed"]
            source=ROOT/"runs"/str(seed)/"training"/a
            run=read(source/"done.json")
            train_sec=sum(q["wall_s"] for q in ledger if (q["seed"],q["action"],q["target"])==(seed,"train",a))
            train=run["totals"]
            timing=read(source/"step_2000.json")
            rows.append((seed,LABELS[a],run["physical_card"],run["parameters"],run["pointer_parameters"],run["head_parameters"],
                         train["tokens"],train["auxiliary_tokens"],f(train["gpu_event_s"]),f(timing["complete_training_clock_s"]),f(train_sec/3600,5),
                         f(v["decode_s"]*1000/v["n"]),f(v["device_event_s"]*1000/v["n"]),f(v["cpu_worker_s"]/v["n"]),
                         f(run["peak_allocated_bytes"]/2**30,3),f(v["peak_allocated_bytes"]/2**30,3),v["pointer_cache_bytes"]))
    titles=("Seed","方法","物理卡","总参数","PRA额外","K2额外","主Token","辅助Token","CUDA更新秒","完整训练秒",
            "训练 GPU·h","生成墙钟 ms/请求","CUDA ms/请求","重构 worker秒/请求","训练峰值GiB","生成峰值GiB","PRA缓存 byte/批")
    return table(titles,rows)



def cost_summary(bundle,ledger):
    train=[]
    for a in ARMS:
        cells=[r[a] for r in bundle]
        done=[read(ROOT/"runs"/str(seed)/"training"/a/"done.json") for seed in SEEDS]
        holds=[x["wall_s"] for x in ledger if x["action"]=="train" and x["target"]==a]
        train.append((LABELS[a],done[0]["parameters"],done[0]["pointer_parameters"]+done[0]["head_parameters"],
                      sum(q["totals"]["tokens"] for q in done),sum(q["totals"]["auxiliary_tokens"] for q in done),
                      f(sum(holds)/3600,5),f(np.mean([x["decode_s"]*1000/x["n"] for x in cells]),3),
                      f(max(z["peak_allocated_bytes"] for z in done)/2**30,3),
                      f(max(z["peak_allocated_bytes"] for z in cells)/2**30,3)))
    return table(("方法","总参数","额外参数","三 Seed 主Token","三 Seed 辅助Token","训练 GPU·h",
                  "生成平均 ms/请求","训练最高GiB","推理最高GiB"),train)


def training_masks(bundle):
    rows=[]
    for seed,r in zip(SEEDS,bundle,strict=True):
        root=ROOT/"runs"/str(seed)
        mf=root/"manifests/training_label_masks.npz"
        assert sha(mf)==read(mf.with_suffix(".json"))["sha256"]
        with np.load(mf,allow_pickle=False) as masks:
            first=masks["t1_length"].sum(1)
            second=masks["t2_length"].sum(1)
        for a in ARMS:
            d=root/"training"/a
            q=read(d/"done.json")
            trace=d/"updates.jsonl"
            assert sha(trace)==q["trace_sha256"]
            events=[json.loads(line) for line in trace.read_text().splitlines()]
            active2=second if a in ("K2","PRA-K2") else np.zeros_like(second)
            assert len(events)==2000
            assert all(e["main_tokens"]==m and e["auxiliary_tokens"]==b and e["tape_index"]==i
                       for i,(e,m,b) in enumerate(zip(events,first,active2,strict=True))),(seed,a)
            rows.append((seed,LABELS[a],r[a]["step"],r[a]["sha256"],f(r[a]["clock_s"]),
                         r[a]["main_tokens"],r[a]["aux_tokens"],"通过", "是" if q["resumed"] else "否"))
    return table(("Seed","方法","开发选步","选择的SHA256","选步完整秒","主Token","辅助Token","2000行移位/Mask","恢复过"),rows)


def receipt(ledger):
    groups=Counter()
    for q in ledger:
        groups[q["action"]]+=q["wall_s"]/3600
    summary=table(("阶段","持卡 GPU·h"),[(a,f(s,5)) for a,s in groups.items()])
    detail=table(("Seed","阶段","方法/面板","GPU","状态码","持卡秒"),[
        (q["seed"],q["action"],q["target"],q["card"],q["status"],f(q["wall_s"],3)) for q in ledger])
    return summary+"\n"+detail



def cpu_receipts():
    rows=[]
    for seed in SEEDS:
        for phase in ("dev","test","budget"):
            r=ROOT/"runs"/str(seed)/phase
            recon=read(r/"reconstruction/formal_receipt.json")
            align=read(r/"evaluators/receipt_93.json")
            stat=read(r/"analysis/cpu_receipt.json")
            q=read(r/"analysis/metrics.json")
            assert recon["n"]==align["count"]==stat["cases"]*stat["n_per_case"]
            rows.append((seed,phase,recon["n"],recon["n_workers"],f(recon["wall_s"]),f(align["wall_s"]),
                         f(stat["statistics_wall_s"]),f(sum(v["cpu_worker_s"] for v in q.values()))))
    return table(("Seed","面板","物理评分请求","重构进程","重构墙钟秒","ALIGNN墙钟秒","匹配/统计墙钟秒",
                  "重构请求 CPU 时间累计秒"),rows)


def means(bundle,k):
    v=[s[k]["alignn"] for s in bundle]
    return (*map(f,v),f(np.mean(v))+" ± "+f(np.std(v,ddof=1)))



def across_seeds(bundle):
    def avg(xs,d=2):
        a=[x for x in xs if x is not None]
        return "—" if not a else f(np.mean(a),d)+" ± "+f(np.std(a,ddof=1) if len(a)>1 else None,d)
    return table(("方法","合理%","合理唯一%","共同库外%","ALIGNN联合%","P0联合%",
                  "ALIGNN MAE","P0 MAE","E2","E3","几何距离"),[
        (LABELS[a],*(avg([r[a][h] for r in bundle]) for h in ("reasonable","unique","novel","alignn","p0")),
         *(avg([r[a]["for_each_proxy"][p]["mae"] for r in bundle],4) for p in PROXIES),
         *(avg([r[a]["graph"][key] for r in bundle],d) for key,d in (("e2_unique",2),("e3_unique",2),("geometry_mean",4))))
        for a in ARMS
    ])


def fallback_note(bundle):
    saved=[f"{v['seed']}/{v['arm']}" for row in bundle for v in row.values() if not v["step"]]
    return ("开发选择落在 Step0，所选结果没有训练收益。涉及 "+", ".join(saved)+"。" if saved
            else "12 个正式快照都选自非零更新，未选择 Step0。")


def budget_table(data):
    blocks=[]
    for k,rs in data.items():
        fit=[]
        for r in rs:
            for a,v in r.items():
                fit.append((v["seed"],LABELS[a],v["n"],v["step"],v["main_tokens"],v["aux_tokens"],f(v["clock_s"],3),f(v["update_cuda_s"],3),
                            f(v["alignn"]),f(v["p0"]),f(v["unique"]),f(v["novel"]),v["sha256"]))
        blocks.append(f"## {k}\n\n"+table(("Seed","方法","请求","更新","主Token","辅助Token","完整秒","CUDA更新秒",
                       "ALIGNN联合%","P0联合%","合理唯一%","共同库外%","权重SHA256"),fit)+"\n"+
                      effect_table(all_effects(rs)))
    return "\n".join(blocks)


def traces():
    lines=[]
    for file in ("engineering_cpu.json","engineering_cuda_0.json","engineering_cuda_6.json"):
        x=read(ROOT/"manifests"/file)
        assert x["status"]=="PASS"
        lines.append((file,x["positions"],x["kv_max_abs"],x["t1_future_perturbation"],x["t2_future_perturbation"],
                      x["C2_masks_identical"],x["native_K2_bitwise_when_PRA_OFF"],x["BF16_backward"],x["gradient_norms"]))
    active=read(ROOT/"manifests/active_pointer_causality_cpu.json")
    assert active["status"]=="PASS"
    return table(("证据","窗口","KV误差","t+1 未来扰动","t+2 未来扰动","C2 掩码组","关闭PRA逐位","BF16","梯度范数"),lines)


def reference():
    files=[(s,a,read(REF/str(s)/f"{a}.json")) for s in SEEDS for a in ARMS]
    all_data={}
    for seed,a,v in files:
        p=REF/str(seed)/f"{a}.npz"
        assert sha(p)==v["file_sha"]
        all_data.setdefault(seed,{})[a]=v
    def points(field, view, a, b):
        vals=[]
        for s in SEEDS:
            r=all_data[s]
            fetch=lambda z: r[z]["distance"][">96"][field] if view=="long" else r[z]["overall"][field]
            vals.append(100*(fetch(a)-fetch(b)))
        m,sd,ci,pv=seed_interval(vals)
        return dict(mean=m,sd=sd,seeds=vals,seed_ci=ci,p_seed=pv)
    summaries={(a+"−"+b):{key:points(field,view,a,b) for key,field,view in (
            ("long","top1","long"),("unaddressable","unaddressable","all"),("legal_mass","legal_mass","all"))}
            for a,b in (("PRA-K2","K2"),("PRA-K2","PRA"),("PRA","MLE"))}
    return files, summaries


def reference_table(items, tag):
    rows=[]
    for seed,a,r in items:
        for name,d in r[tag].items():
            fields=[d.get(k) for k in ("top1","top3","unaddressable","non_index","rejected","legal_mass","legal_probability")]
            ptr=[d.get(k) for k in ("pointer_top1","pointer_top3")]
            rows.append((seed,LABELS[a],name,d["n"],*(f(100*x,3) if x is not None else "—" for x in (*fields,*ptr)),
                         f(d.get("pointer_entropy"),4),f(d.get("pointer_norm"),4),f(d.get("pair_cos"),4)))
    cols=("Seed","方法","桶","端点数","NTP Top1%","NTP Top3%","不可寻址%","非索引%","C2拒首选%",
          "合法质量%","合法真值概率%","裸指针Top1%","裸指针Top3%","熵 nats","真键L2","可见键平均余弦")
    return table(cols,rows)


def per_property_and_geometry(bundle):
    rows=[]
    strata=[]
    composition={}
    paired=[]
    nodebound=((1,4,"≤4"),(5,8,"5–8"),(9,999,"≥9"))
    for seed,r in zip(SEEDS,bundle,strict=True):
        run=ROOT/"runs"/str(seed)
        allrows={a:arm_records(run,"test",r[a]["case"]) for a in ARMS}
        for challenger,base in (("PRA","MLE"),("PRA-K2","K2"),("PRA-K2","PRA")):
            gain=[x for x,y in zip(allrows[challenger],allrows[base],strict=True) if x["reasonable"] and not y["reasonable"]]
            loss=[y for x,y in zip(allrows[challenger],allrows[base],strict=True) if not x["reasonable"] and y["reasonable"]]
            def hits(rows,p):
                return sum(x.get(p) is not None and abs(x[p]-x["target"])<=.35 for x in rows)
            paired.append((seed,LABELS[challenger]+"−"+LABELS[base],len(gain),len(loss),hits(gain,"ALIGNN"),hits(gain,"P0"),
                           hits(loss,"ALIGNN"),hits(loss,"P0")))
        for a,v in r.items():
            items=allrows[a]
            valid=[x for x in items if x["reasonable"]]
            composition[f"{seed}/{LABELS[a]}"]=dict(counts=Counter(x["formula"] for x in valid),
                                               structure_size=Counter(x["natoms"] for x in valid))
            for proxy in PROXIES:
                nums=np.array([x[proxy] for x in valid if x.get(proxy) is not None])
                lo,hi=np.quantile(nums,[.05,.95]) if len(nums) else (None,None)
                k="alignn" if proxy=="ALIGNN" else "p0"
                rows.append((seed,LABELS[a],proxy,len(valid),len(nums),int((nums<(-1-.35)).sum()),int((np.abs(nums+1)<=.35).sum()),
                            int((nums>(-1+.35)).sum()),f(lo,4),f(np.median(nums) if len(nums) else None,4),f(hi,4),
                            f(v[k]*100/v["novel"] if v["novel"] else None)))
                for l,h,key in nodebound:
                    sub=[x for x in valid if l<=x["natoms"]<=h]
                    z=[x[proxy] for x in sub if x.get(proxy) is not None]
                    strata.append((seed,LABELS[a],proxy,key,len(sub),len(z),sum(abs(v+1)<=.35 for v in z),
                                   f(float(np.mean(np.abs(np.asarray(z)+1))) if z else None,4)))
    dump(ROOT/"manifests/formal_composition_counts.json",composition)
    return (table(("Seed","方法","代理","合理","有分值","低于窗","原始命中","高于窗","P05","P50","P95","库外类内命中%"),rows)
            +"\n"+table(("Seed","方法","代理","节点","合理","有分值","原始命中","MAE"),strata)
            +"\n"+table(("Seed","配对","合理新增","合理损失","新增 ALIGNN命中","新增 P0命中",
                         "损失 ALIGNN命中","损失 P0命中"),paired))


def csv_out(bundle):
    rows=[]
    for p in bundle:
        for v in p.values():
            q={k:j for k,j in v.items() if k not in {"graph","states","for_each_proxy"} and not k.startswith("boot_")}
            for k in PROXIES:
                q.update({f"{k}_{h}":i for h,i in v["for_each_proxy"][k].items()})
            q.update({f"struct_{k}":v["graph"][k] for k in ("e2_unique","e3_unique","geometry_mean")})
            q["status_counts"]=json.dumps(v["states"],sort_keys=True)
            rows.append(q)
    with (ROOT/"reports/P93_experiment_summary.csv").open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def decide(e,mechanism):
    main,p0,unique,novel=(e[next(iter(PLUS))][key] for key in ("alignn","p0","unique","novel"))
    reference=mechanism["PRA-K2−K2"]
    gate=dict(main_mean_ge_3=main["mean"]>=3,all_three_positive=all(x>0 for x in main["seeds"]),
              main_seed_ci_positive=main["seed_ci"][0]>0,
              p0_no_clear_reverse=p0["mean"]>=-2 and p0["seed_ci"][1]>=0,
              reasonable_unique_NI=unique["request_ci"][0]>=-2,common_novel_NI=novel["request_ci"][0]>=-2,
              no_clear_long_decline=reference["long"]["seed_ci"][1]>=0,
              no_clear_invalid_increase=reference["unaddressable"]["seed_ci"][0]<=0)
    harm=(not gate["p0_no_clear_reverse"] or unique["request_ci"][1]<-2 or novel["request_ci"][1]<-2
          or not gate["no_clear_long_decline"] or not gate["no_clear_invalid_increase"])
    verdict="GO" if all(gate.values()) else "CONDITIONAL GO" if main["mean"]>0 and not harm else "STOP"
    i=e["次要 · 交互"]["alignn"]
    synergy=all(x>0 for x in i["seeds"]) and i["seed_ci"][0]>0 and i["holm_p"]<.05
    return verdict,gate,synergy


def anchor_text(main,secondary,interaction,ref):
    summary=lambda d:f'{pm(d["mean"])} pp，Seed 95% {ints(d["seed_ci"])}'
    return "\n".join(f"{i}. {s}" for i,s in enumerate([
        "P92 中 26 个原 MLE 不合理请求转为合理，7 个反向。26 个新增中 ALIGNN 命中 9 个，P0 命中 5 个，详细组成和节点数见历史归因。",
        "P92 合理唯一率 90.00%→96.00%。本轮 PRA-MLE−MLE 的独立结果见正式结构指标。",
        "P92 共同库外类条件命中率 64.14%→58.36%，高于属性目标窗的合理样本由 80 增至 105，详见原始漏斗与分位数。历史关联没有识别作用机制。",
        "PRA-K2−PRA-MLE 的 ALIGNN "+summary(secondary["alignn"])+"。固定目标联合产出与条件置换 NLL 是两个不同的读数。",
        "PRA-K2−K2 的 ALIGNN "+summary(main["alignn"])+"。",
        "PRA-K2−PRA-MLE 的 P0 "+summary(secondary["p0"])+"，同一比较的结构分项见因子表。",
        "交互效应 "+summary(interaction)+"，Holm p="+f(interaction.get("holm_p"),4)+"。",
        "PRA-MLE−MLE 的 >96 Top1 "+summary(ref["PRA−MLE"]["long"])+"。",
        "PRA-K2−PRA-MLE 的 >96 Top1 "+summary(ref["PRA-K2−PRA"]["long"])+"。",
        "标准 K2 辅助头只读取因果主干，不直接读取 PRA 的 Pointer Memory。直接读取的算法未验证。",
        "PRA 的合法候选为锚点已可见的元素声明。工程中验证了全序列、增量声明、掩码与缓存一致。",
        "既定 CPU/H20 夹具未来词和标签扰动没有传到较早预测。t+2 无独立 Pointer 读入。",
        "PRA-K2−K2 固定参考前缀的端点合法质量 "+summary(ref["PRA-K2−K2"]["legal_mass"])+"。",
        "PRA-K2−K2 共同库外合理唯一率 "+summary(main["novel"])+"，请求配对 95% "+ints(main["novel"]["request_ci"])+"。",
        "PRA-K2−K2 的 P0 "+summary(main["p0"])+"。两个代理的同向性按表中的各 Seed 和区间判断。",
        "PRA 额外 98,817 参数，K2 辅助块 3,152,384 参数。生成、完整训练时钟、设备时钟与显存见成本表。",
        "PRA-K2−K2 的合理唯一率 "+summary(main["unique"])+"。结构收益与属性联合收益各自判断。",
        "差上差的点估计、三 Seed 区间和同时族校正见第 7 项及因子表。",
        "Structure-Referenced MTP 需要普通组合先过合同，本轮未加入该模块。",
        "第二点的独立收益由四臂竞争和预先冻结的门槛判定。简单组合的成绩不能确立原创贡献。",
    ],1))


def main():
    bundle=[selected(s,"test") for s in SEEDS]
    data={k:[selected(s,"budget",k) for s in SEEDS] for k in BUDGETS}
    for r in data["updates"]:
        assert len(r)==4 and all(q["step"]==2000 for q in r.values())
    for r in data["tokens"]:
        assert len(r)==4 and all(q["main_tokens"]==2_000_000 for q in r.values())
    for seed,r in zip(SEEDS,data["clock"],strict=True):
        for arm,q in r.items():
            receipt_file=ROOT/"runs"/str(seed)/"training"/arm/"full120_clock_receipt.json"
            lock=read(receipt_file)
            assert 118<=lock["last_completed_s"]<=120 and lock["step"]==q["step"]
            assert lock["state_capture_clock_s"]==q["clock_s"] and lock["no_updates_in_final_remainder"]
    ledger=read(ROOT/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in ledger)
    gpu_h=sum(x["wall_s"] for x in ledger)/3600
    assert gpu_h<=6 and {x["card"] for x in ledger}<={0,6}
    e=all_effects(bundle)
    files,mechanism=reference()
    m=next(iter(PLUS))
    i="次要 · 交互"
    second="次要 · PRA-K2−PRA-MLE"
    verdict,gate,synergy=decide(e,mechanism)
    clock_result=all_effects(data["clock"])[m]["alignn"]
    meaning="完整时钟对照 "+(pm(clock_result["mean"])+" pp，Seed 95% "+ints(clock_result["seed_ci"])
                            if clock_result["status"]=="OK" else "BLOCKED，缺少完整的时钟快照")
    dump(ROOT/"manifests/final_decision.json",dict(status=verdict,gates=gate,interaction_primary_confirmed=synergy,effects=e,
              equal_budget={k:all_effects(v) for k,v in data.items()},references=mechanism,gpu_hours=gpu_h))
    md("architecture_and_causality_validation","# PRA 与 K2 的接口和因果验证\n\n"+traces()+
       "\n## 正式快照的 KV 核对\n\n"+table(("Seed","方法","全序列与增量最大差"),[
           (v["seed"],v["arm"],read(ROOT/"runs"/str(v["seed"])/"test/generation"/v["case"]/"done.json")["kv_max_abs"])
           for r in bundle for v in r.values()])+
       "\n标准 K2 保存独立的 t+2 辅助块，使用平坦词表和原始 MASK。PRA 在 t+1 以可见节点分布和原模型分布混合。"
       "候选集合按当前位置输入已消费的节点声明界定，相当于预测目标之前。关闭 PRA 后组合的预测和损失均与标准 K2 逐位一致。\n\n"
       "代码 [组合](../src/combination.py) · [工程测试](../src/contracts.py) · [封存源码](../sources/)。")
    md("training_results","# 12 组训练与计算成本\n\n"+cost_summary(bundle,ledger)+
       "\n共享模式计时反映本轮的同机负荷和持卡配置。\n\n"+costs(bundle,ledger)+"\n"+training_masks(bundle)+"\n"
       "PRA 把 512 维隐状态投影到 96 维。按乘加计作 2 FLOPs，每预测位置的 Query 约 98,304 FLOPs，"
       "每预测位置也执行一次 Key 投影约 98,304 FLOPs，只在节点声明时写入缓存。20 槽稠密点积约 3,840 FLOPs。"
       "门控约 1,024 FLOPs，另有词表归一化和融合。训练的张量化路径每条序列预备 20 个声明槽，实际成本以设备时钟为准。"
       "K2 辅助头在主 C2 生成中不执行。\n\n"
       "总持卡 %.6f GPU·h。开销包含探针、按 Seed 的训练、开发选步和正式及预算生成。GPU·h 不含独立 CPU 后处理。\n\n"%gpu_h+
       receipt(ledger)+"\n## CPU 账本\n\n"+cpu_receipts()+
       "\n重构和 ALIGNN 起跑后主动等待逐批生成文件，按各自完整墙钟记录，两项可以重叠。匹配和统计单列。")
    md("generation_results","# 6000 个新正式 C2 请求\n\n"+metrics_table(bundle)+"\n"+
       table(("方法",*SEEDS,"三 Seed 均值±SD %"),[(LABELS[a],*means(bundle,a)) for a in ARMS])+"\n"
       "\n## 结构与属性跨 Seed 汇总\n\n"+across_seeds(bundle)+"\n"+fallback_note(bundle)+"\n\n"
       "各格 500 请求，失败与匹配未决保留分母。属性 MAE 以合理且有分值的样本为分母，覆盖率单列。"
       "ALIGNN 与 P0 是形成能代理。E2 和 E3 的计数采用冻结后端，几何列为标准化描述符距离。")
    budget_notes=[]
    for k,rows in data.items():
        z=all_effects(rows)[m]["alignn"]
        if z["status"]!="OK":
            budget_notes.append((k,"缺少锁定快照","—","—"))
        else:
            counts=" / ".join(f'{r["K2"]["step"]}→{r["PRA-K2"]["step"]}' for r in rows)
            budget_notes.append((k,pm(z["mean"]),ints(z["seed_ci"]),counts))
    md("equal_budget_results","# 相同步数、主 Token 和完整时钟\n\n"+
       table(("面板","PRA-K2−K2 ALIGNN pp","Seed 95%","逐 Seed 更新数 K2→PRA-K2"),budget_notes)+
       "\n使用与正式选择、训练和开发独立的 100 请求/格。相同主 Token 对照恰好 2,000,000，保留辅助 Token 的额外开销。"
       "完整时钟从持卡起算，包括初始化、原例行写盘及两个训练头。专用快照开销仍纳入实际 GPU·h。"
       "锁未命中的臂留空。辅助面板的样本量与正式面板分开。共享 GPU 及同机文件缓存会影响实际用时。"
       "每个 Seed 的 MLE/K2 先启动，PRA 两臂后启动，启动顺序和潜在热缓存效应在本轮未正交化。"
       "等时长结果是本次实际运行合同下的比较，不用于隔离模型本身的训练加速。\n\n"+budget_table(data))
    mech_table=table(("配对","指标","均值 pp","逐 Seed pp","Seed 95%"),[(k,field,pm(v["mean"]),", ".join(map(pm,v["seeds"])),
                         ints(v["seed_ci"])) for k,d in mechanism.items() for field,v in d.items()])
    pointer_ablation=table(("Seed","方法","原真值概率%","同权重关闭%","可见键逆序%","均门控%","属性交换 ΔNLL","C2拒首选/掩码步"),[
        (s,LABELS[a],*(f(100*v["overall"][k],4) if v["overall"].get(k) is not None else "—"
            for k in ("raw_probability","off_probability","perm_probability","gate")),f(v["condition_swap"]["delta"],5),
         f"{v['c2']['rejected_top1']}/{v['c2']['mask_steps']}") for s,a,v in files])
    md("long_range_reference_analysis","# 留出真前缀上的端点引用\n\n"+mech_table+"\n"+pointer_ablation+
       "\n分桶依据为预测锚点减真值节点声明的输入下标。裸指针只在可见集合内计算。以同权重关闭指针及可见键逆序得到的读数"
       "仅反映这个教师前缀下的直接通道作用。键范数及余弦关联不能识别长程信息丢失。缺失训练变体不由新采样补齐。\n\n"+
       "## 按距离\n\n"+reference_table(files,"distance")+"\n## 按节点数\n\n"+reference_table(files,"node_sizes")+
       "\n## 按声明位置\n\n"+reference_table(files,"declaration_position"))
    md("structure_property_tradeoff","# 结构合理性和属性命中的拆分\n\n"+per_property_and_geometry(bundle)+"\n"
       "库外类命中允许同一去重类内任一成员命中，按冻结顺序确定代表。节点分层原始命中分开统计。新生成只覆盖目标 −1，"
       "不同目标响应仍只有 P82 历史基线。条件交换使用同一真实前缀和晶系的不同输入属性。")
    md("factorial_interaction_analysis","# 2×2 因子效应\n\n"+effect_table(e)+"\n"
       "单位为百分点。三个训练 Seed 是独立单位，使用配对 t(2)。每 Seed 同一批请求上重抽并重算去重，按 Seed 等权。"
       "请求区间报告重中心版本，原始区间和各 Seed 请求区间在 [数字证据](../manifests/final_decision.json)。"
       "PRA-K2−K2 为唯一主要检验。三个注册的次要 ALIGNN 比较使用 Holm。")
    interpretation=("达到继续独立研究的条件" if verdict=="GO" else "证据不足以认定第二创新点" if verdict=="CONDITIONAL GO"
                    else "当前普通组合归档，标准 K2 可继续作为训练对照")
    threshold=e[m]["alignn"]["seed_ci"][1]
    note="主效应的 Seed 区间上界低于预设 +3 pp，结果支持稳定但较小的收益。" if 0<threshold<3 else ""
    recommendation=("普通组合达到独立复验的预设门槛，结构引用辅助头仍须单独验证。" if verdict=="GO"
          else "不建议把普通 PRA-K2 组合作为第二创新点，也不建议以本次结果放行 Structure-Referenced MTP。可把已观察到的结构收益写入消融章节。")
    md("second_innovation_recommendation",f"# 第二创新点建议 · {verdict}\n\n{interpretation}。{note}{meaning}。{recommendation}\n\n"+
       anchor_text(e[m],e[second],e[i]["alignn"],mechanism))
    md("final_decision",f"# P93 · {verdict}\n\n"+table(("方法",*SEEDS,"三 Seed 均值±SD %"),[(LABELS[a],*means(bundle,a)) for a in ARMS])+
       "\n"+effect_table({k:e[k] for k in (m,second,i)})+"\n"+table(("判据","通过"),gate.items())+
       f"\nPRA×K2 的统计协同门禁通过为 {synergy}。{meaning}。总持卡 {gpu_h:.6f} GPU·h。"
       "三 Seed 足以完成规定复验，区间仍可能宽。代理结果不支持 DFT 或材料稳定性结论。"
       f"\n\n[建议与20问](P93_second_innovation_recommendation.md) · [正式数据](P93_experiment_summary.csv)。")
    csv_out(bundle)
    print(verdict,gpu_h,flush=True)


if __name__=="__main__":
    main()
