"""Report logical arms, independent training seeds, and paired-request uncertainty."""
from pathlib import Path
import csv

import numpy as np
from scipy.stats import t

from run_panel import TOP, TRACK, SEEDS, read, dump, sha
import match79


def table(cols, rows):
    return "\n".join("| " + " | ".join(str(x).replace("|","/") for x in row) + " |" for row in [cols,["---"]*len(cols),*rows])+"\n"


def md(key, text):
    (TOP/"reports"/f"{TRACK}_{key}.md").write_text(text.strip()+"\n")


def fmt(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def percent(x):
    return fmt(100*x if x is not None else None)


def ci(a):
    return "[" + ", ".join(f"{x:+.2f}" for x in a) + "]"


def evidence(phase, seed, scope="selected"):
    run=TOP/"runs"/str(seed)
    conf=read(run/phase/"configs/cases.json")
    options=read(run/"manifests/test_owners.json")[scope]
    if phase=="c0":
        options={a:c for a,c in options.items() if c in conf}
    metrics=read(run/phase/"analysis/metrics.json")
    boot=np.load(run/phase/"analysis/boot_tapes.npz",allow_pickle=False)
    arm={}
    for a,key in options.items():
        q=metrics[key]
        status=q["status_counts"]
        known=q["common_reference_unknown"]
        assert sum(status.values())==q["n"]
        source=conf[key]
        physical=source.get("physical_updates",0)
        graph=q["graph"]
        gen=read(run/phase/"generation"/key/"done.json")
        assert gen["count"]==q["n"] and gen["weight_sha"]==source["sha256"]
        alignn,p0=(q["metrics"][p] for p in ("ALIGNN","P0"))
        cfg=dict(seed=seed,phase=phase,scope=scope,arm=a,case=key,n=q["n"],selected_updates=physical,
               sha=source["sha256"],reasonable=alignn["reasonable"],unique=alignn["unique"],novel=alignn["novel"],
               alignn=alignn["joint"],p0=p0["joint"],alignn_mae=alignn["mae"],p0_mae=p0["mae"],
               alignn_coverage=alignn["coverage"],p0_coverage=p0["coverage"],status_counts=status,unknown_ref=known,
               train_match=q["own_train_match"],duplicate=q["duplicate_pp"],geometry=graph["geometry_mean"],
               e2=graph["e2_unique"],e3=graph["e3_unique"],decode_s=q["decode_s"],recon_worker_s=q["cpu_worker_s"],
               gpu_decode_s=sum(x["gpu_event_s"] for x in gen["times"]),inference_peak_bytes=gen["peak_allocated_bytes"],
               generation_wall_s=gen["wall_s"],token_budget=source["tokens"],auxiliary_budget=source.get("auxiliary_tokens",0),
               cuda_train_update_s=source["gpu_event_s"],validation_nll=source.get("validation",{}).get("nll"))
        for label,audit_key in (("alignn","joint"),("p0","joint"),("novel","novel"),("reasonable","reasonable"),("unique","unique")):
            algo="P0" if label=="p0" else "ALIGNN"
            cfg["boot_"+label]=np.array(boot[f"{key}/{algo}/{audit_key}"])
        arm[a]=cfg
    boot.close()
    return arm


def effect(results, challenger, base, metric="alignn"):
    diffs=np.array([seed[challenger][metric]-seed[base][metric] for seed in results])
    samples=np.stack([seed[challenger]["boot_"+metric]-seed[base]["boot_"+metric] for seed in results])
    draw=samples.mean(0)
    mu=float(diffs.mean())
    centered=draw-draw.mean()+mu
    if len(diffs)>1:
        sd=float(diffs.std(ddof=1))
        margin=float(t.ppf(.975,len(diffs)-1)*sd/np.sqrt(len(diffs)))
        seed_ci=(mu-margin,mu+margin)
    else:
        sd=seed_ci=None
    return dict(delta=mu,per_seed=diffs.tolist(),sd=sd,seed_ci=seed_ci,
            request_raw=np.quantile(draw,[.025,.975]).tolist(),
            request_ci=np.quantile(centered,[.025,.975]).tolist(),
            request_by_seed=[np.quantile(d-d.mean()+p,[.025,.975]).tolist() for d,p in zip(samples,diffs,strict=True)],
            relative_pct=100*mu/np.mean([seed[base][metric] for seed in results]) if np.mean([seed[base][metric] for seed in results]) else None)


def combined_rows(results, names):
    return [(a,*(fmt(s[a]["alignn"]) for s in results), fmt(np.mean([s[a]["alignn"] for s in results]))+" ± "+fmt(np.std([s[a]["alignn"] for s in results],ddof=1)),
             f'{effect(results,a,"MLE")["delta"]:+.2f}') for a in names]


def costs(results, ledger):
    lines=[]
    for bundle in results:
        for a,z in bundle.items():
            if a.startswith("Frozen"):
                continue
            r=TOP/"runs"/str(z["seed"])
            q=read(r/"training"/a/"done.json")
            actual=sum(x["wall_s"] for x in ledger if x["seed"]==z["seed"] and x["action"]=="train" and x["panel_or_arm"]==a)
            lines.append((z["seed"],a,q["parameters"],q["new_parameters"],q["total_updates"],q["warm_steps"],q["totals"]["tokens"],
                          q["totals"]["auxiliary_tokens"],fmt(q["totals"]["gpu_event_s"]),fmt(actual/3600,5),fmt(z["decode_s"]/z["n"]*1000),
                          fmt(q["peak_allocated_bytes"]/2**30),fmt(z["inference_peak_bytes"]/2**30)))
    return table(("Seed","方法","总参数","新增参数","物理更新","预热","主词元","辅助词元含预热","CUDA更新秒","训练持卡 GPU·h",
                  "生成 ms/请求","训练峰 GiB","推理峰 GiB"),lines)


def gpu_receipt(ledger):
    return table(("Seed","阶段","任务","卡","UUID","退出","持卡秒"),
                ((a["seed"],a["action"],a["panel_or_arm"],a["card"],a["uuid"],a["status"],fmt(a["wall_s"],3)) for a in ledger))


def generation(results):
    return table(("Seed","方法","选定物理步","请求","合理%","合理唯一%","库外合理唯一%","ALIGNN联合%","P0联合%",
            "ALIGNN MAE","P0 MAE","ALIGNN覆盖%","P0覆盖%","训练匹配%","重复%","E2","E3","几何距离"),
          ((q["seed"],m,q["selected_updates"],q["n"],*(fmt(q[k],4 if k in ("alignn_mae","p0_mae","geometry") else 2)
           for k in ("reasonable","unique","novel","alignn","p0","alignn_mae","p0_mae","alignn_coverage","p0_coverage",
                     "train_match","duplicate","e2","e3","geometry"))) for s in results for m,q in s.items()))


def prefix_panel(seed, phase, logical):
    run=TOP/"runs"/str(seed)
    owners=read(run/"manifests/test_owners.json")["selected"]
    t=read(run/phase/"analysis"/f"rows_{owners[logical]}.json")[:100]
    assert len(t)==100
    idx=np.array([x["batch"] for x in t])
    _, lookup=np.unique(idx,return_inverse=True)
    weights=np.ones((1,len(set(idx))),dtype=int)
    measures={p:match79.get_tape(t,p,.35,None,"common",weights,lookup,False)[0] for p in ("ALIGNN","P0")}
    return dict(requests=[x["request"] for x in t],measures=measures)


def c0_table(results):
    raw={}
    for panel in results:
        for a,z in panel.items():
            c0=prefix_panel(z["seed"],"c0",a)
            c2=prefix_panel(z["seed"],"test",a)
            assert c0["requests"]==c2["requests"]
            raw.setdefault(z["seed"],{})[a]={"C0":c0,"C2":c2}
    dump(TOP/"manifests/c0_c2_descriptive.json",raw)
    def rows():
        for s,v in raw.items():
            for a,x in v.items():
                key=("C0","C2")
                y=[x[o]["measures"]["ALIGNN"]["joint"] for o in key]
                p=[x[o]["measures"]["P0"]["joint"] for o in key]
                mle=[v["MLE"][o]["measures"]["ALIGNN"]["joint"] for o in key]
                yield (s,a,*map(fmt,(*y,*p,(y[1]-y[0])-(mle[1]-mle[0]))))
    return "# 同一 100 请求的 C0/C2 描述性结果\n\n"+table(
        ("Seed","方法","C0 ALIGNN联合%","C2 ALIGNN联合%","C0 P0联合%","C2 P0联合%","相对 MLE 差上差 pp"),rows())+"""
两个解码子面板独立去重，失败保留在各自 100 分母。差上差没有独立确认性检验。正式统计使用 500 或 300 条 C2。
"""


def comparative(e):
    ret=[]
    for key,q in e.items():
        main=q["alignn"]
        ret.append((key,f'{main["delta"]:+.2f}',fmt(main["relative_pct"]),ci(main["request_ci"]),
             ", ".join(f"{v:+.2f}" for v in main["per_seed"]),ci(main["seed_ci"]) if main["seed_ci"] else "单 Seed",
             f'{q["p0"]["delta"]:+.2f} {ci(q["p0"]["request_ci"])}',f'{q["novel"]["delta"]:+.2f} {ci(q["novel"]["request_ci"])}'))
    return table(("比较","ALIGNN差 pp","相对%","配对请求95%（重中心）","逐Seed差 pp","Seed级95%","P0差 pp/请求95%","库外差 pp/请求95%"),ret)


def p89(results, ledger, used):
    keys=["MLE","K2","AdaMTP","TypeMatchedRandom","FixedCoverage"]
    rivals=("TypeMatchedRandom","K2","MLE","AdaMTP")
    compare={f"FixedCoverage−{q}":{m:effect(results,"FixedCoverage",q,m) for m in ("alignn","p0","novel","reasonable","unique")} for q in rivals}
    main=compare["FixedCoverage−TypeMatchedRandom"]
    app=compare["FixedCoverage−K2"]
    flags=dict(main_at_least_3=main["alignn"]["delta"]>=3.,three_positive=all(x>0 for x in main["alignn"]["per_seed"]),
        seed_ci_support=main["alignn"]["seed_ci"][0]>0,
        p0_guard=main["p0"]["delta"]>=-2 and main["p0"]["request_ci"][1]>=0,
        structure_guard=main["novel"]["request_ci"][0]>=-2,
        K2_guard=app["alignn"]["request_ci"][0]>=-2,
        full_denominator=all(s[k]["n"]==500 for s in results for k in keys))
    b=main["alignn"]
    strong=(flags["main_at_least_3"] and all(x>=0 for x in b["per_seed"]) and main["p0"]["request_ci"][1]>=0
            and main["novel"]["request_ci"][1]>=-2 and app["alignn"]["request_ci"][1]>=-2)
    verdict="GO" if all(flags.values()) else "CONDITIONAL GO" if strong else "STOP"
    decision=dict(decision=verdict,gate=flags,comparisons=compare,GPUh=used)
    dump(TOP/"manifests/final_decision.json",decision)
    sums=table(("方法",*SEEDS[TRACK],"Mean±SD","相对 MLE pp"),combined_rows(results,keys))
    pairs=comparative(compare)
    md("generation_results","# P89 独立开发选步后的正式 C2\n\n"+generation(results)+
        "\n每训练臂 500 请求。ALIGNN/P0 均为形成能代理。MAE 以有代理预测的合理结构为分母，覆盖另列。\n")
    md("training_results","# P89 15 次训练\n\n"+costs(results,ledger)+"\n同批带、同初始化、同优化器。Ada 系列预热 50 更新，按原算法统计。训练卡固定为同型号 H20 的 0、6。各臂的显卡物理编号及共享负载单独记录。\n"+gpu_receipt(ledger))
    equal=[evidence("test",s,"full2000") for s in SEEDS[TRACK]]
    pairs_eq={f"FixedCoverage−{q}":{m:effect(equal,"FixedCoverage",q,m) for m in ("alignn","p0","novel")} for q in rivals}
    md("equal_budget_results","# 全部完成 2,000 个物理更新后的等更新对照\n\n"+
       generation(equal)+"\n"+comparative(pairs_eq)+"\n沿用同一批正式请求，另算转换后的模型身份，主结论仍用开发选步。固定更新窗口保留不同算法真实的主词元、辅助词元与耗时差。\n")
    dump(TOP/"manifests/equal_update_effects.json",pairs_eq)
    role=table(("Seed","方法","主监督吻合","辅助跨度吻合","角色分配","完整边有辅助标签%","辅助 t+2","辅助 t+3"),
        role_table(results))
    md("mechanism_analysis","# 每批角色匹配与可见前缀诊断\n\n"+role+heldout_table(results)+
       "\nC0 和 C2 各自的 100 请求为机制诊断。不同训练目标的验证 NLL 与自由生成结果分开。\n\n"+
       c0_table(results))
    md("final_decision",f"# P89 · {verdict}\n\n"+sums+"\n"+pairs+"\n"+table(("门禁","通过"),flags.items())+
       f"\n实际持卡 {used:.5f} GPU·h。三个训练 Seed 每格 500。区间分别反映已训练权重下的请求噪声和跨训练 Seed 波动。每轮重抽在同一个请求批内配对并重算去重。重中心将抽样统计量的中心移到正式点估计，其原始百分位另存。"+
       "\n\n[等预算](P89_equal_budget_results.md) · [机制](P89_mechanism_analysis.md) · [逐臂数据](P89_experiment_summary.csv)\n")
    return decision


def role_table(results):
    for rs in results:
        home=TOP/"runs"/str(rs["MLE"]["seed"])
        data={}
        for a in ("AdaMTP","TypeMatchedRandom","FixedCoverage"):
            f=home/"training"/a/"updates.jsonl"
            import json
            data[a]=[json.loads(line) for line in f.read_text().splitlines()]
        ref=data["AdaMTP"]
        for a,logs in data.items():
            same=all(z["main_active_tokens"]==r["main_active_tokens"] and z["tape_position"]==r["tape_position"] for r,z in zip(ref,logs,strict=True))
            spans=all(z["span_counts"]==r["span_counts"] for r,z in zip(ref,logs,strict=True))
            matched=all(z["role_counts"]==r["role_counts"] for r,z in zip(ref,logs,strict=True))
            coverage=np.sum([z["edge_event_hist"] or [0,0,0,0] for z in logs[50:]],axis=0)
            counts=np.sum([z["span_counts"] for z in logs[50:]],axis=0)
            assert same and spans and (a!="TypeMatchedRandom" or matched)
            yield rs["MLE"]["seed"],a,same,spans,"Ada 角色计数" if matched else "P88 固定配额",percent(coverage[3]/sum(coverage)),*counts.tolist()


def heldout_table(results):
    data=[]
    for rs in results:
        for a,c in rs.items():
            f=TOP/"runs"/str(c["seed"])/"manifests"/f"heldout_{a}.json"
            if not f.exists():
                continue
            j=read(f)
            q=j["structure_summaries"]
            m=j["mechanism"]
            full_edge=sum(m["edge_event_exact"])/j["event_total"]
            ptr=m["pointer"]
            n=sum(k["n"] for k in ptr)
            off=m["disabled_nll"]
            out=float(sum(k["nll_on_sum"]-k["nll_off_sum"] for k in off)/sum(k["n"] for k in off)) if off else None
            data.append((c["seed"],a,fmt(q["All"]["nll"],4),percent(q["All"]["top1"]),percent(q["ref_gt96"]["top1"]),
                         percent(q["PERIOD"]["top1"]),percent(full_edge),percent(q["U"]["legal_mass"]),j["live_C2"]["dead"],
                         percent(sum(k["top1"] for k in ptr)/n if n else None),
                         percent(sum(k["top3"] for k in ptr)/n if n else None),fmt(out,4)))
    return "\n## 固定留出前缀\n\n"+table(("Seed","方法","NLL","整体Top1%","长引用Top1%","周期Top1%","完整边%", "U合法质量%",
               "实际C2死前缀","裸指针Top1%","裸指针Top3%","模块开启−关闭NLL"),data)+"""
长引用为从预测锚点到真实元素声明位置超过 96。裸指针分布只用于诊断，生成使用完整概率混合。关闭模块是同权重诊断。同一请求不能视作独立训练复验。
"""


def p92(results,ledger,used):
    case=results[0]
    arms=("PRA","HET","FEPT")
    comps={}
    ranking=[]
    for arm in arms:
        if arm not in case:
            continue
        q={m:effect(results,arm,"MLE",m) for m in ("alignn","p0","reasonable","novel","unique")}
        x,y,z,r=(q[m] for m in ("alignn","p0","novel","reasonable"))
        comps[f"{arm}−MLE"]=q
        for compare_to in ("K2","Frozen","FrozenT1.08"):
            comps[f"{arm}−{compare_to}"]={m:effect(results,arm,compare_to,m) for m in q}
        ratio=(case[arm]["decode_s"]/case[arm]["n"])/(case["MLE"]["decode_s"]/case["MLE"]["n"])
        gate=dict(main=x["delta"]>=3., request_positive=x["request_ci"][0]>0,
             multiple_support=all(z["request_ci"][0]>0 for z in (y,z,r)),
             secondary=y["delta"]>=-2 and y["request_ci"][1]>=0,
             novel=z["delta"]>=-2,reasonable=r["delta"]>=-2,
             efficiency_NI=x["request_ci"][0]>=-2, measured_decode_savings_at_least_20=ratio<=.8,
             nonzero_selected=case[arm]["selected_updates"]>0)
        go=gate["nonzero_selected"] and ((gate["main"] and (gate["request_positive"] or gate["multiple_support"])
             and all(gate[k] for k in ("secondary","novel","reasonable"))) or
             (gate["efficiency_NI"] and gate["measured_decode_savings_at_least_20"] and all(gate[k] for k in ("secondary","novel","reasonable"))))
        ranking.append(dict(arm=arm,decision="GO TO REPLICATION" if go else "PILOT STOP",gate=gate,delta=x["delta"],cost_ratio=ratio,
             K2_delta=case[arm]["alignn"]-case["K2"]["alignn"],nll=case[arm]["validation_nll"]))
    ranking.sort(key=lambda d:(d["decision"]=="GO TO REPLICATION",d["delta"]),reverse=True)
    go=[q["arm"] for q in ranking if q["decision"]=="GO TO REPLICATION"][:2]
    verdict="PILOT GO TO REPLICATION" if go else "PILOT STOP"
    decision=dict(decision=verdict,go=go,ranking=ranking,comparisons=comps,GPUh=used)
    dump(TOP/"manifests/final_decision.json",decision)
    r=table(("候选","ALIGNN vs MLE pp","vs K2 pp","生成时间比","选步 NLL","判定","未过项目"),
         ((d["arm"],fmt(d["delta"]),fmt(d["K2_delta"]),fmt(d["cost_ratio"],3),fmt(d["nll"],4),d["decision"],
           ", ".join(k for k,v in d["gate"].items() if not v)) for d in ranking))
    md("candidate_ranking","# P92 候选排序\n\n"+r+"\nPSCT 仅 CPU 预备原型，未产生训练/自由生成数据。\n")
    md("training_results","# P92 两对照与三架构的训练及持卡证据\n\n"+costs(results,ledger)+
       "\nCUDA 更新开销、卡租约、生成计时和显存分别记录。实际部署均预留原始 415 词元上下文。\n\n"+gpu_receipt(ledger))
    gen=generation(results)
    md("generation_results","# P92 独立选步正式 C2\n\n"+gen+"\n"+comparative(comps)+c0_table(results)+heldout_table(results))
    md("final_decision",f"# P92 · {verdict}\n\n"+gen+"\n"+r+
       f"\n实际持卡 {used:.5f} GPU·h。单训练 Seed 9201，正式每臂 300。按 Seed 的独立复验未执行。代理区间不支持 DFT 结论。"+
       "\n\n[实际训练、延迟及显存](P92_training_results.md) · [机制消融](P92_generation_results.md) · [逐臂 CSV](P92_experiment_summary.csv)\n")
    return decision


def main():
    results=[evidence("test",seed) for seed in SEEDS[TRACK]]
    g=TOP.parent/"P89_fixedcoverage_multiseed_validation/logs/shared_gpu_budget.json"
    leases=read(g)
    ledger=[q for q in leases if q["track"]==TRACK]
    assert all(q["status"] is not None for q in ledger)
    used=sum(q["wall_s"] for q in ledger)/3600
    body=(p89 if TRACK=="P89" else p92)(results,ledger,used)
    list_rows=[{k:v if k!="status_counts" else str(v) for k,v in q.items() if not k.startswith("boot_")}
               for s in results for q in s.values()]
    imports=[read(TOP/"manifests/upstream_sha.json")]
    for bundle in imports:
        for fn,h in bundle.items():
            assert sha(Path(fn))==h
    with (TOP/"reports"/f"{TRACK}_experiment_summary.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=tuple(list_rows[0]))
        writer.writeheader()
        writer.writerows(list_rows)
    dump(TOP/"manifests/resource_receipt.json",dict(track=TRACK,gpu_hours=used,ledger=ledger,shared_hard_cap_GPUh=8))
    print(TRACK,body["decision"],used,flush=True)

if __name__ == "__main__":
    main()
