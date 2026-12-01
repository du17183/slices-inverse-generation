"""Assemble the closed-out checkpoint, selection, and generation decisions."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from io28 import HERE,PLAN,MODES,ARMS,CENTER,HALF,read,rows,csv_out,dump,digest
from cpu_reports28 import table,value,save


def relation(raw,trial,seed):
    def hit(r):
        return r["reasonable"] and r.get("eform_proxy") is not None and abs(r["eform_proxy"]-CENTER)<=HALF
    x={r["candidate_id"]:r for r in raw}
    y={r["candidate_id"]:r for r in trial}
    assert set(x)==set(y) and all(x[k]["rng_seed"]==y[k]["rng_seed"] for k in x)
    w={}
    for measure in ("reasonable","hit"):
        d={}
        for i in sorted(x):
            a,b=x[i],y[i]
            t=int(hit(b))-int(hit(a)) if measure=="hit" else int(b["reasonable"])-int(a["reasonable"])
            d.setdefault(a["phase"],[]).append(t)
        draws=np.random.default_rng(seed)
        ci=np.concatenate([draws.choice(t,size=(10000,len(t)),replace=True) for t in d.values()],axis=1)
        v=[i for z in d.values() for i in z]
        w[measure]=dict(delta_pp=100*float(np.mean(v)),by_sampling_block=[sum(z) for z in d.values()],
                 CI_pp=(100*np.quantile(ci.mean(1),[.025,.975])).tolist())
    return w


def main():
    m=read(HERE/"data/mbr_summary.json")
    chg=read(HERE/"data/chgnet_calibration.json")
    prop=read(HERE/"data/proxy_audit.json")
    ds=read(HERE/"data/prefix_results.json")
    gpu=HERE/"data/fudge_gpu"
    conf=read(HERE/"config/fudge_run.json")
    evidence=read(gpu/"summary.json")
    asses=read(gpu/"evaluation_receipt.json")
    ff=read(gpu/"outcomes.json")
    msum=rows(HERE/"data/mbr_sets.csv")
    assert evidence["request_count"]==asses["n"]==len(ff)==192
    assert len({r["sample_id"] for r in ff})==192
    assert read(HERE/"p27_readout_reaudit/metrics.json")["rows"]==560
    timing=rows(gpu/"timing.csv")
    bins=defaultdict(list)
    for q in timing:
        bins[q["arm"],q["decoder"]].append(q)
    cases=defaultdict(list)
    for r in ff:
        cases[r["model_arm"],r["arm"]].append(r)
    data=[]
    aggregates=[]
    effect={}
    for arm in conf["arms"]:
        for dec in MODES:
            cur=asses["metrics"][f"{arm}:{dec}"]
            costs=bins[arm,dec]
            gen=sum(float(c["cpu_or_gpu_wall_s"]) for c in costs)
            scores_n=sum(int(c["discriminator_scored"]) for c in costs)
            ds_cost=sum(float(c["discriminator_path_seconds"]) for c in costs)
            service=gen+cur["service_seconds"]
            cur_id={k:v for k,v in cur.items() if k not in {"unique_ids","failures","by_sampling_block"}}
            n=cur["n"]
            metrics=dict(**cur_id,hit_rate_all=cur["hits"]/n,hit_rate_reasonable=cur["hits"]/cur["reasonable"] if cur["reasonable"] else None,
                      gen_s=gen,disc_score_n=scores_n,disc_path_s=ds_cost,per_candidate_s=ds_cost/scores_n if scores_n else None,
                      reasonable_unique_per_service_min=60*cur["unique"]/service,seconds_per_unique=service/cur["unique"] if cur["unique"] else None)
            aggregates.append(dict(stage="FUDGE_GPU",arm=arm,decoder=dec,scope="main_target",**metrics))
            data.append([arm,dec,n,cur["parsed"],cur["native_graph"],cur["reconstructed"],cur["reasonable"],cur["unique"],
                         cur["hits"],value(metrics["hit_rate_reasonable"]),value(cur["proxy_mae"]),value(cur["diversity"]),
                         cur["novel_reasonable"],value(gen),value(metrics["reasonable_unique_per_service_min"]),
                         value(metrics["seconds_per_unique"])])
            if arm!="F0":
                effect[arm,dec]=relation(cases["F0",dec],cases[arm,dec],PLAN["seed"])
    effects=[]
    for arm in conf["arms"]:
        if arm=="F0":
            continue
        for dec in MODES:
            for key,x in effect[arm,dec].items():
                effects.append([arm,dec,key,value(x["delta_pp"],2),
                    f"[{x['CI_pp'][0]:+.2f},{x['CI_pp'][1]:+.2f}]","/".join(str(k) for k in x["by_sampling_block"])])
    f4=read(gpu/"F4_subsets.json")
    f4table=[[a["decoder"],a["k"],a["arm"],a["reasonable"],a["unique"],a["hits"],value(a["proxy_mae"]),
              value(a["scorer_cpu_s"])] for a in f4]
    measured=[]
    for arm in conf["arms"]:
        for dec in MODES:
            summ=next(r for r in aggregates if r["arm"]==arm and r["decoder"]==dec)
            qq=bins[arm,dec]
            level=sum(int(c["scored_levels"]) for c in qq)
            measured.append([arm,dec,summ["disc_score_n"],level,value(summ["disc_path_s"]),
                value(1e6*summ["per_candidate_s"],2) if summ["per_candidate_s"] is not None else "未定义",
                value(1000*summ["disc_path_s"]/level,3) if level else "未定义"])
    gate={}
    primary=conf["primary_arm"]
    state=asses["metrics"]
    for dec in MODES:
        a,b=state[f"{primary}:{dec}"],state[f"F0:{dec}"]
        hd=a["hits"]-b["hits"]
        dv=a["diversity"] is not None and b["diversity"] is not None and a["diversity"]>=conf["min_diversity_retention_ratio"]*b["diversity"]
        good=a["reasonable"]-b["reasonable"]>=-conf["allowed_reasonable_loss"]
        ordered=effect[primary,dec]["hit"]["by_sampling_block"]
        dd=next(d for d in MODES if d!=dec)
        other_a,other_b=state[f"{primary}:{dd}"],state[f"F0:{dd}"]
        guide_ok=hd>=conf["minimum_increase_in_independent_hits"] and all(x>0 for x in ordered)
        other_ok=(other_a["hits"]-other_b["hits"]>=-conf["allowed_other_decoder_hit_loss"] and
                  other_a["reasonable"]-other_b["reasonable"]>=-conf["allowed_reasonable_loss"])
        gate[dec]=dict(hits_gain=hd,hits_gain_blocks=ordered,diversity_ok=dv,structure_ok=good,
                       other_ok=other_ok,hit_gate=guide_ok,pass_gate=guide_ok and dv and good and other_ok)
    fudge_decision="CONDITIONAL_GO_TO_INDEPENDENT_SEEDS" if any(d["pass_gate"] for d in gate.values()) else "STOP_BEFORE_THREE_SEEDS"
    result=dict(fudge=fudge_decision,fudge_gates=gate,MBR="STRUCTURE_ONLY_STOP_BEFORE_EXPANSION",
                independent_property_MBR="BLOCKED_SECOND_PROXY",gpu_seconds=evidence["wall_s"],gpu_uuid=evidence["real_uuid"])
    dump(HERE/"data"/"final_decision.json",result)
    save("fudge_guidance_results",f"""
# P28 FUDGE 单卡推理

**{fudge_decision}。** 六臂分别在 C0/C2 固定生成 16 条（两独立配对抽样块，各 8），共 192 条。F0 和在线引导共用 P27 Stage 1 无监督权重，形成能与晶系两个投影均沿用预训练的无条件路径。请求的晶系排程在全部臂一致，原始 P14 条件对照真正读入该排程及目标形成能。因此 F1−F0 可隔离引导，F1−P14 是端到端的两条方法对照。F3 是未经校准的事件 log-odds，主要 alpha 固定 1.0。0.5/2.0 仅敏感性。P0 只在已存三维终点执行冻结代理，未用于 GRU 训练或在线引导，物性不是 DFT 标签。

{table(["臂","解码","总数","解析","原生图","重构","合理","合理唯一","P0命中/全部","P0命中/合理","P0 MAE","元素多样性","新颖合理","推理秒","合理唯一/服务分钟","服务秒/合理唯一"],data)}

代理 MAE 只对合理且具有有限 P0 的终点，命中率全分母保留所有失败。服务时间包括每个请求的 CPU 累计重构秒与生成耗时。新颖参照各模型自己的训练来源并明确范围。

## 相对同权重 F0 的配对效果

{table(["臂减F0","解码","指标","差 pp","95%间隔 pp","两个块净数量"],effects)}

区间为各配对随机块内按请求重抽 10,000 次的探索区间。它只能反映固定同一训练权重。没有用属性交叉校准结果替代模型生成实验。

## 与同预算离线重排序 F4 比较

以下同解码、同候选数 16。F4 在 F0 的已生成池用 D2 对已完成序列的 90% 前缀定序，不使用 P0 终点信息。F0 和 F1 取原顺序前 k 作为输出，与 F4 的 Top k 同样数量。未见 EOS 的记录保留且排末。F4 不增加候选，也不重新生成。

{table(["解码","k","臂","合理","合理唯一","P0命中","P0 MAE","F4打分CPU秒"],f4table)}

## 计算账

{table(["臂","解码","候选token打分数","有打分的AR级","判别器路径秒","每候选µs","每有效AR级ms"],measured)}

compute-1 物理 GPU 的 UUID 为 {evidence['real_uuid']}。测得推理阶段 {evidence['wall_s']:.3f} 秒（{evidence['wall_s']/3600:.6f} GPU·h），含逐臂读取及保存，CPU 上的重构另为 {asses['cpu_wall_s']:.3f} 秒。GPU 资源退出已核查，无生成模型权重更新。

[全请求](../data/fudge_gpu/raw_samples.json) · [结构端点](../data/fudge_gpu/outcomes.json) · [算子耗时](../data/fudge_gpu/timing.csv) · [F4 记录](../data/fudge_gpu/F4_subsets.json) · [退出](../logs/fudge_gpu_end.txt)
""")
    comparison=[]
    for d in MODES:
        t=state[f"{primary}:{d}"]
        b=state[f"F0:{d}"]
        r=state[f"P14_conditional:{d}"]
        comparison.append([d,f"{b['unique']}/{b['n']}",f"{t['unique']}/{t['n']}",f"{r['unique']}/{r['n']}",
                           b["hits"],t["hits"],r["hits"],t["hits"]-b["hits"]])
    save("C0_C2_comparison",f"""
# P28 C0 和 C2

{table(["解码","F0 合理唯一","F1 α1 合理唯一","P14 直接条件合理唯一","F0 P0命中","F1 P0命中","P14 P0命中","F1−F0"],comparison)}

FUDGE 两解码共享同原生 P16 代码和首 EOS 规则。结构约束适用范围基于模式，采用每模式配对的 F1−F0 确认是否有额外增益。从 F1+C2 与 F0+C0 的总差无法分离引导和解码。另两条历史核对分别是 P27 的 C0 修复及 MBR 的 P14 单 checkpoint 两个固定候选池。三个 cohort 不做跨队列汇总。

[P27 首 EOS 修复](P28_P27_C0_readout_reaudit.md) · [FUDGE 全部结果](P28_fudge_guidance_results.md) · [MBR 独立候选池](P28_candidate_pool_audit.md)
""")
    save("algorithm_comparison",f"""
# P28 经核实的算法边界

| 路线 | 使用的证据 | 增量和成本 | 当前科研位置 |
| --- | --- | --- | --- |
| FUDGE | D2 预测真实训练快照前缀，P0 独立于 D2 的冻结代理评价生成结构。对应 α1 两个配对抽样块。 | 改变逐 token 概率；每活跃前缀可批量打分 183 候选。需要真实端点优于同权重 F0、支付判别器成本，并与 F4 与原条件 P14 对照。 | {fudge_decision}。前缀预测通过、生成另判。FUDGE 为已有方法，领域适配需要独立算法增量才可单列论文创新。 |
| 结构 DMBR/KMBR | 每模式同一个历史 K=64 候选池。概率与结构距离兼顾。 | 选择耗时毫秒级，原采样和重构费用依然存在。只改变给用户的子集，结构距离可能与目标同源。 | 固定池探索。原 DMBR 与 KMBR 均已发表，材料距离适配没有稳定超越强对照的证据。 |
| 属性/不确定性 MBR | P0 可用于内部排序，CHGNet 的目标附近校准不过关。 | 必须保留独立评价器的误差、预算和选择相关性。 | BLOCKED。P28 未用 P0 同时奖励并将它当作唯一确证。 |

两路线在不同的生成数据与步骤完成，各自具备可独立回溯的控制。当前不启动组合实验及未经验证的三 seed。计算机论文可写首 EOS 的采样—评估合同、约束解码结构产出和前缀判别引导失效边界。P28 本身没有认证两项独立原创机制。

[算法源 FUDGE](P28_fudge_source_audit.md) · [算法源 MBR](P28_mbr_source_audit.md) · [研究裁决](P28_decision.md)
""")
    f0c2=state["F0:C2"]
    prc2=state[f"{primary}:C2"]
    p14c2=state["P14_conditional:C2"]
    cmpk=[x for x in f4 if x["decoder"]=="C2" and x["k"]==10 and x["arm"] in {"F4",primary}]
    out=f"""
# P28 最终裁决

**FUDGE {fudge_decision}。结构 DMBR/KMBR 不扩大，属性驱动 MBR BLOCKED。**

1. P27 C0 有首 EOS 读出错误。逐一对账 560 条，在原 token 上纠正读出。T1 的 C0 合理唯一由 0/56 更正为 14/56，T0equal 由 0/56 更正为 23/56。
2. P27 的固定监督量结论更新。主目标同预算 T1 C0 8/28，对 T0 0/28。等算力 T0equal 11/28，C2 端点原样通过核对。P27 仍不放行。
3. 冻结 P0 在 46 个目标窗组 MAE {prop['summary']['P0']['true_near']['mae']:.4f}，可以做有限的代理评价。CHGNet 同窗 MAE {chg['metrics']['true_near']['mae']:.4f}，未过独立第二代理门，属性 MBR 保留 BLOCKED。
4. FUDGE α1 的 C2 为 {prc2['hits']}/{prc2['n']} 个 P0 命中。完全相同权重 F0 为 {f0c2['hits']}/{f0c2['n']}，P14 直接条件为 {p14c2['hits']}/{p14c2['n']}。两个解码下的实际效应及方向见下表。
5. 同预算重排序 F4 与在线 F1 的 C2 Top 10 为 {'；'.join(f"{x['arm']} 命中 {x['hits']}/10、合理 {x['reasonable']}/10" for x in cmpk)}。只可在该固定池上比较。无证据支持宣称跨 seed 或真实属性优越。
6. 结构 DMBR 的 Top 10 平均结构距离在两池超过几何 Best-of-64，低于 LM 概率排序。优势也未体现为新增唯一或新颖组。
7. k-medoids 在部分设置下有更好的结构/代理取舍，属于同一固定候选池的探索。由于缺通过门的独立属性评价，质量和多样性的共同改善仍不可认证。
8. FUDGE 单卡推理 {evidence['wall_s']:.2f} 秒（{evidence['wall_s']/3600:.5f} GPU·h），判别器增加逐步计算。结构 MBR 各次选择约毫秒级，依赖之前的生成与重构支出，两条路线不能按纯选择时长对比。
9. {'FUDGE 达先导端点门，可单独验证三个独立种子。' if any(d['pass_gate'] for d in gate.values()) else '两条路线当前均不进入三 seed。D2 离线判别有信号，FUDGE 生成未同时满足预设端点增益和结构守卫。'}
10. 当前没有两项同时具备独立原创性与稳定生成收益。若用于论文，首 EOS 合同与公平评价是工程贡献，D2/FUDGE 和结构 MBR 是有独立失败条件的算法对照。

{table(["F1 α1 对同权重 F0","命中净增","两个块","结构守卫","多样性","另一解码器护栏","放行"],[[d,g['hits_gain'],'/'.join(str(x) for x in g['hits_gain_blocks']),g['structure_ok'],g['diversity_ok'],g['other_ok'],g['pass_gate']] for d,g in gate.items()])}

[全源文件和逐样本证据](../README.md) · [机器裁决](../data/final_decision.json)
"""
    save("decision",out)
    for r in msum:
        aggregates.append(dict(stage="MBR",arm=r["method"],decoder=r["decoder"],scope=f"K={r['K_pool']};k={r['k']}",
                         n=r["n_selected"],unique=r["group_unique"],reasonable=r["reasonable"],
                         hits=r["P0_hits"],proxy_mae=r["P0_mae"],diversity=r["mean_pair_distance"],cost_cpu_s=r["wall_s"]))
    for r in read(HERE/"p27_readout_reaudit/metrics.json")["group_metrics"]:
        z=r["after"]
        aggregates.append(dict(stage="P27_reaudit",arm=r["arm"],decoder=r["decoder"],scope=r["scope"],
             **{k:v for k,v in z.items() if k not in {"unique_ids","failures"}}))
    for arm,rr in prop["summary"].items():
        for s in ("all","true_near"):
            r=rr[s]
            aggregates.append(dict(stage="proxy_validation",arm=arm,decoder="",scope=s,n=r["n"],proxy_mae=r["mae"],
                         rmse=r["rmse"],spearman=r["spearman"],R2=r["r2"],coverage_80=r["coverage_80"]))
    for arm,rr in ds["models"].items():
        for scope,r in rr["summary"].items():
            aggregates.append(dict(stage="prefix_validation",arm=arm,decoder="",scope=scope,n=r["n"],proxy_mae=r["mae"],
                         brier=r["brier"],nll=r["nll"],coverage_80=r["coverage_80"]))
    csv_out(HERE/"reports/P28_experiment_summary.csv",aggregates)
    print(result)


if __name__=="__main__":
    main()
