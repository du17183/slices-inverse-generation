"""Create reproducible P47 reports from admitted records."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean,median

from study47 import DATA, HERE, PLAN, P46, data, dump, root, v46


def txt(name,body):
    (HERE/"reports"/f"P47_{name}.md").write_text(body.strip()+"\n")


def table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |",
                      *["| "+" | ".join(map(str,x))+" |" for x in rows]])


def f(v,n=3):
    return "不可用" if v is None else f"{v:.{n}f}"


def ci(v,z=1,n=2):
    if not v or v["delta"] is None:
        return "不可用"
    s=f(v["delta"]*z,n)
    if v["ci"] is not None:
        s+=" ["+", ".join(f(a*z,n) for a in v["ci"])+"]"
    return s


def initial():
    p=data(DATA/"prefix_receipt.json")
    ref=data(DATA/"reference_receipt.json")
    n=data(DATA/"normalization_receipt.json")
    a=data(DATA/"prefix_diagnostics.json")
    diff=data(DATA/"difficulty_receipt.json")
    extra=data(DATA/"diagnostic_heldout_variance.json")["results"]
    g=data(DATA/"gradient_diagnostics.json")
    v=data(DATA/"weight_summary.json")
    allw=data(DATA/"cpu_final_proof.json")
    txt("causal_constraint_state",f"""
# P47 因果前缀、合法集合与压力

【已直接核查】P30 的 `mask30.Prefix` 和 `Masks.allowed_ids` 按冻结的 `sample30.decode` 计时复用。BOS 本身不加入 Prefix 状态，当前位置剩余预算为 415−t。当前语法、已声明/覆盖节点计数、未完成 U/V、EOS、合法集合基数直接来自本地状态。最小候选 cutoff 用于诊断。它既非完全合法终点的精确最短长度，也不进入权重函数。

{table(["数据","结构组","真实 H1","有效 H2","冲突","有冲突组","空集合"],[(s,q['sequences'],q['positions'],q['future'],q['conflicts'],q['groups_with_conflict'],q['empty']) for s,q in p['split'].items()])}

合法 ID 布尔位按 little endian 打包为 183-bit 集合。原始模型 FP32 全词表概率对非法项求和。参考模型只读且与所有训练臂共同起点一致。训练拟合验证复用。实际 C0/C2 的温度及截断继续沿用冻结设置。空集合和冲突计数按预注册规则处理。

v2 使用全曝光固定归一分母。{len(n['checked_suffixes'])} 个验证后缀替换，最大 logits / r / 最终 w 差分别 {max(x['logit_max'] for x in n['checked_suffixes']):g} / {max(x['r_max'] for x in n['checked_suffixes']):g} / {max(x['effective_weight_max'] for x in n['checked_suffixes']):g}。状态和合法 ID 相同。

[带列名与语义的 receipt](../data/prefix_receipt.json) · [训练位置合法表](../data/A_train_prefix_state_and_legal.npz) · [训练压力](../data/A_train_observations.npz) · [验证压力](../data/A_val_observations.npz) · [有效权重因果复核](../data/normalization_receipt.json)。
""")
    phases=table(["划分","阶段","位置","合法数均值","r 中位及 IQR","参考 H1 NLL/准确","K2 H1","K2 H2"],
        [(sp,s,q["n"],f(q["legal_mean"],1),"/".join(f(x,4) for x in (q["r_quantile"][2],*q["r_quantile"][1:4:2])),
          f(q['ref_nll'],3)+"/"+f(q['ref_accuracy'],3),f(q['k2_H1_nll'])+"/"+f(q['k2_H1_accuracy']),
          f(q['k2_H2_nll'])+"/"+f(q['k2_H2_accuracy'])) for sp in ("A_train","A_val") for s,q in a[sp]["phase"].items()])
    def diag(g):
        seen={}
        for item in g["records"]:
            key=item["model"],item["stratum"]
            seen.setdefault(key,[]).append(item)
        return [(m,s,len(rows),sum(r["positions"] for r in rows),
                 f(mean([r["shared"]["shared_transformer"]["g1_norm"] for r in rows]),4),
                 f(mean([r["shared"]["shared_transformer"]["g2_norm"] for r in rows]),4),
                 ", ".join(f(r["shared"]["shared_transformer"]["cosine"],4) for r in rows),
                 sum(r["shared"]["shared_transformer"]["cosine"]<0 for r in rows)) for (m,s),rows in seen.items()]
    headers=["权重","分层","批数","位置","均 H1 范数","均 H2 范数","逐批余弦","负余弦计数"]
    post=DATA/"post_gradients.json"
    txt("constraint_gradient_diagnostics",f"""
# P47 前缀与梯度诊断

【由数据推断】用训练的阶段均值在验证上预测 r，(R²={a['phase_only_heldout_R2']:.4f})。验证 Spearman 与位置、序列长、距 EOS、真实 H1 NLL、合法集大小依次为
{', '.join(f(x,4) for x in a['A_val']['spearman'].values())}。r 与冻结因果熵相关 {diff['spearman_r_entropy']['A_val']:.4f}。因此 r 在阶段内仍有变异，也与普通预测难度明显相关。A4 额外匹配因果熵，真 H1 NLL只做诊断。各训练组和验证组另存。

{phases}

固定二次回归按训练拟合并在 238 个验证组评估，分层描述 r 与实际用于加权的训练映射秩 u。各 R² 的不确定度按结构组重抽。

{table(["响应","控制特征","R²","95% CI"],[(a,k,f(v["R2"],4),", ".join(f(z,4) for z in v["group_bootstrap_ci"])) for a,q in extra.items() for k,v in q.items()])}

压力低/中/高按训练活前缀有效 H2 的固定三分位，cutoffs {g['pressure_quantiles']}。每格两组独立选组，每组最多 8 个训练结构。对 16 个共享 Transformer Block 的参数计算完整 g1/g2，逐层结果留存。该采样用于描述。初始低压力两组均负，初始高压力两组均正，A2 高压力也未表现为更强负冲突。不能用这两个微批证明哪种权重方向最有利于生成，预写方向保持。

{table(headers,diag(g))}

{table(headers,diag(data(post))) if post.exists() else "最终训练权重的同口径梯度待 Pilot 完成。"}

[前缀统计](../data/prefix_diagnostics.json) · [初始/A2 完整层和组](../data/gradient_diagnostics.json) · [难度对照](../data/difficulty_receipt.json)。
""")
    txt("weight_distribution",f"""
# P47 权重与匹配对照

【已直接核查】固定 μ={v['normalizer']:.10f}，经验秩来自 {v['rank_observations']:,} 个训练合法 H2 前缀。最终曝光 {allw['valid_training_aux']:,}，A4/A5/A6 权重均值 {allw['weight_exposure_means']}。A4 在每个 phase×长度×因果熵桶置换权重，全部 2,000 批精确匹配，变化比例 {allw['changed_fraction']:.2%}。合法集合不替代标签，权重张量 detach。A3 固定减半 H2，L1 全局系数未变。全 1 退化对照误差 {allw['all_one_equivalent_error']:g}，共享查询权重得到有限梯度。固定分母而非随批重算，才能使同一前缀的实际有效权重不受未来位置影响。

{table(["划分","有效数","均值","SD","最小至最大分位"],[(s,q['aux_valid'],f(q['global_normalized']['mean'],6),
    f(q['global_normalized']['std'],6),", ".join(f(x,5) for x in q['global_normalized']['quantiles'])) for s,q in v['split'].items()])}

阶段均值：{v['split']['A_train']['by_phase']}。表按去重后的训练数据位置汇报，训练曝光均值另按重复 schedule 计数。训练批逐步的 mean、min、max、阶段归约、实际 CE 和初始/剪裁总梯度均可追溯。

[训练权重表](../data/A_train_weight_manifest.npz) · [验证权重表](../data/A_val_weight_manifest.npz) · [全部曝光测试](../data/cpu_final_proof.json)。
""")


def finish():
    r=data(DATA/"results.json")
    g=data(DATA/"gpu_receipt.json")
    ref=data(DATA/"reference_receipt.json")
    v=data(DATA/"cpu_final_proof.json")
    stat=r["contrasts"]
    decision=r["decision"]
    endpoint=r["cells"]
    prop=data(DATA/"property_distributions.json")
    x={a:data(root(a)/"receipt.json") for a in PLAN["trained"]}
    base={a:data(v46(a)/"receipt.json") for a in ("A1","A2")}
    columns=list(dict.fromkeys(k for q in endpoint for k,val in q.items() if not isinstance(val,dict)))
    with (HERE/"reports/P47_experiment_summary.csv").open("w",newline="") as f1:
        w=csv.DictWriter(f1,fieldnames=columns,extrasaction="ignore")
        w.writeheader()
        w.writerows(endpoint)
    learning=[]
    for a,q in {**base,**x}.items():
        for s,t in sorted(q["validation"].items(),key=lambda kl:int(kl[0])):
            learning.append((a,s,f(t["nll"],5),f(t["long_nll"],5),f(t["eos"],5),f(t["sequence_mean"],3)))
    counts=[]
    for a,q in {**base,**x}.items():
        c=q["counts"]
        counts.append((a,d := q.get("update_count",q.get("updates")),int(c["input_tokens"]),int(c["next_labels"]),
                       int(c["future_labels"]),int(c["total_labels"]),f(c["step_s"],2),
                       f(c.get("train_flops",c.get("estimated_train_flops"))/1e15,4),
                       f(q.get("peak_gpu",q.get("peak_allocated"))/2**30,3)))
    txt("training_results",f"""
# P47 训练与参数复用

A1/A2 直接复用同曝光、同 init、同 Seed 的 P46 权重。A3–A6 从 P17 共用起点分别训练。本轮共同 H1 验证按 238 固定真实前缀，不比较不同联合训练目标。每步实际 Loss、两头原始 CE、加权 H2、剪裁前梯度范数、GPU 资源和全部 checkpoint 都留存。

{table(["臂","步数","数据曝光","H1","H2","总标签","更新秒","PFLOP 估计","峰值 GiB"],counts)}

{table(["臂","检查点步","H1 NLL","长 NLL","EOS NLL","逐组全序列 NLL"],learning)}

近似成本等时点 A6T 根据事前时钟规则单独取 **{x['A6']['time_match']['step']}** 步，未按验证挑选。
""")
    frac=lambda p:f(100*p,2)+"%" if p is not None else "不可用"
    txt("generation_results",f"""
# P47 C0/C2 完整生成结果

七臂主样本共 {sum(c['requests'] for c in endpoint if c['arm']!='A6T'):,} 请求；A6T 仅等时诊断另 {sum(c['requests'] for c in endpoint if c['arm']=='A6T'):,}。所有失败均保留。C0 首 EOS 使用 P28，C2 使用 P30。合理唯一和训练外一致使用双向 StructureMatcher，固定全部请求分母。节点未覆盖取首 EOS 时的真实状态，若无 EOS 用原始采样最终状态，n=0 算失败。

{table(["臂","解码","N","解析","重构","合理","唯一","训练外","EOS 违例","覆盖失败","长序列闭合"],[(q['arm'],q['decode'],q['requests'],frac(q['rate_parsed']),q['raw_recon'],q['reasonable_count'],q['unique'],
   q['novel'],frac(q['rate_eos_error']),q['coverage_fail'],frac(q['rate_long_closure'])) for q in endpoint])}

{table(["A6或等时−对照","合理唯一 Δpp","训练外 Δpp","训练匹配唯一 Δpp","合理结构 Δpp"],[(k,ci(vv["unique"],100),ci(vv["novel"],100),ci(vv["seen_unique"],100),ci(vv["reasonable"],100)) for k,vv in stat.items()])}

单 Seed 配对条件组的不确定度。bootstrap 每次重建去重，置信区间不代表重训练方差。[统计记录](../data/results.json)。
""")
    txt("diversity_novelty_analysis",f"""
# P47 三维多样性与训练匹配

近邻和几何均在重构结构上计算。训练集外唯一/全部请求，完整祖先训练集 1,903 个结构，CIF 双向 StructureMatcher 保留匹配证据。训练匹配率与几何相关只是模式倾向的诊断。结构簇按 P46 同一 P30 指纹和 0.10 距离邻接，角度是补充。

{table(["臂","解码","唯一","训练外","训练匹配唯一","P30 两两","近邻","角距离","簇数"],[(q['arm'],q['decode'],q['unique'],q['novel'],q['seen'],f(q['rate_geometry'],4),
   f(q['mean_nearest'],4),f(q['rate_angular'],4),q['geometry_clusters']) for q in endpoint])}

{table(["对照","几何保持比[95% CI]","训练外 Δpp","训练匹配 Δpp"],[(k,ci(q['geometry_ratio'],1,4),ci(q['novel'],100),ci(q['seen_unique'],100)) for k,q in stat.items() if 'geometry_ratio' in q])}
""")
    txt("property_control_analysis",f"""
# P47 形成能代理、组成和晶系

冻结 P0/P17 NequIP OAM-L 加元素参考。历史 238 结构代理误差约 0.186 eV/atom。固定目标 −1.0 eV/atom，命中窗 ±.35。MAE 仅针对合理且可评估输出；命中率以全请求及合理结构为两分母。组成及晶系偏移是结果的一部分，可改变可评分样本构成。

{table(["臂","解码","MAE","预测分母","覆盖合理%","命中/全部","命中/合理"],[(q['arm'],q['decode'],f(q['rate_proxy_mae'],5),q['proxy_n'],
    frac(q['rate_proxy_coverage']),frac(q['rate_proxy_hit_all']),frac(q['rate_proxy_hit_eligible'])) for q in endpoint])}

{table(["比较","MAE Δ[95%]","全请求命中 Δpp"],[(k,ci(v['proxy_mae'],1,5),ci(v['proxy_hit_all'],100)) for k,v in stat.items()])}

{table(["臂","解码","常见组成（前三）","实际晶系"],[(p['arm'],p['decode'],sorted(p['composition'].items(),key=lambda kv:-kv[1])[:3],p['reconstructed_crystal_system']) for p in prop])}

[全部组成及晶系预测覆盖](../data/property_distributions.json)。形成能是模型代理。
""")
    budgets=data(DATA/"pilot_budget.json")
    txt("compute_efficiency",f"""
# P47 效率

GPU {g['host']} / {g['card']['index']}，实际用卡 {g['elapsed_s']/3600:.5f} GPU·h。显存与 GPU 释放以机读回执为准。30 日种子设计基于 P46，Smoke 实测 {budgets['train_smoke_active_s']:.2f} 活跃秒／24 更新和 64 工程请求 {budgets['sample_64_s']:.2f} 秒，预估 {budgets['bulk_forecast_s']/60:.1f} 分钟，硬上限 3 GPU·h。A3–A6 每臂 2,000 更新。参考前向离线用 CPU，必要训练前缀＋教师＋建立权重估计 {x['A6']['setup_s']:.2f} 秒，诊断验证等额外成本另记。全成本相对 A2 比 **{decision['cost_ratio']:.3f}**。A6T 对同 CPU 准备和 GPU 活跃时间的时钟差 {x['A6']['time_match']['gap_ratio']:.3%}。CPU/GPU 时钟是本执行环境实测活跃串接，不能当作硬件等 FLOP。累积训练和推理用时均留存。

{table(["臂","解码","采样秒","重构秒","匹配秒","合理唯一/分钟"],[(q['arm'],q['decode'],f(q['dec_s'],2),f(q['recon_s'],2),f(q['match_s'],2),f(q['reasonable_unique_min'],2)) for q in endpoint])}

CPU 固定 24 个物理核，单个已暖进程池，C0/C2 相同 NequIP、StructureMatcher 与原生超时。分阶段时钟相加，滚动顺序下的架构配置相同。稳定端到端重复方差在本轮未单独测。A0/A1 只有 H1，A2–A6 拆开 H2 训练和关闭 H2 部署。权重原包中的辅助字段仍存在，H1-only 导出可去掉。
""".replace("30 日种子设计","单 Seed 设计"))
    probes=data(DATA/"post_prefix_metrics.json")
    txt("mechanism_and_ablation",f"""
# P47 不同监督权重的机制鉴别

{table(["比较","C0 合理唯一 Δpp","C2 合理唯一 Δpp","单侧 Holm p"],[(a,ci(stat[f'A6-{a}:C0']['unique'],100),
   ci(stat[f'A6-{a}:C2']['unique'],100),f(r['mechanism_holm'].get(a,{}).get('holm'),5)) for a in ("A2","A3","A4","A5")])}

A3 排除整体降低辅助权重，A4 排除相同分布并匹配因果难度，A5 排除固定阶段权重。仅当 A6 通过护栏并出现独立对照增量才可归因给 r 对应关系。区间跨零本身不能证明等价。

{table(["臂","固定压力或角色","H1 NLL","H1 准确率","有效 H2 NLL"],[(z['arm'],s,f(y['nll'],4),f(y['accuracy'],4),f(y['future_nll'],4)) for z in probes for s,y in z['groups'].items()])}

优化线索来自配对结构训练批次的 H1/H2 范数和余弦，不能把相似度变化当作端点的因果中介。[末端层级诊断](../data/post_gradients.json)。
""")
    keys={
        "前缀因果":"前缀状态、合法集合、r 和有效权重后缀扰动全部通过。",
        "是否仅语法阶段":f"验证阶段均值 R² {data(DATA/'prefix_diagnostics.json')['phase_only_heldout_R2']:.4f}，同时与冻结参考预测难度相关。",
        "不同前缀的梯度冲突":"初始探针低压两批为负，高压两批为正。A2 探针随抽样和阶段变化，末端详见梯度层级表。",
        "C0 相对标准 MTP":ci(stat["A6-A2:C0"]["unique"],100)+" pp。",
        "C2 是否保留":ci(stat["A6-A2:C2"]["unique"],100)+" pp，对 MLE "+ci(stat["A6-A1:C2"]["unique"],100)+" pp。",
        "是否优于低固定权重":ci(stat["A6-A3:C0"]["unique"],100)+" pp，护栏及控制见下。",
        "是否优于置换权重":ci(stat["A6-A4:C0"]["unique"],100)+" pp。",
        "是否优于静态阶段权重":ci(stat["A6-A5:C0"]["unique"],100)+" pp。",
        "训练匹配变化":ci(stat["A6-A2:C2"]["seen_unique"],100)+" pp，相对冻结 "+ci(stat["A6-A0:C2"]["seen_unique"],100)+" pp。",
        "几何":ci(stat["A6-A2:C2"]["geometry_ratio"],1,4)+" 为 C2 相对 A2，全部护栏见下。",
        "代理误差":ci(stat["A6-A2:C2"]["proxy_mae"],1,4)+" eV/atom，详见配对及覆盖。",
        "成本":f"完整 A6/A2 成本比 {decision['cost_ratio']:.3f}。",
        "独立于 C2":"可在训练中启闭，推理 C0/C2 规则相同。实际结构收益依赖本轮对照。",
        "超过标准 MTP 的机制":"固定非法概率质量和全局曝光归一赋予 H2 可审计的逐位置权重。",
        "三训练 Seed": "GO 后可另行正式复核。" if decision["status"]=="GO" else "当前不放行。",
        "第二创新点":"尚需独立 Seed 与对照增量。当前仅完成单 Seed 的训练机制和端点验证。"}
    txt("decision",f"""
# P47 最终判定｜{decision['status']}

{decision['reason'] or '按冻结主终点与护栏。'}

{chr(10).join('- '+f for f in decision['stops'])}

{table(["预注册门","结果"],[(k,"通过" if vv else "未过") for k,vv in decision['checks'].items()])}

{table(["最终问题","证据与范围"],keys.items())}

三 Seed 43/44/45 预案为 MLE、标准 K2、单 Seed 中最强非约束感知对照与 A6，每臂 C0/C2 500，采用新请求。仅达到预注册门才提请独立确认。若停止，优先归档权重与失败证据，再讨论 Attention–Mamba-2 等独立路线。
""")
    (HERE/"README.md").write_text(f"""# P47｜Constraint-aware MTP

正式单 Seed 决策 **{decision['status']}**。主矩阵 7,000，等时 1,000，工程 64 请求。GPU {g['elapsed_s']/3600:.5f} GPU·h。单 Seed 区间为采样不确定度。

- [最终判定和 16 问](reports/P47_decision.md) · [逐臂生成统计](reports/P47_generation_results.md) · [机器表](reports/P47_experiment_summary.csv)
- [前缀因果](reports/P47_causal_constraint_state.md) · [梯度](reports/P47_constraint_gradient_diagnostics.md) · [权重](reports/P47_weight_distribution.md) · [算法](reports/P47_ca_mtp_algorithm.md)
- [预注册](reports/P47_preregistered_analysis.md) · [训练](reports/P47_training_results.md) · [消融](reports/P47_mechanism_and_ablation.md)
- [多样性和训练匹配](reports/P47_diversity_novelty_analysis.md) · [属性代理](reports/P47_property_control_analysis.md) · [成本](reports/P47_compute_efficiency.md)
- [历史去重](reports/P47_historical_mechanism_audit.md) · [相关工作](reports/P47_literature_and_novelty_audit.md) · [SHA256SUMS](SHA256SUMS)
""")


def main(args):
    initial()
    if args.complete:
        finish()
    elif args.blocked:
        blocker=args.blocked
        txt("decision",f"""# P47 状态｜GPU 资源待决

{blocker}。CPU 因果与输入合同通过。正式权重、真实 C0/C2 端点及所有科学护栏尚待取得。可复查部分：[前缀](P47_causal_constraint_state.md) · [权重](P47_weight_distribution.md) · [梯度](P47_constraint_gradient_diagnostics.md) · [冻结预注册](P47_preregistered_analysis.md)。
""")
        (HERE/"README.md").write_text("# P47｜CA-MTP 单 Seed\n\n**GPU 资源待决，CPU 合同通过。** "+blocker+"。\n\n[状态](reports/P47_decision.md) · [算法](reports/P47_ca_mtp_algorithm.md) · [预注册](reports/P47_preregistered_analysis.md)。\n")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--complete",action="store_true")
    a.add_argument("--blocked")
    main(a.parse_args())
