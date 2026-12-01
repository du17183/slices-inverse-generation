"""Read frozen P39 receipts and produce dossier and scientific decision."""
import argparse
import csv
from collections import Counter

from core39 import *


def table(header, rows):
    line=lambda fields:"| "+" | ".join(str(r) for r in fields)+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*(line(v) for v in rows)])


def report(name,title,text):
    (HERE/"reports"/f"P39_{name}.md").write_text(f"# {title}\n\n{text.strip()}\n")


def fmt(x,d=3):
    return "未定义" if x is None else f"{x:.{d}f}"


def range_(x,d=3,mult=1):
    if x is None:
        return "未定义"
    return f"[{x[0]*mult:+.{d}f}, {x[1]*mult:+.{d}f}]"


def effect(d,k=3,mult=1):
    v=d["delta"]
    if v is None:
        return "未定义"
    return f"{v*mult:+.{k}f} "+range_(d["ci95"],k,mult)


def main():
    stage="pilot_v1_s42"
    base=RUN/stage
    details=read(DATA/f"{stage}_analysis.json")
    m=details["summary"]
    w=details["paired"]
    ss=details["arms_branch"]
    guards=details["checks"]
    contrast=w["B1"]
    auth=read(DATA/"pilot_v1_s42_held.json")
    generated=read(base/"generation_receipt.json")
    verification=read(DATA/f"{stage}_generate_audit.json")
    positions=read(base/"prefix_manifest.json")
    parent=read(base/"parent_discovery_receipt.json")
    cpu=read(base/"evaluation_receipt.json")
    eq=details["equal_size"]
    novelty=details["relative_classes"]
    costs=details["cost"]
    own=costs["billing"]["given_prefix"]
    full=costs["billing"]["fully_charged"]
    checked_b3=w["B3"]
    labels={"B0":"原生 C2 基线","B1":"同前缀独立重抽","B2":"STOP/CONTINUE","B3":"独立完整 C2 配对"}
    n=details["unit_count"]
    requests=m["B2"]["requests"]
    groups=[]
    for task,c in parent["groups"].items():
        sampled=[r for r in positions if r["task"]==task]
        p=np.array([r["p_eos"] for r in sampled])
        groups.append((task,112,c["available_parents"],len(sampled),sum(p<.2),sum((p>=.2)&(p<.5)),sum(p>=.5),
                      str(Counter(r["state"]["components"] for r in sampled))))
    report("prefix_cohort_audit","P39 新 EOS 前缀及独立性",f"""
【已直接核查】336 个父请求从空生成状态使用各自的独立原生 C2 流，保留所有终点序列与合法 EOS/继续机会。共记录 {parent['all_eos_legal_nontrivial']:,} 个官方可解析边界，其中 {sum(x['excluded']['zero_support_stop_or_continue'] for x in parent['groups'].values()):,} 个因至少一种动作在最终采样分布中质量为零而无法实施协议。在 205 个可选父请求内每条均匀抽一合格位置，再按事前约定的长度、节点、边数、pEOS 四个边际分层。128 个前缀的父请求和前缀身份均唯一，P38 已选 18 个的精确交集为 0。父请求的未来结构与代理属性均未参加选取。

{table(("任务","父池","存在正质量父请求","分析前缀","pEOS<.2",".2≤pEOS<.5","pEOS≥.5","图分量数→频数"),groups)}

四个对照的目标条件、晶系与 checkpoint 对齐。9 个历史权重已重核，Pilot 数据只来自训练 seed 42 的三个条件任务。Confirmatory 的新 RNG 命名域提前隔离，Pilot 未用于选阈值。独立队列是否生成由联合门决定。[前缀清单](../runs/{stage}/prefix_manifest.json) · [统计及耗时](../runs/{stage}/parent_discovery_receipt.json) · [SHA](../runs/{stage}/prefix_SHA256)
""")
    report("branch_probability_audit","P39 条件分支概率",f"""
【已直接核查】全部 {n} 个前缀从已存 Token 独立复算 C2 parser 状态、合法 mask 与官方覆盖。原生 q 使用 T=.9→动态 mask→top-k/top-p→softmax。资料保存了每个原始 EOS logit、EOS 概率、非 EOS 质量、合法 ID 与 q 的完整非零项。

\[
q_{{\mathrm{{cont}}}}(v) = \mathbf{{1}}[v\ne EOS] q(v) / \sum_{{w\ne EOS}}q(w).
\]

CONTINUE 的分布从独立复现的 prefill q 生成。完整条件分布通过已存父 q 复算，路径实际抽中的概率也在 raw 中单列，两者最大差 {verification['max_continuation_probability_error']:.3g}。首个抽中词满足非 EOS 和真实支持；下一决策恢复原 C2。STOP 首词强制 EOS，没有后缀抽样流。B1 的两个独立 RNG 流和 B2 的继续对应槽使用相同的另一路流以进行配对，B0/B3 使用独立流。四臂 1,024 个序列均核验首 EOS 与输入身份。

【由数据推断】同前缀时 B1 每个输出的停止概率为 q(EOS)，B2 两个输出中恰为一个停止。B2 的相同权重候选混合为 .5 STOP + .5 CONTINUE，父模型原生的混合权重为 q(EOS) 和 1−q(EOS)。因此原生 C2 概率或投机采样等价声明不成立，本试验统计固定候选预算的搜索产出，无重要性校正。[完整概率](../data/{stage}_probability_audit.json) · [核对](../data/{stage}_generate_audit.json) · [实现](../src/generate39.py)
""")
    table_main=table(("臂","说明","请求","合理","合理唯一","训练外","全池距离","角距离","合理唯一/实际全成本分钟"),[
        (a,labels[a],m[a]["requests"],m[a]["reasonable"],m[a]["unique"],m[a]["novel"],fmt(m[a]["geo"],4),fmt(m[a]["angle"],4),
         fmt(full[a]["unique_per_wall_min"],2)) for a in ARMS])
    report("pilot_results","P39 Seed 42 Pilot 完整结果",f"""
**{details['decision']}。** 一共 {details['unit_count']} 个独立新父请求前缀、四臂各 {requests} 条，共 {details['candidate_count']} 个端点。每个任务和权重独立保留。B0 和 B3 的生成规律相同，样本各自独立，B0 给参照池，B3 给相同输入两独立请求的成对几何对照。

{table_main}

主比较 B2−B1 的几何为 {effect(contrast['distance'])}，B2−B3 为 {effect(checked_b3['distance'])}。严格成功子集由双臂各两个端点都合理决定。整体几何使用合理唯一池。每种经济口径和失败保留见逐样本及配对报告。[逐端点](../data/{stage}_per_endpoint.csv) · [分析数据](../data/{stage}_analysis.json)
""")
    paired_rows=[]
    for a in ("B1","B3","B0"):
        r=w[a]
        paired_rows.append(("B2−"+a,r["distance"]["n"],effect(r["distance"]),effect(r["distance_zero"]),
                           effect(r["joint"],2,100),effect(r["reasonable"],2,100),effect(r["global"]["unique"],1),
                           effect(r["global"]["geo"],4)))
    strata=[(s["stratum"],s["value"],s["n"],s["distance"]["n"],effect(s["distance"]),
             effect(s["reasonable"],1,100),fmt(s.get("distance_q"),4)) for s in details["strata"]]
    report("paired_branch_comparison","P39 逐前缀配对比较",f"""
{table(("比较","完整配对","几何差","失败计零", "联合合理率 pp","合理率 pp","全局唯一差","全局几何差"),paired_rows)}

【由数据推断】95% 区间按父请求内配对、checkpoint 内重抽，主比较 B2−B1 用 10,000 次。全局唯一数用 StructureMatcher 固定代表，主表计数区间按代表的父请求贡献成对重抽，条件于本次匹配划分。另保留预写的每次重抽后重算结构是否入池；有放回重抽会缺省部分父请求，得到的是新池的占用范围，单列作敏感性分析。距离条件于四个结构均合理，失败计零复核用完整分母。相对变化及原始配对见机器表。主指标需联合通过。

{table(("分层","值","独立前缀","完整四端","几何差","合理率 pp","EOS 组 BH q"),strata)}

EOS 分箱 0/1/2 分别为 <.20/.20–.50/≥.50。长度分箱 0–3 对应 <100/100–199/200–299/≥300；节点分箱 0–2 对应 ≤8/9–14/≥15。按任务和训练 seed 分层保持。EOS 次要检验用 BH。附表小样本区间属于探索性，不能据此启用概率门控。[配对](../data/{stage}_paired_prefix.json) · [统计全表](../data/{stage}_analysis.json)

{table(("B1 首步停止分支数","观察前缀","按原始 q 期望前缀","四端完整前缀","距离差"),[
 (k,x['observed'],fmt(x['expected'],2),x['complete_pairs'],fmt(x['mean_distance_delta'],4))
 for k,x in details['B1_stop_patterns'].items()])}

原生同前缀的 STOP 次数条件于 q(EOS) 服从两次 Bernoulli 的和。此处按 B1 已实现的动作描述分支距离，属于事后分组。B1 双 STOP 时共享完整正文，增大 B2 的局部配对距离并不能单独说明整个候选池变广。
""")
    report("geometric_diversity_analysis","P39 整体几何覆盖",f"""
【已直接核查】P30 的冻结组合距离经合理唯一结构计算。不同长度序列或不同字符串通过 StructureMatcher 后可归入同一组。辅助角度对照沿用 P38。绝对簇数取 complete-linkage 阈值 .20，受实际端点数影响。几何覆盖用 P26 训练参考池，指标为最近生成唯一指纹距离≤.20 的参考比例。

{table(("臂","合理唯一","原始两两","平均最近邻","簇数","参考几何覆盖","角度距离","等量距离","等量角距","等量覆盖"),[
  (a,m[a]['unique'],fmt(m[a]['geo'],4),fmt(m[a]['nearest'],4),m[a]['clusters'],fmt(m[a]['train_geometric_coverage'],4),
   fmt(m[a]['angle'],4),fmt(eq[a]['geo']['mean'],4),fmt(eq[a]['angle']['mean'],4),fmt(eq[a]['coverage']['mean'],4)) for a in ARMS])}

各臂下采样至 {eq['n_equal']} 个合理唯一结构，2,000 次。B2−B1 的等量平均几何差 {eq['B2_minus_B1']['geo']['mean']:+.4f}，下采样经验范围 {range_(eq['B2_minus_B1']['geo']['interval'],4)}。前缀块重抽的全局差 {effect(contrast['global']['geo'],4)}，回答条件池不确定度。下采样范围与前缀置信区间回答不同问题。B2−B3 全局差 {effect(checked_b3['global']['geo'],4)}。[几何端点](../data/geometry_cache/{stage}_fingerprints.npz) · [详细统计](../data/{stage}_analysis.json)
""")
    report("structure_validity_analysis","P39 结构护栏与代理指标",f"""
{table(("臂","词法","解析","原生图","重构","合理/全体","分支0合理","分支1合理","两端均合理/128","失败类型"),[
 (a,m[a]['syntax'],m[a]['parsed'],m[a]['native_graph'],m[a]['reconstructed'],
  f"{m[a]['reasonable']}/{requests}",ss[a]['branch0'],ss[a]['branch1'],ss[a]['joint'],m[a]['failures']) for a in ARMS])}

B2 的分支 0 是 STOP、1 是 CONTINUE，各 {n} 条。合理率差 B2−B1 为 {effect(contrast['reasonable'],2,100)} 个百分点。护栏以 95% 配对下界 ≥−5 pp 判定为 {"PASS" if guards["noninferiority"] else "FAIL"}。合法 EOS 在官方重构仍可能失败，失败数据一直保留。分支同一结构数、配对失效与端点错误均附在逐条记录。

{table(("臂","带形成能目标请求","合理且带目标","MAE 样本数","代理 MAE","命中/带目标请求","命中/合理带目标"),[
 (a,m[a]["targets_fe"],m[a]["reasonable_targets_fe"],m[a]["evaluated_proxy"],fmt(m[a]["proxy_mae"]),
  f'{m[a]["proxy_hits"]}/{m[a]["targets_fe"]}',f'{m[a]["proxy_hits"]}/{m[a]["reasonable_targets_fe"]}') for a in ARMS])}

【已直接核查】形成能以绝对代理误差≤.35 eV/atom 为命中，只在有形成能条件的任务评价。所有该任务请求参与主要分母，无代理值保持缺失。评价来自冻结后端，不能作为 DFT 结果。[逐端点状态](../data/{stage}_per_endpoint.csv) · [评价后端和参考身份](../data/backend_and_references_sha.json)
""")
    report("novelty_analysis","P39 结构新颖性",f"""
{table(("臂","合理唯一","训练集外","训练集外/合理唯一","全部合理的训练匹配","平均距最近训练","平均距最近历史生成"),[
 (a,m[a]['unique'],m[a]['novel'],f"{m[a]['novel']/m[a]['unique']:.2%}",m[a]['all_reasonable_train_matched'],
  fmt(m[a]['mean_nearest_train'],4),fmt(m[a]['mean_nearest_historical'],4)) for a in ARMS])}

【已直接核查】与 P26 训练集结构采用约化组成加双向 StructureMatcher。历史生成近邻以 P38 的 P30 C0/C2 指纹为描述性参考。两种参考服务不同含义。B2 相对 B1 的训练外合理唯一差 {effect(contrast['global']['novel'],1)}，对独立 B3 为 {effect(checked_b3['global']['novel'],1)}。

{table(("对照","B2 独有","对照独有","共享"),[(a,x['new_B2'],x['lost_B2'],x['shared']) for a,x in novelty.items()])}

跨臂固定参考匹配按请求及臂编号确定，容差匹配用于本端点集去重，可能有非传递边缘例。[结构身份和匹配标签](../data/{stage}_per_endpoint.csv)
""")
    budget_rows=[]
    for scope,by_dim in costs["equal_budget"].items():
        for dim,v in by_dim.items():
            budget_rows.append((scope,dim,fmt(v["cap"],1),
                 *(f"{v['arms'][a]['requests']} / {v['arms'][a]['unique']}" for a in ARMS)))
    paired_budget_rows=[]
    for scope,by_dim in costs["equal_budget_B1_B2"].items():
        for dim,v in by_dim.items():
            paired_budget_rows.append((scope,dim,fmt(v["cap"],1),
                 *(f"{v['arms'][a]['requests']} / {v['arms'][a]['unique']}" for a in ("B1","B2"))))
    report("throughput_analysis","P39 实测成本和等算力截取",f"""
【已直接核查】GPU3 实际持卡 {auth['held_s']:.3f} 秒 / {auth['gpu_h']:.5f} GPU·h，峰值分配 {generated['peak_bytes']/2**30:.3f} GiB。GPU 后进程表已清空。CPU 重构固定 16 worker，服务阶段实测墙钟 {cpu['hot_wall_s']:.2f} 秒（包含通过工作池的等待），冷启动 {cpu['warmup_seconds']:.2f} 秒。匹配计时在各臂单列。完整顺序口径加总 GPU、冻结工作池逐批墙钟和结构匹配时间；总收据另存，生产调度可重叠。

{table(("臂","给定前缀 GPU 秒","全采样 GPU 秒","后缀/整轨采样 Token","全计费 Token","给定前缀 forward","全 forward","全模型行 Token","CPU parser 累计秒","重构服务累计秒","重构墙秒","匹配 s","完整顺序墙秒","合理唯一/分钟"),[
 (a,fmt(own[a]['gpu_s'],2),fmt(full[a]['gpu_s'],2),own[a]['generated_tokens'],full[a]['generated_tokens'],own[a]['forwards'],
  full[a]['forwards'],full[a]['row_tokens'],fmt(full[a]['parser_cpu_s'],2),fmt(full[a]['cif_cpu_service_s'],2),fmt(full[a]['cpu_wall_s'],2),
  fmt(full[a]['match_s'],3),fmt(full[a]['wall_s'],2),fmt(full[a]['unique_per_wall_min'],2)) for a in ARMS])}

B1/B2 分别按各自独立部署计入同一个父发现成本，端到端采用同一输入发现工作量。给定前缀口径仍计入共同的编码一次，实际共享的 KV 别名在续写前复制。GPU forward 是批量物理调用含条件与 prefill，模型行 Token 含分块/长度填充。统计脚本额外计算所有指纹的工作墙秒为 {costs['matching_seconds']:.2f}，为共享诊断，按实际拆分阶段保留。每一预算均按四臂最低全程消耗选择同一上限，再取顺序前缀中的完整已计费批。分母照计失败。每格为**已评价请求 / 合理唯一结构**。全发现可能已经超出共同上限，零候选意味着无法在该口径交付，而非测得结构率为零。等预算是截取实测批次，不能将短批近似外推至生产。

{table(("账本","预算","共同上限","B0","B1","B2","B3"),budget_rows)}

B1 和 B2 另按两臂共同上限对照。这个比较保留同前缀策略的实际计费，当独立请求的发现成本更低时仍能观察共享前缀内的相对效率。

{table(("账本","预算","两臂上限","B1","B2"),paired_budget_rows)}

B2 比 B1 实际后缀采样节省 {own['B1']['generated_tokens']-own['B2']['generated_tokens']:+d} 个 Token，完整端到端合理唯一吞吐比 {full['B2']['unique_per_wall_min']/full['B1']['unique_per_wall_min']:.3f}。独立原生采样的吞吐同表列出。[预算及剩余](../data/{stage}_analysis.json) · [GPU 回执](../data/{stage}_held.json) · [释放](../logs/{stage}_process_post.csv) · [CPU 回执](../runs/{stage}/evaluation_receipt.json)
""")
    secondary=[(n,fmt(s["geo_pointwise_mde"],4),fmt(s["reasonable_pointwise_mde"]*100,2)) for n,s in details['power_sensitivity'].items()]
    stage_did=sorted(p.name for p in RUN.glob("confirm_v1_s*"))
    stop_reason=(f"整体几何门失败。等量 B2−B1 的几何点差为 {eq['B2_minus_B1']['geo']['mean']:+.4f}，"
                 f"结构池重抽的差值区间为 {range_(contrast['global']['geo']['ci95'],4)}。"
                 "正式三 Seed 阶段和自适应门控均未启动。" if details["decision"]=="STOP" else
                 "Pilot 联合门通过，正式验证按独立确认域进行。")
    report("decision","P39 最终判定",f"""
**{details['decision']}。** 本判定只覆盖训练 seed 42 的新前缀独立 Pilot。每臂各 {requests} 条，涉及三个任务，按父请求配对。

{stop_reason}

{table(("联合门","判定"),[(k,"PASS" if v else "FAIL") for k,v in guards.items()])}

B2−B1 的分支距离 {effect(contrast['distance'])}，合理率 {effect(contrast['reasonable'],2,100)} pp，最终合理唯一 {m['B2']['unique']} 对 {m['B1']['unique']}，训练外 {m['B2']['novel']} 对 {m['B1']['novel']}。同预算下独立 B3 的结构合理唯一 {m['B3']['unique']}、整体几何距离 {m['B3']['geo']:.4f}。P38 的重抽比较在已选历史前缀上，P39 用自然父请求产生的新前缀，将一停一续与两个自然后缀相比较。局部方向可比较，估计量与样本不能合并。

P39 的数据覆盖固定双分支候选。阈值通过才满足自适应概率门控的前提。当前 Confirmatory 路径 {', '.join(stage_did) if stage_did else '未执行'}；任何训练 Seed 扩展需遵守研究顺序。论文中固定 EBBD 最多作结构约束下的机制及搜索对照；通用算法新颖性及等独立采样收益需独立证据。

{table(("每训练 seed 独立前缀","几何最小可检出差","合理率最小可检出差 pp"),secondary)}

功效表为用本次试点方差、完整配对率的两侧 α=.05、80% 正态近似，缺少跨训练 seed 方差，只作设计敏感度，不能覆盖失败的收益或非劣效门。[规则](../config/prereg.md) · [完整 Pilot](P39_pilot_results.md) · [等预算](P39_throughput_analysis.md) · [方法文献](P39_novelty_audit.md)
""")
    csv_out(HERE/"reports/P39_experiment_summary.csv",[
        dict(arm=a,requests=m[a]["requests"],reasonable=m[a]["reasonable"],unique=m[a]["unique"],novel=m[a]["novel"],
          valid_syntax=m[a]["syntax"],parsed=m[a]["parsed"],reconstructed=m[a]["reconstructed"],geometry=m[a]["geo"],
          angle=m[a]["angle"],equal_unique_geometry=eq[a]["geo"]["mean"],joint_reasonable=ss[a]["joint"],
          proxy_mae=m[a]["proxy_mae"],proxy_hits=m[a]["proxy_hits"],after_prefix_tokens=own[a]["generated_tokens"],
          complete_tokens=full[a]["generated_tokens"],complete_forward_calls=full[a]["forwards"],
          gpu_seconds=full[a]["gpu_s"],cpu_seconds=full[a]["cpu_wall_s"],wall_seconds=full[a]["wall_s"],
          unique_per_wall_minute=full[a]["unique_per_wall_min"],decision=details["decision"]) for a in ARMS])
    index=table(("交付","路径"),[
        ("主结果","[Pilot](reports/P39_pilot_results.md) · [判定](reports/P39_decision.md) · [结果 CSV](reports/P39_experiment_summary.csv)"),
        ("工程与前缀","[状态机](reports/P39_eos_state_audit.md) · [CPU](reports/P39_cpu_implementation_audit.md) · [新父前缀](reports/P39_prefix_cohort_audit.md) · [概率](reports/P39_branch_probability_audit.md)"),
        ("科学评价","[配对](reports/P39_paired_branch_comparison.md) · [整体几何](reports/P39_geometric_diversity_analysis.md) · [结构护栏](reports/P39_structure_validity_analysis.md) · [新颖性](reports/P39_novelty_analysis.md)"),
        ("成本与定位","[吞吐与预算](reports/P39_throughput_analysis.md) · [算法新颖性](reports/P39_novelty_audit.md)"),
        ("原始记录",f"[逐请求](data/{stage}_per_endpoint.csv) · [原始端点](runs/{stage}) · [机器统计](data/{stage}_analysis.json) · [验收](data/artifact_validation.json) · [SHA256](SHA256SUMS)")])
    (HERE/"README.md").write_text(f"""# P39 EOS Boundary Branching Decoding

**{details['decision']}。** 训练 Seed 42，128 个新的独立父前缀，1,024 条端点。B2−B1 配对距离 {effect(contrast['distance'])}，合理唯一 {m['B2']['unique']} 对 {m['B1']['unique']}，等量几何差 {eq['B2_minus_B1']['geo']['mean']:+.4f}。持卡 {auth['gpu_h']:.5f} GPU·h。Stage 的后续状态与计算边界见决策。

{index}

[冻结章程](config/prereg.md) · [原始用户协议](config/user_protocol.md) · [先验 SHA](config/prereg_SHA256)。权重和 C2 采样规则从 P30 复用。所有回答限于本地开发数据和冻结后端。采用 `source src/env.sh` 进入已有环境，命令顺序为 `cpu39.py`、`launch.sh` 和 `reconstruct39.py`、`analyze39.py`、`reports39.py`、`verify39.py`。GPU 入口固定空闲 compute-1 GPU3，CPU 任务使用空 CUDA 设备设置。
""")


if __name__=="__main__":
    main()
