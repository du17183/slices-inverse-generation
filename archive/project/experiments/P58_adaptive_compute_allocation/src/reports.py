"""Render the P58 result tables from completed CPU receipts."""
import csv
import json
from collections import Counter
from pathlib import Path

H=Path(__file__).resolve().parents[1]


def load(p):
    return json.loads((H/p).read_text())


def csvload(p):
    with (H/p).open() as f:
        return list(csv.DictReader(f))


def put(file,content):
    (H/"reports"/f"P58_{file}.md").write_text(content.strip()+"\n")


def table(headers,rows):
    head="| "+" | ".join(headers)+" |\n| "+" | ".join("---" for _ in headers)+" |\n"
    return head+"\n".join("| "+" | ".join(str(i) for i in r)+" |" for r in rows)


def num(x,n=2):
    return "NA" if x is None else f"{x:.{n}f}"


def main():
    c=load("data/coverage.json")
    r=load("data/replays.json")
    p=load("data/prediction_metrics.json")
    feedback=load("data/feedback_transitions.json")
    qa=load("data/matcher_feedback_audit.json")
    sensitivity=load("data/split_overlap_sensitivity.json")
    aggregate=load("data/paired_p46_aggregates.json")
    stat=csvload("data/group_bootstrap_diagnostics.csv")
    costs=load("data/p46_cost_attribution.json")
    archive=load("data/p56_reference.json")
    coverage=csvload("data/p46_exact_prefix_coverage.csv")
    policies=[f"B{i}" for i in (0,1,2,3,4,5,6,8)]
    sources=load("manifests/support_file_inventory.json")
    cpu=load("logs/cpu_execution.json")
    matching=qa["counts"]

    put("P56_budget_reaudit",f'''
# P56 双预算真实源码与结果复核

【已直接核查】原代码在 `contexts` 从 P55 取前 64 位置的状态与压力（26–54 行），`cohort` 连接 P46 M3 的 500×3×2 个已有终点、worker service、端点合理性、冻结重复图与几何（56–77 行）。`out_of_fold` 按训练/验证 Crystal Group 四折拟合，简单分数为合理概率/预计 CPU 成本，复杂分数加熵、压力及其他状态特征，另试固定可见前缀密度序（89–110、145–176 行）。政策对同一已经生成的候选池作排序，在 CPU worker 服务预算截断。真实服务成本在结果评估才扣费，全部端点及失败均保留。

【已直接核查】第二条预算曲线单独执行 `500×64` 的固定前缀槽开销，按 `415−64` 给一次已记录后缀的继续额度。每条请求至多保留一个原有后缀。源码没有 CUDA 计时分解、实际暂停复活、重复抽样、在线重构回传，也没有针对 StructureMatcher 单独分配预算。P56 的 C3 继续价值在设计文件里明确 BLOCKED。标为“双预算”指两项独立离线诊断，无法从归档证明真正 GPU/CPU 联合调度。

【已直接核查】重新按原匹配图和归档策略选择集合复算 144 个策略×模式×训练种子×预算格子的合理数、合理唯一数和训练外合理唯一数，全部对齐。半数 C2 CPU 服务预算，FIFO **695**，Simple **982**，RiskPerCost **983**，Density **982**。复杂相对 FIFO **+288**，相对 Simple **+1**（旧 50 组区间 **[−14,+18]**）。C0 同阈值 FIFO **399**，Simple **289**，RiskPerCost **345**，Density **355**。旧 CI 的方法为对冻结已选代表的组贡献重抽，并非重做每次匹配或调度。C0 的增量只能相对弱的 Simple 报告，FIFO 在该预算更强。

[原始代码副本](../src/P56_adaptive_frozen.py) · [历史选择和数值](../../P56_innovation_discovery/adaptive_inference/selected_requests.json) · [预算台账](../../P56_innovation_discovery/adaptive_inference/budget_curves.csv) · [原结论](../../P56_innovation_discovery/reports/P56_adaptive_search_novelty_audit.md)
''')

    costtable=table(("Seed","解码","生成批次秒","物理前向","padding 槽位","worker CPU 秒","24 worker 墙秒","Matcher 墙秒","重构分项墙秒"),
         [(x["seed"],x["decoder"],num(x["reported_decode_seconds"]),x["physical_steps"],x["padded_row_tokens"],
           num(x["worker_service_s"]),num(x["cpu_wall_s"]),num(x["match_workflow_wall_s"]),num(x["summed_stage_wall"].get("reconstruct_s")))
          for x in costs])
    p39table=table(("P39臂","批次秒之和","共用 prefill 秒","parser 秒","前向计数","row-token","新增位置"),
                [(k,num(v["seconds"],3),num(v["shared_prefill_seconds"],3),num(v["parser_s"],3),
                  v["forwards"],v["row_tokens"],v["generated_tokens"]) for k,v in c["P39_block_cost"].items()])
    put("pipeline_cost_attribution",f'''
# 已计量的生成与验证成本

【已直接核查】历史 P46 标准 K=2 使用 next-token head，所有 batch 为 20×415 槽。生成秒数是历史批次窗口墙钟，包含 Python parser、mask 与状态更新，非纯 GPU active time。CPU 分项墙钟是各 worker 内计时的和，有重叠，不能和 24-worker 管线墙钟或 worker CPU 秒相加。Matcher 墙钟是归档完整工作流，包含参考和指纹等联合环节。

{costtable}

【已直接核查】P39 一组实际共用一次 prefill。B1/B2 的历史臂表均记进同一 prefill 归因，横向比较时不得再叠加两臂。日志的 batch 前向与 token 受缓存、提前停止与行 padding 影响。

{p39table}

| 分项 | 历史覆盖 | 可用于 P58 的计量 |
| --- | --- | --- |
| Prefix Prefill | P39 每块，P57-B 固定 128 块微基准 | 逐候选 GPU active NA |
| Token Decode | P46/P39 批次墙钟、forward、row-token，P33 microbenchmark | 不可给新批次按 token 换算秒 |
| Parser / C2 Mask / Prefix State Update | P39 block parser、P30 mask 缓存基准与 P55 逐位置状态 | 无三项逐候选计时，P46 不从整批均摊 |
| CIF 重构 / 合法性 | P46/P39 逐候选 worker CPU 和 worker 的 parse、graph、reconstruct 等服务阶段 | 可回放已有候选的 CPU 服务成本，不含独立 Matcher |
| Matcher / 指纹 / 属性代理 | 冻结距离、结构去重和 proxy 可重算，历史 CPU 评估汇总 | Matcher 的逐候选实测 NA，指纹与代理也无独立逐迹成本 |
| Cache Snapshot / Restore | P33、P57-A/B 汇总独立基准 | 不可归因到 P46/P39 的历史某条后缀 |
| 真实端到端流水线 | 标准策略 P30/P46 有原始阶段时钟，P57-B 为服务段吞吐 | P58 新调度的并发、积压和缓存成本 NA |

[逐批 P39 归档](../data/p39_cost_attribution.json) · [P46 分项](../data/p46_cost_attribution.json) · [P57-B 微基准](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_inference_efficiency.md)
''')

    support=[]
    for l in (16,24,64,128):
        for d in ("C0","C2"):
            v=[x for x in coverage if int(x["prefix_len"])==l and d==x["decoder"]]
            support.append([d,l]+[sum(int(a[k]) for a in v) for k in
                 ("active_observations","distinct_prefixes","same_prefix_multiple_rows","same_prefix_distinct_suffixes",
                  "same_prefix_at_least_three_distinct_suffixes","instrumented_resumptions")])
    s_table=table(("模式","已生成位置","活跃观察","不同前缀","重复前缀","≥2 个不同后缀","≥3 个不同后缀","实录从该状态恢复"),
                  support)
    put("prefix_trace_audit",f'''
# 历史 Prefix 级证据审计

**主要门缺失。** 归档提供可识别的少量受控续写，但无法对固定实测 GPU active-time 重放闭环策略。

- **P46/P55。** 按 sample ID、原 padding token 序列、seed、权重和 Crystal Group 精确对齐 {c["P46_trace_n"]} 条。{c["P46_state_64_live"]} 条在第 64 个已生成位置后仍可定位活动状态。每个历史请求只走一个候选，少量碰巧相同的前缀在条件、seed、decoder、权重及组内查找。P46 的 batch RNG 被统一消耗，不能把共同字串行当成重复回放器，或把 C0/C2 的共享 token 当成相同可用动作。
- **P39。** 128 个已记录并校验 SHA 的真实 C2 EOS 边界前缀，两个天然抽样（B1）各有独立派生 sampling stream。共 256 条自然后缀、{c["P39_distinct_native_suffixes"]} 个前缀观察到不同后缀；没有第三抽。B2 STOP/CONTINUE 用同前缀但有干预，B0/B3 各自从根生成，合计 1,024 条四臂记录。没有 P39 C0 对照或通用于任意 Prefix 的补样。
- **P38。** 核对 {c["P38_forced_prefixes"]} 个前缀、{c["P38_observations"]} 条实录强制首动作。F0/F1/F2 分别 {c["P38_role_totals"]["F0"]}/{c["P38_role_totals"]["F1"]}/{c["P38_role_totals"]["F2"]}。重复是在指定首 token 条件下的动作结果，不是自然继续。部分日志有同位 logits 和代价，GPU 计时仍以 checkpoint batch 为单位。可作为受控动作旧证据，禁止混入 P39 自然续写。
- **P28/P30/P31/P32/P33/P34/P57。** P28 的固定池及 FUDGE 只观察部署的分类策略，P30 的逐步合法性不能提供替代轨迹。P31 提供已有池和选择，P32 的束 trace 是搜索假设，GRPO/MAP-Elites 的采样策略不同。P33 的 proposal/target 和验收 trace 不等于多个实际重构后缀。P57-B 的日志只有单一完成路径、检索事件和隔离计时。各文件与缺失范围留在目录清单。

不同训练 seed 的计数各算后相加。下表的重复和分歧是字串支持上界，并非已经存在的 Prefix 继续构造能力。

{s_table}

[匹配来源](../manifests/support_file_inventory.json) · [逐 Seed 覆盖](../data/p46_exact_prefix_coverage.csv) · [P38 动作账本](../data/p38_forced_action_support.json) · [P39 frozen manifest](../../P39_eos_boundary_branching/runs/pilot_v1_s42/prefix_manifest.json)
''')

    put("prefix_cost_coverage",f'''
# 关键字段覆盖与缺失

| 数据 | 请求/实际前缀 | 已有重构 | 合理/唯一状态 | 同一前缀多次自然后缀 | 候选 worker CPU | 候选级完整 GPU active、prefill/suffix/cache、matcher |
| --- | --- | --- | --- | --- | --- | --- |
| P46/P55 | {c["P46_trace_n"]} 请求，64 位活动 {c["P46_state_64_live"]} | {c["P46_reconstructed"]} | 冻结合格 {c["P46_eligible"]}，代表 {c["P46_unique_flags"]} | 只有碰巧相同的不同请求，实际分支记录 0 | {c["P46_worker_cpu_records"]} | 0 |
| P39 B1 | {c["P39_native_draws"]} 候选，{c["P39_resume_prefix_n"]} 个父前缀 | {c["P39_native_reconstructed"]} | {c["P39_native_reasonable"]} 合理，{c["P39_native_class_n"]} 类 | 128 个恰好两次，0 个三次及以上 | {c["P39_native_worker_cpu_records"]} | 0 |
| P38 实录干预 | {c["P38_observations"]} 支，{c["P38_forced_prefixes"]} 前缀 | 已存逐条 | 可读旧报告与源记录 | 自然重复未观察到 | 见逐条记录 | 0 |

- P46 原始熵和 C2 压力来自 P55 的既有精确模型追踪计算，仅回收当下及以前段。P55 `positions` 在取下一 token 之前，故以 position=64 的状态观察已生成 64 token，不把由实际下一 token 决定的 role 列输入模型。若轨迹先终止，特征另记终止和最后一个实际步骤的 pre-action 状态。
- P39 归档有已执行决策位置的 parser、合法域大小、EOS 概率、过滤后的 C2 候选分布。没有原始全词表熵或去除质量，只保留可直接算的过滤后熵。Prefix 真实快照身份包含 parser 状态散列，原 GPU cache 只能从源码和 receipt 验证演算，未持久化可复活的原 cache 状态。
- 重复率、累计合理与唯一反馈在线日志缺失，诊断只按回放当时已付费候选重建。沉没的生成、未生成 continuation、未匹配候选三类分开。主门没有可分解的逐候选 GPU active 成本，GPU/联合预算的主要比较皆 NA。

[缺失值与来源](../data/observed_trace_manifest.jsonl.gz) · [资源分项](P58_pipeline_cost_attribution.md) · [主终点记录](../data/main_comparisons.csv)
''')
    put("generation_trace_manifest",f'''
# 可追溯的历史轨迹清单

[规范化 JSONL.gz](../data/observed_trace_manifest.jsonl.gz) 共 **4,024** 条，P46/P55 3,000，P39 四臂 1,024。原始 token 与候选唯一 ID、参考组/父组、训练 seed、权重、模式、前缀 SHA、已知 parser、成本粒度、失败和结构关联分开列。末端结果与决策输入放在同一物证文件以便复核，回放 `Candidate` 与 `Outcome` 的接口将二者拆开，策略只读取前者和完成后的反馈。

P46 结构存在于每 seed/M3/模式的 `reconstruction/endpoint`，可从原 outcomes 文件的 `evidence_dir` 复核。原 `matching.json` 为成对结构图与训练外资格。几何距离只覆盖历史代表，截断重算后新增代表如不在矩阵中明确缺失并报告 `geometry_n`。P39 从 per-endpoint CSV 读取同一冻结 StructureMatcher 类，独立配对复核了合理 B1 候选中 **{matching["same_composition_pairs"]}** 个同组成配对、**{matching["direct_matches"]}** 对直接互配，历史类相等关系 **0** 处差异。重放使用已完成结构的类反馈，在 B1 观察域里等价于只匹配已经可见的候选。未读取新结构或生成任何新后缀。

[全部输入和直接匹配的 SHA256](../manifests/inputs_and_feedback_sha256.csv) · [匹配复核](../data/matcher_feedback_audit.json) · [冻结划分](../data/splits.json) · [预测器系数](../data/predictors.json)
''')

    m=[]
    for d in ("C0","C2"):
        a=p["P46"][d]["simple"]["test"]; b=p["P46"][d]["rich"]["test"]
        z=sensitivity[d]["test_prediction"]
        m.append(("P46",d,a["n"],a["n"]-a["success"],num(a["auc"],3),num(b["auc"],3),
                  num(z["rich"]["purged"]["auc"],3),sensitivity[d]["excluded_train_n"]))
    a=p["P39"]["conditional_suffix_positions"]["simple"]["test"]
    b=p["P39"]["conditional_suffix_positions"]["rich"]["test"]
    m.append(("P39 B1","C2",a["n"],a["n"]-a["success"],num(a["auc"],3),num(b["auc"],3),"NA","NA"))
    put("prefix_utility_prediction",f'''
# 可见状态能预测什么

{table(("样本","模式","测试请求","不合理","简版 AUC","扩展 AUC","去重敏感度扩展 AUC","剔除训练行"),m)}

【已直接核查】P46 使用 30/10/10 个参考 Crystal Group，分组在三 seed 和两个模式间固定。测试 300 条/解码，属性目标一致。验证用于单列评估，没有从留出组挑阈值。虽然参考组互斥，有少量不同参考组的生成端点碰巧相同。事后补充敏感度按相同 token 轨迹、64 位同前缀或冻结 matcher 证据从 train 剔除重合行，不移动任何验证/测试样本，不使用末端信息预测。跨 cell 的非同序列三维同构无法完整核查。

P39 没有 Crystal Group 标签，替代为冻结任务内的原父请求组，测试 27 个组／54 条真实 B1 候选。两次同前缀抽样留同一侧。少量不合理例限制 AUC 稳定性。丰富输入反映概率和语法状态，目标为单次合理终点事件。它不直接预测新增唯一性的边际回报，不能把 AUC 变化解释成预算收益。

[预测器](../data/predictors.json) · [原始与成本误差](../data/prediction_metrics.json) · [交叉重复剔除和压力消融](../data/split_overlap_sensitivity.json) · [实际回放](P58_budget_policy_comparison.md)
''')
    f=feedback["P39:B1:all_prefix_descriptive"]["transition_counts"]
    fs=feedback["P39:B1:C2"]["transition_counts"]
    pressure=table(("解码","剔除重合后不含显式压力 AUC","剔除重合后丰富 AUC"),
        [(d,num(sensitivity[d]["test_prediction"]["without_c2_pressure"]["purged"]["auc"],3),
            num(sensitivity[d]["test_prediction"]["rich"]["purged"]["auc"],3)) for d in ("C0","C2")])
    put("risk_prediction_analysis",f'''
# 风险、重复与饱和

- 【已直接核查】P39 的 128 个真实 EOS 前缀中，按同前缀两抽后新增合理唯一数计，0/1/2 个类别分别为 **9/50/69** 个。观察到异质的两抽结果。每个前缀只有两次，无法分离单次随机波动与该前缀的稳定收益差异。
- 【已直接核查】B1 首抽产生新合理结构后，第二抽在同前缀再增一类为 **{f["new:adds_next"]}/{f["new:observed_next"]}**。首抽不合理后为 **{f["not_reasonable:adds_next"]}/{f["not_reasonable:observed_next"]}**。留出对应 **{fs["new:adds_next"]}/{fs["new:observed_next"]}** 和 **{fs["not_reasonable:adds_next"]}/{fs["not_reasonable:observed_next"]}**。相对其他前缀互斥和批次代价的全局反馈仍由回放单列。
- 【由数据推断】首抽失败是本选定 EOS 边界下的风险信号。该分层失败数极少，又缺第三次自然结果，因此无法判定连续重复/失败时是否饱和、何时应退出，或困难前缀的罕见新颖回报。
- 【由数据推断】P46 的单位是同条件参考组预生成队列，转移日志可检验“下一个队列候选”，不能建立同一状态的因果倍数。扩展特征同时加入可见统计与 C2 压力。下表在相同 CPU 预测器、去重训练集和测试行下列去压力敏感度。差别为预测效果，不能归因 C2 活跃度为调度增益原因。

{pressure}

[转移账本](../data/feedback_transitions.json) · [固定种子的重叠敏感度](../data/split_overlap_sensitivity.json)
''')

    pools=[
        ("P46 C0 CPU","P46_heldout_fixed_cpu_queue","C0","cpu_worker_service_s"),
        ("P46 C2 CPU","P46_heldout_fixed_cpu_queue","C2","cpu_worker_service_s"),
        ("P39 C2 后缀位置","P39_heldout_native_draws","C2","conditional_suffix_positions"),
        ("P39 C2 CPU","P39_heldout_native_draws","C2","cpu_worker_service_s"),
    ]
    at=lambda ds,d,cost:[x for x in r if (x["dataset"],x["decoder"],x["cost"])==(ds,d,cost)]
    ts=[]
    cost50=[]
    for label,ds,d,cost in pools:
        v=at(ds,d,cost)
        for q in (.10,.25,.50,.75,1.0):
            rr=[x for x in v if x["budget_fraction"]==q]
            points=[sum((x.get("unique") if pol!="B8" else x.get("upper_bound")) for x in rr if x["policy"]==pol)
                    for pol in policies]
            ts.append((label,f"{q:.0%}",*points))
        for pol in ("B3","B4","B5","B6"):
            w=[x for x in v if x["policy"]==pol and x["budget_fraction"]==.5]
            use=sum(x["spent"] for x in w)/sum(x["budget"] for x in w)
            cost50.append((label,pol,f"{use:.1%}",sum(x["reconstructed"] for x in w),sum(x["novel"] for x in w),
                           sum(x["duplicates"] for x in w),sum(x["geometry_n"] for x in w),sum(x["proxy_n"] for x in w),
                           sum(x["deferred_candidates"] for x in w),sum(x["archived_unprocessed_optimistic_bound"] for x in w)))
    curve=table(("历史支持","预算",*policies),ts)
    put("budget_quality_curves",f'''
# Anytime 预算曲线

两类诊断的合理唯一端点数。P46 汇总为各训练 seed 独立去重后求和，P39 仅 Seed42。P46 的 C0/C2 各有 300 个留出请求，P39 是 54 条 B1 留出候选。分母为各自这批历史候选的实际 CPU 服务量，或 54 个候选的新增后缀位置和（以父前缀已可用为前提）。B8 是忽略重复及先后顺序的合理候选上界，禁止作为回放曲线或部署产出。

{curve}

[全部预算表与各臂指标](P58_budget_replay_statistics.csv) · [包含实际意外和候选 ID 的回执](../data/replays.json)
''')
    put("anytime_generation_analysis",f'''
# 有限历史池的 Anytime 行为

【已直接核查】实际有限队列的已完成集合随预算逐步增长，B2 的固定每组配额可使局部预算闲置。P46 三 Seed C2 简单排序在 10/25/50/75/100% CPU 预算取得 49/111/185/239/286 个合理唯一结构，B5 相应 31/109/185/239/286。最大池处自然饱和。边际增量差异依预算点和代价单位变化，不提供通用退出阈值。P39 在后缀位置下 B5 相对简单排序的正点估计也随预算变化，50% 对较强、含 EOS 概率的 B4 落后。

{table(("范围","策略","50%预算使用","完成重构","训练外唯一","重复","几何分母","代理分母","未完成候选","池内新增乐观上界"),cost50)}

最后一栏把归档未完成的合格候选全部算作可能新增，因此忽略重复及进一步预算约束。未生成过的 continuation 的候选质量与收益上限未核查。固定池内终点、失败、重复、绝对代理误差、几何值及支持分母见全量表。日志时钟无法换算 P58 的端到端分钟或 GPU·h，任何离线曲线均不给新 GPU 实测吞吐。 [预算曲线](P58_budget_quality_curves.md) · [全指标](P58_budget_replay_statistics.csv)
''')

    aggregate_t=table(("模式","比较","B5/B6","对照","差","相对","条件95%区间"),
             [(a["decoder"],a["comparison"],a["left"],a["right"],f'{a["difference"]:+}',f'{a["relative"]:+.1%}',
                     a["ci95_conditional"]) for a in aggregate])
    m39=[q for q in stat if q["dataset"].startswith("P39") and q["metric"]=="unique"]
    t39=table(("P39代价","比较","合理唯一差","条件95%区间"),
              [(q["cost"],q["comparison"],q["point"],q["ci95_conditional"]) for q in m39])
    put("budget_policy_comparison",f'''
# 50% 预算的策略对照

P46 只测重构队列先做谁，三训练 Seed 各自结构去重后合计。下表按源组在 seed 间同步重抽，条件于已经执行的历史选择。历史 P56 已存 144 行在同一个文件中清楚标识，不和留出结果合并。

{aggregate_t}

P39 测在同一真实 Prefix 上有限的两抽及优先问题。B4 为在 P39 自身训练组重新拟合的扩展特征静态对照，包含当下 EOS 概率。它不是 P56 原模型。条件后缀位置预算下 B3/B4/B5/B6 为 **11/23/12/12**，历史 CPU worker budget 则为 **32/32/26/26**。到 100% 宽预算，四者都得到同一固定池的 42 类。低预算下的单位 GPU 产出缺数据，所有这些置信区间均不能用于 GPU 放行。

{t39}

【由数据推断】C2 下复杂反馈没有在两个成本口径及两份数据一致胜过简单成本排序。C0 下某些 CPU 结果优于相同诊断 B3，但 FIFO 在 50% 仍有 96 对 B5 的 74。P46 C2 B5/B3 当前穷尽范围为 **185/185**，个别 seed 或较大预算的 +1 无法支持稳定收益。两种解码模式未发现可确认的在线最优策略。 [全策略逐 Seed](P58_budget_replay_statistics.csv) · [统计](../data/group_bootstrap_diagnostics.csv) · [三 Seed 合并诊断](../data/paired_p46_aggregates.json)
''')
    put("historical_replay",f'''
# 历史轨迹回放执行记录

【已直接核查】在 compute-2 既有 Python {cpu["python"]} 环境，CUDA 设备可见变量为空。最终计量脚本 {cpu["seconds"]:.2f} 秒，另外执行了直接匹配、留出重合剔除敏感度及分组统计。GPU 占用 **0 GPU·h**。首个技术尝试在 Python 没有 `hashlib.file_digest` 处停止，修正为分块 SHA。第二个到输出时遇 NumPy 整数 JSON 类型，转换本地统计计数为 Python 整数后重跑。协议、历史物证和统计阈值保留。技术异常日志保存在同目录。

**执行的回放。** 已重算 P56 归档 144 个预算/政策格子。执行 P46 6×40 个留出条件队列格子和 P39 2×40 个有限自然续写口径格子，共 320 个本地诊断策略/上界格子。实际消费只从归档中按顺序揭示候选，成功、失败、重复、超支和剩余可观察候选保留。诊断脚本从不调用 MatterGPT，结构匹配补验只在已存端点执行。P39 不开展 C0 伪配对。回放工程测试覆盖未来记录变化不改初期调度、费用截断、重复反馈、累积预算和固定已记录样本。

**统计。** 预设三比较 B5−B3、B6−B3、B5−B4。对保留端点按共同组成对重抽 2,000 次，重新计算合理、去重、训练外和几何。诊断区间条件于固定观测池和回放选择，重复抽中同一实体不会制造额外结构。不自动把它解释为跨随机种子重复试验或重新调度的采样分布。主 GPU 比较因日志不支持，没有效应、区间或可用 Holm 校正 p 值。

[计算入口](../src/run.py) · [工程复核](../logs/feedback_verification.log) · [主比较状态](../data/main_comparisons.csv)
''')

    put("decision",'''
# P58 决策

**STOP。历史日志不支持固定实测 GPU 预算的 Prefix 闭环回放，不放行 P59。**

| 问题 | 结论与证据 |
| --- | --- |
| 1–2. P56 做了什么 | 【已直接核查】固定候选池的 CPU 服务排序和单次 64 Token 后缀槽位模拟，未执行真实 Prefix 级闭环 GPU 分配。 |
| 3. 数据是否够 | 【已直接核查】3,000 条 P46 请求一条路径，P39 128 个真实共同前缀、各两个天然后缀，P38 是强制动作。逐候选实测 GPU active 成本为 0 条。 |
| 4–6. 收益异质、预测、饱和 | 【已直接核查】两抽局部产出异质，早期状态可预测部分单次合理性。 【由数据推断】缺少更多后缀与跨前缀真实反馈，可靠边际收益与连续重复/失败后的饱和均未核查。 |
| 7–8. 复杂能否胜简单 | 【已直接核查】P56 的 C2 +1，区间 [−14,+18]。新 C2 固定 CPU 队列 B5/B3 185/185，P39 在两种费用口径的方向不同。没有稳定强基线优势。 |
| 9–11. GPU、CPU 和联合 | 【已直接核查】CPU 固定池队列可回放。真实 GPU 调度的动作和费用不可识别。联合门未开始。 |
| 12–13. Anytime 和固定预算 | 【由数据推断】归档中观察到累积饱和和预算敏感性，无法证明在固定 GPU 活跃时间下增加合理唯一产出。 |
| 14–16. 训练外、几何、代理 | 【已直接核查】分别报告实际支持分母和诊断值。无统一有益 GPU 策略可验证这些护栏。训练外来自冻结 matcher。形成能是历史代理。 |
| 17. C0 与 C2 | 【已直接核查】固定 CPU 队列的排名随解码模式变，P39 仅 C2。 【由数据推断】真实最优策略无法核查。 |
| 18. 是否重复 | 【已直接核查】固定池选择与 P28/P31/P56 已有，和 P32/P34 的搜索机制有清晰边界。P56 已写过继续价值设计。 |
| 19–20. 独立创新与 P59 | 【由数据推断】现有材料只支持结构化生成的算法适配及评估合同。新闭环效应未识别，第二核心点缺证据，P59 不放行。 |

缺逐候选 GPU active-time 与真实多动作轨迹属于不可估计，即使较弱的后缀位置代理某一预算点为正也不放行。C0/C2 的历史判定与标准 K=2 的证据范围不重判。 [预算政策对比](P58_budget_policy_comparison.md) · [覆盖](P58_prefix_cost_coverage.md) · [文献边界](P58_novelty_audit.md)
''')

    summary=[
       ("P56 identity","144/144 replay metrics recomputed","cpu service only","PASS"),
       ("P46/P55 joins","3000/3000","one historical path per request","PASS"),
       ("P39 natural branches","256 in 128 prefixes","only two native draws","PASS_LIMITED"),
       ("P39 direct matcher","127 same-composition pairs, 46 matches, 0 mismatches","native B1 only","PASS"),
       ("Candidate active GPU time","0 metered candidates","not identified","STOP"),
       ("CPU fixed candidates C2 B5 vs B3","185 vs 185","50% CPU budget","DESCRIPTIVE"),
       ("P39 native C2 B5 vs B3","12 vs 11","50% suffix positions conditional on cached prefix","DESCRIPTIVE"),
       ("P39 native C2 B5 vs B3","26 vs 32","50% worker CPU service","DESCRIPTIVE"),
       ("Formal P58 decision","STOP","no P59/any GPU run, no generation","STOP"),
    ]
    with (H/"reports/P58_experiment_summary.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("component","result","scope","status"));w.writerows(summary)
    entries=[v.name for v in sorted((H/"reports").glob("P58_*"))]
    (H/"README.md").write_text(f'''
# P58 · 面向结构化生成的自适应计算分配

**STOP，P59 未放行。** compute-2 CPU 离线实验完成，**0 GPU·h**。历史能够支持固定生成池的 CPU 排队及 128 个 C2 Prefix 的两抽诊断。逐候选 GPU active-time 无记录，无法识别固定 GPU 时间下的闭环收益。

P56 的归档表全部核对。半数 CPU 重构预算下复杂排序比 FIFO 多 288 个，但相对简单排序只有 +1，旧 95% CI [−14,+18]。本轮留出 P46 C2 CPU 诊断 B5/B3 为 185/185。P39 按后缀位置计费 12/11，bootstrap 条件区间 [−3,+4] 个，按 CPU 重构服务计费 26/32。两者都不能外推 GPU 效率。

【已直接核查】{len(entries)} 项交付、4,024 条可追溯记录、320 个 CPU 诊断格子、P56 144 个复核格子。新数据、现有结构匹配测试、异常日志及 SHA 归档本目录。[结论](reports/P58_decision.md) · [固定预算主终点状态](data/main_comparisons.csv) · [输入 SHA256](manifests/inputs_and_feedback_sha256.csv) · [输出 SHA256](SHA256SUMS)

## 交付文件

'''.lstrip()+"\n".join(f"- [{p}](reports/{p})" for p in entries)+"\n")
    assert len(entries)==24, entries
    print(f"Rendered {len(entries)} reports")


if __name__=="__main__":
    main()
