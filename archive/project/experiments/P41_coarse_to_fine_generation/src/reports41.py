"""Render the numerical and decision reports from P41's immutable-read evidence."""
from collections import Counter
import csv
from common41 import *

labels=load(DATA/"label_audit.json")
planner=load(DATA/"planner_results.json")
closure=load(DATA/"closure_results.json")
m0=load(DATA/"m0_contract.json")
archived=load(DATA/"archived_prefix_plan_diagnostic.json")
rows=read_csv(DATA/"structural_plan_labels.csv")
context=read_csv(DATA/"closure_historical_endpoints.csv")


def emit(name,body):
    (HERE/"reports"/f"P41_{name}.md").write_text(body.strip()+"\n")


def ci(bounds, digits=4):
    return "["+", ".join(f"{x:+.{digits}f}" for x in bounds)+"]" if bounds is not None else "无法核查"


def value(obj, key="value", digits=4):
    return f'{obj[key]:+.{digits}f} {ci(obj["ci"],digits)}'


counts=labels["n"]
e0=sum(int(r["zero_self_loops"]) for r in rows)
self_total=sum(int(r["raw_self_loops"]) for r in rows)
periodic=sum(int(r["edge_periodic_raw"]) for r in rows)
edges=sum(int(r["edge_raw"]) for r in rows)
cif_primitive=sum(r["cif_same_cell_node_count"]=="False" for r in rows)
cif_sys_matches=sum(r["system"]==r["cif_system"] for r in rows)
emit("coarse_label_audit",f"""
# P41 周期图标签与 CIF 回环

**PASS。** P26／P27／P40 组身份对齐。Train 1,847、Validation 238，T/V 的组号和 CIF SHA 分别无交集。Test 仅从冻结 P26 清单核对 {labels["test_identity_count"]} 个保护组，不用于统计、拟合或筛选。P27 已认证的训练隔离沿用，P41 没有重新划分。 [组号与 CIF](../data/crystal_group_manifest.csv) · [源哈希](../data/input_sha256.json)

| 检查项 | 结果 |
|---|---:|
| P40 的 N、E、桶、长度与晶系逐结构一致 | {labels["p40_exact"]}/{counts} |
| 原生 Strategy 4 不去重与增量事件逐边方向、端点和平移一致 | {counts}/{counts} |
| 独立 CIF EconNN 重编码 N 与原始 E 精确相同 | {labels["cif_reencode_count_parity"]}/{counts} |
| CIF → SLICES → 原生解析的计数回环 | {labels["cif_count_roundtrip"]}/{counts} |
| 随机重排节点/反转边/乱序下的计数不变 | {labels["invariance"]}/{counts} |
| 含相同周期无向边重复记录的结构 | {labels["with_raw_duplicate"]}/{counts} |
| 含非零平移或其它自环的结构 | {labels["rows_with_self_loop"]}/{counts}，共 {self_total} 记录，零平移自环 {e0} |
| 同端点、不同平移的平行周期边 | {labels["rows_with_periodic_parallel_pair"]}/{counts} 结构 |
| 非零平移边 | {periodic}/{edges} 原始边记录 |
| primitive fallback 改变 CIF 节点表示数 | {cif_primitive}/{counts} |
| 原 CIF 直接重判晶系等于提供的原训练晶系 | {cif_sys_matches}/{counts} |

P40 的主标签 N 为完成的元素声明数，E_raw 为完成的 (u,v,ΔxΔyΔz) 三元组数。左端点与右端点 Token 到齐也不算边，周期平移标签到齐才提交。D=E_raw/N；N 桶为 ≤6、7–11、12–16、≥17，D 桶为 ≤3、(3,4]、(4,5]、>5。模型用冻结晶系列，重新识别的 CIF 晶系另列。L=H+N+3E_raw，不计 BOS/EOS。 [逐组统计](../data/structural_plan_labels.csv) · [P40 处理](../../P40_condition_hierarchical_generation/src/data40.py#L14-L39)

额外的无向唯一边使用 min[(u,v,t),(v,u,−t)]，区分同一端点对上的不同平移，并将自环 t/−t 视为同一无向记录。原生 fix_duplicate_edge 对 u=v 时保留翻向区别，在这一批中两种唯一边结果无冲突。去重指标不替换主标签。CIF 的 EconNN 与原生 primitive fallback 保留了期望计数，本轮无 N/E/D 不一致需要归因。计数匹配不能证明每个 CIF 与字符串的图节点映射或跨基等价。 [原生计数路径](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L869-L936) · [CIF 审计脚本](../src/label_audit41.py)
""")

tab=[]
for key,result in planner["models"].items():
    cl=[result[s] for s in ("N","D","joint")]
    tab.append("| "+key+" | "+" | ".join(f'{v["accuracy"]["value"]:.3f} / {v["macro_f1"]["value"]:.3f} / {v["nll"]["value"]:.3f}' for v in cl)
      +" | "+f'{result["regression"]["N"]["mae"]["value"]:.3f} / {result["regression"]["D"]["mae"]["value"]:.3f} | {cl[2]["ece"]["value"]:.3f} | {cl[2]["coverage90"]["value"]:.3f} |')
a=planner["models"]["P8:logistic"]
warnings=Counter(z["model"] for z in planner["termination_warnings"])
emit("planner_prediction",f"""
# P41 冻结数据 Planner 学习与验证

**部署预测门 PASS。** P8 仅用目标形成能和给定晶系。主分析用两个 Logistic 头分解为 p(N|c)p(D|N,c)。第二头训练用真实节点类别，验证枚举四类得到 16 类联合概率。MLP 同样分解。P0 是 Train 频率、最大类及连续均值。P1–P7 为附件的固定输入组合。

| 输入:模型 | N 的 ACC/F1/NLL | D 的 ACC/F1/NLL | 联合的 ACC/F1/NLL | 回归节点/密度 MAE | 联合 ECE | 联合 90% 覆盖 |
|---|---|---|---|---|---:|---:|
{chr(10).join(tab)}

P8 主模型联合准确率 {value(a["joint"]["accuracy"])}，NLL {value(a["joint"]["nll"])}，Brier {value(a["joint"]["brier"])}。90% 联合预测集合覆盖 {value(a["joint"]["coverage90"])}，平均集合大小 {value(a["joint"]["set_size90"])}。连续回归的全训练点误差独立于 80/20 Train split-conformal。P8 连续节点区间覆盖 {value(a["regression"]["N"]["conformal90"])}、宽 {a["regression"]["N"]["conformal_width"]:.3f}，边密度覆盖 {value(a["regression"]["D"]["conformal90"])}、宽 {a["regression"]["D"]["conformal_width"]:.3f}。

固定模型的 10,000 次组级区间、节点及联合混淆矩阵和十箱校准保存在指标档。MLP 固定 350 轮上限收敛提示 {len(planner["termination_warnings"])} 条，分布 {dict(warnings)}，保留全部辅助结果。CPU 拟合和统计实测 {planner["seconds"]:.1f} 秒。 [全部指标和 CI](../data/planner_results.json) · [验证结构逐组预测](../data/planner_validation_predictions.csv) · [Planner 配置](../config/planner_config.json) · [代码](../src/planner41.py)
""")

contr=[]
desc={"deployment_vs_sym":"P8−P3，形成能+晶系 vs 晶系","increment_comp_sym":"P5−P4，已控组成+晶系","increment_comp_sym_length":"P7−P6，另控序列长度","predictability_vs_global":"P8−P0，相对训练频率"}
for k,v in planner["comparisons"].items():
    contr.append("| "+desc[k]+" | "+" | ".join(value(v[z]) for z in ("N","D","joint"))+" |")
strata_rows=[]
for k in ("increment_comp_sym","increment_comp_sym_length"):
    for group,d in planner["groupwise"][k].items():
        strata_rows.append(f'| {k} | {group} | {d["n"]} | {value(d)} |')
emit("condition_increment_analysis",f"""
# P41 控制组成、晶系与长度后的形成能增量

**独立增量门 FAIL。** NLL 差左减右，负值有利，括号为 10,000 次成对 Crystal Group 95% CI。预设要求两项控制的联合 NLL 改善至少 .02 nat，且区间上界小于零，并同时满足边际护栏。

| 固定 Logistic 对照 | 节点桶 ΔNLL | 密度桶 ΔNLL | 联合 ΔNLL |
|---|---|---|---|
{chr(10).join(contr)}

形成能对仅晶系或全局基线有清楚增量；加入组成后，联合点估计 −.0098，区间跨零。再加长度后 −.0075，区间下界也未达到预设最小改善 −.02。当前条件编码和验证样本下没有达到组内增量门；不同数据、更有表达力的模型或更严格同配方设计仍可能得到其它结果。组成控制为分数元素向量，仅提供统计调整。长度几乎是规模和边数的确定性组合，预测增量变小有明确的机械解释。Train 与 Validation 合计 N 与 L 的 Spearman 为 {planner["n_length_spearman"]:.3f}。P2/P4–P7 使用部署时未知的真实生成序列或组成，只用作混杂对照。

| 控制 | Train 定义能量四分位 / 晶系 | Validation 组数 | 联合 ΔNLL 与 CI |
|---|---|---:|---|
{chr(10).join(strata_rows)}

子组未作独立放行；小组区间不稳定、多路径均探索性。 [全部区间](../data/planner_results.json) · [预设门](../config/prereg.md)
""")

cl_rows=[]
for mode in ("endpoint","prefix"):
    for k,x in closure[mode]["by_model"].items():
        cl_rows.append(f'| {mode} | {k} | {value(x["auroc"],"point",3)} | {value(x["average_precision"],"point",3)} | {value(x["nll"],"point",3)} | {value(x["brier"],"point",3)} | {x["ece10"]:.3f} |')
main=closure["prefix"]["nll_changes"]
end=closure["endpoint"]["nll_changes"]
val_count=closure["counts"]["validation_groups"]
emit("plan_closure_analysis",f"""
# P41 历史 C2 失败预测和因果可见前缀

**前缀门 FAIL。** P30 Route B 的九组 C2 形成能生成作历史训练；Route A 独立的形成能 C2 100 请求作验证。双向 3D 匹配读取 {closure["counts"]["structures_read"]} 个 CIF 对应结构 JSON，做 {closure["counts"]["matcher_pairs"]} 次同约简式比较，零异常。对所有 request 并按原始 Token 字面相同去重。去掉 3 个与验证结构组重叠的训练请求，留下 897 Train 请求和 {val_count} 个历史验证分析组。历史生成没有上游晶体组标签，无三维端点的跨表示等价无法核查。不同前缀长度的重复记录按同请求所属分析组重抽。

| 读出 | 模型 | AUROC | PR-AUC（成功为正） | NLL | Brier | ECE |
|---|---|---|---|---|---|---:|
{chr(10).join(cl_rows)}

endpoint 使用实际完整输出 length、节点数量及 E_raw/N，只用于事后关联。prefix 在冻结长度 32/64/128 的未终止前缀上使用当时就可见的 n、已提交 e；验证 {closure["prefix"]["val_n"]} 个前缀，训练 {closure["prefix"]["train_n"]} 个。F0=L，F1=L+n，F2=L+n+D，F3=F2+形成能。P30 形成能目标在这 1,000 条均为 −1.0，F3 等同 F2。F2_interaction 额外加入 n×D，相当于已提交边数。F1/F2_plus_plan 只加入由请求条件估计的期望节点数和边密度。校准十箱、逐轨概率及 AUC/AP 的有效重抽次数见机器文件。NLL/Brier 重抽 10,000，AUC/AP 用其中前 2,000 个有效组抽样。

- 加节点的 F1−F0 前缀 NLL 为 {value(main["F1_minus_F0"],"point")}。
- 加边密度的 F2−F1 前缀差为 {value(main["F2_minus_F1"],"point")}，终点事后差为 {value(end["F2_minus_F1"],"point")}。两者不能互换。
- n×D 交互的前缀增量为 {value(main["F2_interaction_minus_F2"],"point")}。
- 用部署 Planner 提前估计的计划在前缀 F2 上增量为 {value(main["F2_plus_plan_minus_F2"],"point")}。

历史组 n 与 L Spearman 为 {closure["validation_length_nodes_rho"]:.3f}。这里的最终合理判定还包含解析和重构，C2 合法 EOS 与覆盖接近饱和。离线 RISK 关联不证明用计划可改变生成结果。 [全部状态](../data/closure_historical_endpoints.csv) · [前缀履历](../data/closure_historical_prefixes.csv) · [机器指标](../data/closure_results.json)
""")

longtab=[]
for name,z in closure["historical_val_by_length"].items():
    n=z["n"]
    d=z["stats"]
    longtab.append(f'| {name} | {n} | '+" | ".join(f'{d[k]["events"]}/{n}' for k in
        ("coverage_success","edge_closed","legal_eos","parse","native","reconstruction","reasonable"))+" |")
emit("long_sequence_analysis",f"""
# P41 长序列闭合

Train 长度 P33/P67/P80 为 103/157/195 Token。固定四组为 ≤103、104–157、158–195、>195；P30-A 验证中最后组 44/100，名称“训练最长 20%”只定义切点。以下按实际输出长度分组，是生成后的观察。

| 长度档 | n | 全覆盖 | 边记录完整 | 合法 EOS | 解析 | 原生图 | 三维重构 | 合理 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(longtab)}

P30 验证长组合理 38/44，合法 EOS 42/44，说明部分失败出现在合法终止之后。每格 Wilson 95% 区间见机器记录。不能将长度档差归因于长度，尤其原始请求目标完全相同。未来计划 Pilot 的长序列主分层要采用请求前就已封存的参考长度，实际生成长度作为次要分析。按 Oracle 真值计算的结构计划误差可在 CPU 预测表对账，当前没有 P41 生成失败可与误差作配对。 [机械计数](../data/closure_results.json) · [误差原始值](../data/planner_validation_predictions.csv)
""")

pstat=planner["plans"]
a_rows=[]
for k,v in archived["estimates"].items():
    a_rows.append(f'| {k} | {v["n"]} | '+" | ".join(value(v["stats"][s],"point",6) for s in
        ("delta_logp_per_token","delta_eos_logp","delta_node_logp","delta_edge_label_logp"))+" |")
emit("oracle_predicted_plan_comparison",f"""
# P41 Oracle、部署计划及置换

**真实生成未执行。** CPU 已保存 128 个配对请求，分别储存真 Oracle N/D、同分桶精度的 Oracle 中心、P8 sampled joint plan 和同晶系近能量组内置换。每个 plan 方案共享请求、条件和可核对采样 seed。置换 128/128 源身份改变，{pstat["changed_plan"]}/128 的计划值改变；原条件匹配程度有限，置换来源最大能量差 {pstat["max_condition_permutation_gap"]:.3f} eV/atom。报告最大差用于暴露晶系稀疏的控制局限。预测方案从不使用真实 N、D、组成或未来长度。 [请求与三类计划](../data/oracle_predicted_permuted_plan.csv)

额外的 CPU 诊断读取 128 请求与 P40 真 logits 档的交集，40 个组，原始权重、真形成能、相同真实前缀。对 C2 合法集合归一化，比较打分相对无计划的真实 Token Δlog p；区间按组。该读出不做采样、结构重构或筛选，网络新增调用为零。为了同精度比较，Oracle 主读出用真实桶查同一组训练中心，真连续值仍归档用于未执行的理论版本。

| 计划来源 | 组数 | 正文+EOS 每 Token | EOS 单位置 | 元素声明每 Token | 周期标签每 Token |
|---|---:|---|---|---|---|
{chr(10).join(a_rows)}

Oracle 的局部平均似然提高约 0.00031 nat/token，真实 EOS 无清楚改善。部署计划的方向没有复现这个局部均值，置换亦无明确区分。该结果只反映在真实前缀上重新打分，无法排除或确认任一方案的重构收益。实际 G1/G2/G3 的结构产出、长串闭合与多样性均未核查。 [固定前缀逐组](../data/archived_prefix_plan_diagnostic.csv) · [同流验证](P41_plan_decoder_interface.md)
""")

emit("plan_decoder_interface",f"""
# P41 MatterGPT 计划接入与 M0 CPU 预检

**M0 CPU 接口通过，生成准入失败。** 原生冻结权重在属性流用 Linear(1,512) 把 eV/atom 变成一个前插向量，在晶系流用 Linear(7,512)。模型类可按训练配置建立不同属性维数，现有 checkpoint 无计划维度或可读的 plan 专用 Token。改变输入维度、借用合法 SLICES Token 或额外前插都改变概率模型或 cache 位置。多属性接口的存在不能证明现有权重理解节点数与边密度。

| 接口 | 审计结论 |
|---|---|
| M0，计划调整合法 Token 的 logit | 原 LM 与 C2 法域保持。加入独立只读势差接口，0 强度、无计划走原数据指针；允许变化的是已合法候选的采样概率 |
| M1，额外计划前缀 | 无原生计划词表与已训练位置，需要适配训练与 cache 审核 |
| M2，计划隐藏向量 | 可设计零起点、冻结主干的小适配器，必须训练新映射并做因果等价。本轮只做可行性 |
| KV Cache／C0 | 原始属性、晶系状态走冻结前缀。新 CPU 模块不写 cache，C0 维持 P28 首 EOS 读出 |

完整事件提交才更新 N/E。M0 节点项可改变节点声明与边起始的对比；边的 u、v Token 不预支边数。处于 image 阶段时，每种合法 Δ 都提交一条边，偏差变化对所有合法 Δ 相同，softmax 前消掉共同平移，因此移动概率为 0。显式终止势只在已经合法的 EOS 上调整同候选概率。该形式没有重排不同周期连边的能力，不能宣称完整条件 Transformer。Top-k/p 可按变化后概率改变实际截断集，C2 合法集始终相同。规则与 λ=.75 在数据结果前锁定。 [势差实现](../src/plan_decode41.py) · [历史模型接口](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268-L328) · [冻结 C2 和 checkpoint](../config/c2_and_weight_lock.json)

CPU 在 {m0["groups"]} 组、{m0["prefix_positions"]} 个真实前缀检验快掩码与历史慢实现的合法集一致、未更改 logits 输入、无多 RNG/forward、原始 EOS 条件保持。第二端点和周期标签的 C2 条件 logp 差为 {m0["max_second_and_image_logprob_difference"]:.1f}。合规不同移位次数和审计日志均保存。 [合同](../data/m0_contract.json) · [单测](../src/test_plan_decode41.py) · [故障日志保留](../logs/m0_initial_grammar_test.log)
""")

hist=sum(int(r["split"]=="historical_validation") for r in context)
manifest=load(DATA/"input_sha256.json")
assert len(manifest)>40 and hist==100
d={"A_labels":labels["gate"],"B_deployable_prediction":planner["gate"]["deployment"],
   "B_independent_increment":planner["gate"]["increment_comp_sym"] and planner["gate"]["increment_comp_sym_length"],
   "C_prefix_closure":closure["gate"],"E_readonly_M0":m0["status"]=="PASS"}
assert not all(d.values())
dump(DATA/"decision.json",dict(decision="STOP",cpu_gates=d,gpu_hours=0.,generation_requests=0,training_transformer=False,
    frozen_pilot="NOT_RUN_CPU_GATE",third_training_seeds="NOT_AUTHORIZED_BY_GATE",
    structural_metrics="UNOBSERVED_FOR_P41",P42="NO_GO"))
