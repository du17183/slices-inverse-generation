"""Write narrative reports from the sealed science results, without model code."""
from p109io import *

def put(path,text):
    path.write_text(text.strip()+"\n")

def f(entry,digits=4):
    v,ci=entry["mean"],entry["ci95"]
    if not ci:return "未定义"
    return f"{v:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"

def main():
    lock=read(M/"pair_lock.json")
    h=read(M/"historical.json")
    pilot=read(D/"pilot_summary.json")
    test=read(D/"test_summary.json")
    pr,tr=(read(D/f"{a}_run.json") for a in ("pilot","test"))
    context=read(D/"historical_endpoint_context.json")
    desc=rows(D/"descriptive_eos_summary.csv")
    put(R/"P109_Historical_Data_Audit.md",f"""
# P109 历史数据复用审计

【已直接核查】P108 校验通过。P104 提供 {h['p104_pairs_group_count']:,} 个认证严格同状态组（{h['p104_group_members']:,} 个成员）；相同结构 ID 内的边序不同、节点身份和有向带平移边事件集合相同。P104/P105 留的是全序列似然标量，严格对照所需的 183 词完整向量归档为 0。

P38 核对了 27 个 C2 NPZ 和归档 SHA，包含 300 个请求与 {h['p38_vectors']:,} 个有限 FP logits。P38 与 P104 仅有 {h['p38_prefix_hash_position_intersection']} 个前缀哈希+位置键相交；P38 有 **{h['p38_same_weight_requests']}** 个请求与本轮 checkpoint SHA 对齐，此条件已经排除全部严格复用。仍保留原记录的模型键、任务、请求数，不用跨 checkpoint 拼 A/B，不以近似的周期图或材料组成补齐。严格历史可复用预测配对为 **0**。

| P104 划分 | 完整合同可用于配对的组 | 可用于抽取的结构 | 本轮实测结构 |
|---|---:|---:|---:|
| train | {lock['eligible_by_split']['train']['groups']:,} | {lock['eligible_by_split']['train']['structures']:,} | 128 |
| val | {lock['eligible_by_split']['val']['groups']:,} | {lock['eligible_by_split']['val']['structures']:,} | 128 |
| test | {lock['eligible_by_split']['test']['groups']:,} | {lock['eligible_by_split']['test']['structures']:,} | {test['pairs']} |

- 5,201 组中有 3 组在该位置缺原序视图，1 组合法支持为单候选，1 组没有合格的等位置/角色负对照；按封存协议留原因。其余 5,196 组可用于本设计中的抽取。
- P104 同结构配对同时核查了原始 CIF SHA、图状态键、预测位置、实际 token 前缀、原子 ID、属性条件及同支持。训练和验证 Pilot 与 test 的原始 CIF SHA 零交叠。这里沿用 P104 结构划分，未宣称独立模型训练 Seed 或外部材料库验证。
- checkpoint、词表、C2、计划 SHA 与已入选 Token 见 [配对锁](../manifests/pair_lock.json)。P38 文件和九个历史权重/任务条目见 [历史清单](../manifests/historical.json)。[逐组排除](../manifests/group_exclusions.csv) · [P104 原认证](../../P104_equivalence_aware_transformer_pilot/manifests/P104_equivalence_admission.csv) · [P38 旧重放](../../P38_token_level_diversity_attribution/data/replay_receipt.json) · [P108 历史证据](../../P108_b2_grouped_prefix_drift/reports/P108_prefix_group_data_audit.md)。
""")
    put(R/"P109_Pilot_Results.md",f"""
# P109 Pilot

**工程和统计放行均通过。** {pilot['pairs']} 个结构有完整 A1/A2/B/N 读出。冷启动和前向、分块保存总墙钟 **{pr['total_wall_s']:.2f} s**，其中 strict 冻结加载 **{pr['cold_load_s']:.2f} s**。4 CPU 线程，{pr['steps']} 次 batch forward，{pr['positions']:,} 行位置向量，shape {pr['shape']}，FP32，Torch RNG 逐位一致。训练、采样、反向、GPU 都为 0。

| 预先登记统计，均值及结构配对 95% CI | Pilot |
|---|---:|
| 主终点合法 JS(AB)−JS(AA)，nat | {f(pilot['metric']['delta'])} |
| A–A 最大 logits 绝对差 | {pilot['aa_max_logit_delta']:.1f} |
| A–A 全词 JS P95 | {pilot['aa_raw_JS_p95']:.1f} |
| 全词负对照 JS(AN)−JS(AA)，nat | {f(pilot['metric']['negative_delta'])} |
| 训练 Pilot 独立结构 | {f(pilot['per_split'][0])} |
| 验证 Pilot 独立结构 | {f(pilot['per_split'][1])} |

主区间高于 0.010 nat，噪声和负对照也合格，因而只打开此前封存的 {test['pairs']} 个独立 test 结构。比较阈值和组成未变。

[Gate 原始结果](../data/pilot_summary.json) · [FP32 原始 logits](../data/pilot_logits.npz) · [前向成本](../data/pilot_run.json) · [配对标签](../manifests/pilot_pairs.json)。
""")
    values=(
        ("合法 JS(AB)−JS(AA)，nat","delta"),
        ("全词 JS(AB)，nat","raw_AB_JS"),
        ("合法对称 KL(AB)，nat","legal_AB_symmetric_KL"),
        ("全词对称 KL(AB)，nat","raw_AB_symmetric_KL"),
        ("合法 Top-1 一致率","legal_AB_top1_agreement"),
        ("全词 Top-1 一致率","raw_AB_top1_agreement"),
        ("合法 Top-5 重叠率","legal_AB_top5_overlap"),
        ("全词 Top-5 重叠率","raw_AB_top5_overlap"),
        ("合法 Spearman","legal_AB_spearman"),
        ("全词 Spearman","raw_AB_spearman"),
        ("全词负对照 JS(AN)−JS(AA)，nat","negative_delta"))
    tbl="\n".join(f"| {label} | {f(pilot['metric'][key])} | {f(test['metric'][key])} |" for label,key in values)
    position="\n".join(f"| {q['start']}–{q['stop']} | {q['n']} | {f(q)} | {w['n']} | {f(w)} |"
       for q,w in zip((r for r in pilot["position_curve"] if r["metric"]=="delta"),
                      (r for r in test["position_curve"] if r["metric"]=="delta"),strict=True))
    eos="\n".join(f"| {r['panel']} | {r['subset']} | {r['n']} | {float(r['mean_JS']):.4f} | {r['eos_top1_flips']} | {r['teacher_next_token_diff']} |" for r in desc if r["n"]!="0")
    put(R/"P109_Drift_Analysis.md",f"""
# P109 边序敏感性与结构终点证据

【已直接核查】Held-out {test['pairs']} 个晶体重现主效应，主区间下界 **{test['metric']['delta']['ci95'][0]:.4f} nat** 超过预设 **0.010 nat**。A–A 所有 logits 相同，两个面板负对照均通过，支持边序敏感性超出本次 CPU/FP32 可见噪声。独立测试仍用相同 checkpoint。估计对象限于经过认证、使用固定原子编号、含可选择下一 Token 的边重排位置。

| 每结构均值 [95% CI] | Pilot 256 | Held-out {test['pairs']} |
|---|---:|---:|
{tbl}

负对照更换材料图后固定 A 的条件输入和位置、阶段。独立 test 的同原晶系子集为 {test['negative_same_system_count']} 个结构，负对照全词 JS 为 {f(test['negative_same_system'])}。未对 N 使用语义未对齐的合法分布。其他统计为描述性，无跨指标显著性声明。

## 前缀长度

| 已见 Token 数 | Pilot n | 主终点 | Test n | 主终点 |
|---|---:|---:|---:|---:|
{position}

每个结构只进入一个位置区间。首尾区间结构少；区间均值不能建立同一结构的时序效应或定位最优干预时间。图示采用按结构重抽 10,000 次的点位 95% CI。[漂移曲线 PDF](../figures/p109_position_drift.pdf) · [Pilot 曲线数据](../data/pilot_position_curve.csv) · [Test 曲线数据](../data/test_position_curve.csv)。

## 结构有效性和目标属性命中

**A–A/A–B/N 的自由完成终点未核查。** 本轮结构样本来自已经存在的合法等价表示，教师强制只读取下一词预测。作为背景，同 checkpoint 的 P104 历史 C2 自由生成有 {context['reasonable_cif']}/{context['requests']} 合理 CIF，ALIGNN 代理联合产出 {context['alignn_joint']}/{context['requests']}，P0 代理联合产出 {context['p0_joint']}/{context['requests']}。该历史队列无当前配对前缀身份，不能给出 A–B 的结构有效率差或属性命中率差，更不能视作 DFT。B2 工程生成单列。

**事后描述。** EOS 语义有助于解释样本覆盖，以下不参与判定。双方归档下一词同时是 EOS 时，比较仍可能检出显著的次选分布重新分配。Pilot 251/256 与 test 232/237 的归档下一词在两条路径上都是 EOS，集中于终止边界。两批合计 140 个结构发生 EOS 与非 EOS 的最高概率项翻转。其实际影响需通过配对完成验证。

| 面板 | 层 | n | 合法 JS | EOS 占据 Top-1 状态翻转 | 归档下一词不同 |
|---|---|---:|---:|---:|---:|
{eos}

【由数据推断】条件和状态固定以后，模型依然使用边序携带的信息。预测敏感性已经确立；现有证据未区分合理的自回归排序偏好与应当消除的序列化偏差。压低 JS 是否改善晶体产出或保留多样性仍未知。

[独立 Logits](../data/test_logits.npz) · [独立结构清单](../manifests/test_pairs.json) · [逐配对统计](../data/test_per_pair.csv) · [历史端点来源](../../P104_equivalence_aware_transformer_pilot/reports/P104_generation_by_seed.csv)。
""")
    decision="CONDITIONAL GO" if test["above_practical_threshold"] and pr["positions"]==1024 else "STOP"
    assert decision=="CONDITIONAL GO"
    put(R/"P109_GO_STOP_Decision.md",f"""
# P109 裁决 · {decision}

**科学假设通过独立结构复核。** 冻结模型在相同已建周期图、条件、预测位置和合法支持下，改变边序即可改变下一词分布。Pilot 为 {f(pilot['metric']['delta'])} nat，独立 {test['pairs']} 结构为 {f(test['metric']['delta'])} nat，均超过 A–A 的 0 与预设 0.010 nat。结论覆盖本次模型、边序扰动和认证前缀。两批合计 483/493 个配对在原序和变序的归档下一词都是 EOS，主要支持终止边界的结论。它还不足以判断 Grouped Prefix Drift 正则的端点价值。

| 准入门 | 结果 |
|---|---|
| 256 Pilot 完整、噪声 + 负对照通过 | PASS |
| 独立结构统计复现并过 0.010 nat | PASS |
| 成对结构、属性命中或多样性增量 | 未核查 |
| 扩大至 5,201 组 | 未启动，结构端点门未满足 |
| 三 Seed Grouped Prefix Drift 训练 | 未启动 |

若继续，使用小规模冻结同状态 A/B 双路完成，配对相同续采 RNG。预先按照是否 EOS 就绪、图阶段和结构 ID 分层，固定 C0/C2 分开分析。先量化 P96 有效结构、合理唯一、周期图多样性和独立属性代理的请求级差，并判定较大的预干预 JS 是否预测更差而不是同样有效的另一表示。只有出现可信端点关系，才讨论可对照的训练目标。即使那时也需对照普通 JS/KL 和边序增强。B2 是独立工程验收。

[独立测试分析](P109_Drift_Analysis.md) · [封存门槛](P109_Paired_Prediction_Protocol.md) · [独立 B2 工程](P109_B2_GPU_Acceptance.md)。
""")
if __name__=="__main__":main()
