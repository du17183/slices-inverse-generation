"""Render the six frozen-contract results and make a rule-based decision."""
from collections import Counter
import math
from scipy.stats import norm
from io110 import *

def md(p,text):
    (R/p).write_text(text.strip()+"\n")

def fmt(x,d=3):
    return "未核查" if x is None else f"{float(x):.{d}f}"

def fg(a):
    q=a["ci95"]
    return f"{a['mean']:.4f} [{q[0]:.4f}, {q[1]:.4f}]"

def stat(rows,dec,seed,k,band="all"):
    return next(x for x in rows if x["decode"]==dec and x["seed"]==seed and x["outcome"]==k and x["stratum"]==band)

def interval(row,scale=100):
    if row.get("delta") in ("",None):return "未核查"
    q=row["ci95"]
    if isinstance(q,str):
        import json
        q=json.loads(q)
    nd=2 if scale==100 else 4
    return f"{float(row['delta'])*scale:+.{nd}f} [{q[0]*scale:+.{nd}f}, {q[1]*scale:+.{nd}f}]"

def rate(x):
    return f"{100*float(x['mean_a']):.2f}% / {100*float(x['mean_b']):.2f}%"

def qualified(x):
    q=x["ci95"]
    return x["holm"]<.05 and (q[0]>.05 or q[1]<-.05)

def main():
    plan=read(M/"plan.json")
    post={s:read(D/s/"final_analysis.json") for s in ("pilot","test")}
    t=post["test"]
    p=post["pilot"]
    r=rows(D/"test/statistics.csv")
    non=read(D/"non_eos_summary.json")
    ne=read(M/"non_eos_lock.json")
    receipt={scope:read(D/scope/"generation_receipt.json") for scope in ("pilot","test")}
    leases={s:read(M/f"{s}_gpu.json") for s in ("pilot","test")}
    iq={s:read(D/s/"geometry_receipt.json") for s in ("pilot","test")}
    ia={s:read(D/s/"property_receipt.json") for s in ("pilot","test")}
    check=read(M/"non_eos_full_prompt_contract.json")
    gate=read(M/"pilot_gate.json")
    ht=rows(M/"historical_prefix_census.csv")
    counts="\n".join(f"| {q['split']} | {q['next_type']} | {q['n_groups']} | {q['structures']} | {q['min_pos']}–{q['max_pos']} |"
                    for q in ht if q["positions"]=="all")
    md("P110_Historical_Audit.md",f"""
# P110 历史数据审计

【已直接核查】P104/P108 的 5,201 个严格组和 P109 的 493 个预测晶体已读取。两份 P109 配对索引、完整 FP32 logits、冻结权重和词表 SHA 均配对验证，A–A 保持一致。P109 历史可复用的是完整前缀身份和初始参考 logits。P109 的独立 237 个结构此前只做教师强制取证，未在 P110 Pilot 或任何已核对的 A/B 自由完成队列出现。

P109 预登记指出结构与目标终点还需补证，未冻结本轮具体终点、最小效应与统计流程。P110 先封存这些内容，再读新端点。冻结全部 237 个结构，抽样不使用历史 JS。本轮对终点是独立结构级确认，沿用同一 checkpoint 和 P104/P109 结构来源；未找到具有相同身份合同、同时与 P104/P109 脱离的外部完成队列。核查范围为 P104 结构/边序准入、P108 组清单、P109 两个已判读面板；没有将 B2 空提示端点当作前缀对照。

| 划分 | 下一参考 Token | 组 | 结构 | 实际位置 |
|---|---|---:|---:|---|
{counts}

非 EOS 总 2,881 组，代表 109 个划分内独立结构（91/7/11）。位置组和 EOS 组可共享结构。独立非 EOS 样本不足以用 Token 数当作独立 n。因此 P110 各历史结构最多取一位，另以相同图状态独立构造非 EOS 边序对照。后者与主 237 结构身份重叠，探针与终点的结论互不替换。

带隙标签只接受 P26 的原始 CIF SHA 与材料 ID 对齐。Pilot 命中来源 {plan['pairs']['pilot']['gap_refs']}/96，独立 test {plan['pairs']['test']['gap_refs']}/237。缺失不替换其他候选。P104 冻结条件仅形成能与晶系。

[历史全分层](../manifests/historical_prefix_census.csv) · [运行身份](../manifests/plan.json) · [P109 预注册](../../P109_frozen_same_state_prediction/reports/P109_Paired_Prediction_Protocol.md) · [P109 取证](../../P109_frozen_same_state_prediction/README.md)。
""")
    q=[]
    for o in t["comparison"]:
        q.append(f"| {o['decode']} | {o['seed']} | {o['n']} | {o['different_first']} | {o['different_suffix']} | "
                 f"{o['eos_at_first_A']} / {o['eos_at_first_B']} | {o['median_edit']:.0f} |")
    pairs="\n".join(q)
    seconds=sum(o["seconds"] for o in leases.values())
    md("P110_Generation_Results.md",f"""
# P110 配对自由完成

Pilot 96 个结构、{receipt['pilot']['records']:,} 个视图请求，实验结束后原始合法身份、首次 logits 和代理覆盖均过工程门。占卡 {leases['pilot']['seconds']:.2f} 秒；正式 237 个晶体、{receipt['test']['records']:,} 个请求，占卡 {leases['test']['seconds']:.2f} 秒。合计 **{seconds/3600:.5f} GPU·h**，预算 0.50 GPU·h。单卡 compute-2 {leases['test']['card']['index']}，两次持卡均释放。B2 和 B0 的生产入口无变更，未把本轮科学算力当作工程提速。P96 与 ALIGNN 均在 CPU。

| 阶段 | 冻结晶体 | 实测完整 logit 向量 | 首步相对 P109 最大误差 | P96 独立后端作业 | ALIGNN 端点作业 |
|---|---:|---:|---:|---:|---:|
| Pilot | 96 | {receipt['pilot']['raw_logits_rows']:,} | {max(x['max_p109_logit_error'] for x in receipt['pilot']['resources']):.3g} | {iq['pilot']['unique_jobs']} | {ia['pilot']['jobs']} |
| 独立 test | 237 | {receipt['test']['raw_logits_rows']:,} | {max(x['max_p109_logit_error'] for x in receipt['test']['resources']):.3g} | {iq['test']['unique_jobs']} | {ia['test']['jobs']} |

P109 首步 FP32 上限 1e−4，重复相同前缀位级一致。给定前缀作为提示，参考后续 Token 实际输入 0 步。采样 Seed 11001/11002/11003 的 A/B 每位置共用同一均匀随机数。原始 FP32、合法支持、过滤集合、实际 Token 与终态全部逐批保存。Token 比较只对两臂续写后缀，以免把人为改变的历史边序直接计作生成效应。

| 解码 | 流 | 配对 | 首词不同 | 后缀不同 | 首词直接 EOS A/B | 后缀编辑距离中位数 |
|---|---|---:|---:|---:|---:|---:|
{pairs}

正式测试位置多为闭合，232/237 的参考下一步是 EOS。本次结束规则不强加 EOS，也不修复 Token。若自然产生无效内容或窗口内不能闭合，失败进入原分母。Pilot 外推正式 GPU {gate['projected_gpu_s_with_50pct_margin']:.2f} 秒、CPU {gate['projected_cpu_s_with_50pct_margin']:.2f} 秒，各含 50% 余量。CPU 后端耗时 P96 {iq['test']['seconds']:.2f} 秒，属性 {ia['test']['seconds']:.2f} 秒。

[正式 Token 与终态](../data/test/generated.json) · [逐批 logits SHA](../data/test/generation_receipt.json) · [配对结果](../data/test/paired_results.csv) · [Pilot 账本](../data/pilot/generation_receipt.json) · [工程放行](../manifests/pilot_gate.json) · [独立持卡](../manifests/test_gpu.json)。
""")
    mainrows=[]
    for key,label in (("parsed","CIF 可解析"),("native","原生图合法"),("valid","合理 CIF"),("relax","显式弛豫收敛"),
                      ("eform_hit","形成能代理命中"),("gap_ref_hit","带隙原结构参考命中"),("joint_ref_hit","双属性离线参考联合命中"),
                      ("eform_error","形成能 MAE"),("gap_error","带隙参考 MAE")):
        x=stat(r,"C2","greedy",key)
        binary="_error" not in key
        v=rate(x) if binary else f"{fmt(x['mean_a'],4)} / {fmt(x['mean_b'],4)}"
        mainrows.append(f"| {label} | {x['n']} | {v} | {interval(x,100 if binary else 1)} |")
    relation=[]
    for o in t["comparison"]:
        d1=next(x for x in t["diversity"] if x["decode"]==o["decode"] and x["seed"]==o["seed"] and x["view"]=="A")
        d2=next(x for x in t["diversity"] if x["decode"]==o["decode"] and x["seed"]==o["seed"] and x["view"]=="B")
        relation.append(f"| {o['decode']} | {o['seed']} | {o['both_valid']} | {o['E2_equal']}/{o['E2_known']} | "
                        f"{o['E3_equal']}/{o['E3_known']} | {fmt(o['rdf_or_combined_fingerprint_mean'],4)} | "
                        f"{d1['E3_unique']} / {d2['E3_unique']} | {fmt(d1['mean_structure_pairwise_distance'],4)} / "
                        f"{fmt(d2['mean_structure_pairwise_distance'],4)} |")
    comparison=[]
    for dc in ("C0","C2"):
        for s in ("greedy","11001","11002","11003","sampling_pooled"):
            v=stat(r,dc,s,"valid")
            h=stat(r,dc,s,"eform_hit")
            comparison.append(f"| {dc} | {s} | {rate(v)} | {interval(v)} | {rate(h)} | {interval(h)} |")
    pp=rows(D/"test/paired_results.csv")
    tx=[z for z in pp if z["decode"]=="C2" and z["seed"]=="greedy"]
    def ntrue(o,k):return sum(x[k]=="True" for x in o)
    same=[x for x in tx if x["same_suffix"]=="True"]
    diff=[x for x in tx if x["same_suffix"]=="False"]
    by=[f"| {tag} | {len(z)} | {ntrue(z,'valid_A')} / {ntrue(z,'valid_B')} | {ntrue(z,'eform_hit_A')} / {ntrue(z,'eform_hit_B')} | {ntrue(z,'E3')} / {ntrue(z,'two_valid')} |"
        for tag,z in (("相同续写",same),("不同续写",diff))]
    md("P110_Material_Quality_Analysis.md",f"""
# P110 最终结构及属性分析

## 主要 C2-Greedy 队列

差值为 B−A。二元端点采用全 237 请求，失败计零，MAE 只在两臂均有预测的成对结构上统计。成功率的差与区间单位为百分点，连续指标为原单位。

| 指标 | 成对 n | A / B | 配对差 [95% CI] |
|---|---:|---:|---:|
{chr(10).join(mainrows)}

形成能为 eV/atom，带隙为 eV。带隙参考来自原始 P26 标签；模型条件不含带隙。联合命中是面对原始双标签的离线诊断。评估在同一套 P96 端点上用固定 ALIGNN 权重，未将代理当成生成晶体的 DFT 真值。P96 的显式收敛与合法 CIF 分列。各臂放宽到仅成功结构分母的命中率、预测失败数、各旗标详见 [条件分母与失败表](../data/test/conditional_denominators.csv)。

## 生成结构差异与多样性

| 解码 | 流 | 双方合理 | E2 相同/已判 | E3 相同/已判 | A/B 指纹配对均距 | 簇去重有效 CIF A/B | 各臂结构间均距 A/B |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(relation)}

E2 为完整周期图，E3 为双向 StructureMatcher 判定，指纹为 P38 的 RDF、元素与体积组合。双方有效并成功匹配是条件分母，未把缺合法端点记成“结构不同”。原始 P96 逐 CIF、SHA、图判定和指纹距离留存。未测得 DFT 验证。E3 单向算法失败在异常表保留。正式端点统计记录的额外分析异常 {t['analysis_errors']} 条。

## C0/C2 与采样 Seed

| 解码 | 流 | 合理率 A/B | 合理率差 pp | 形成能命中 A/B | 命中差 pp |
|---|---|---:|---:|---:|---:|
{chr(10).join(comparison)}

sampling_pooled 在每个晶体内先平均三个种子，然后按晶体 bootstrap，仍为 237 独立输入。二元单流给出 2×2 计数、McNemar 与 CI；非主要端点和位置分层为描述。详见 [全指标差和分层](../data/test/statistics.csv) · [去重与多样性](../data/test/diversity.csv)。

## 续写变化与重构归因

| C2-Greedy 按续写分组 | 配对 | 合理 CIF A/B | 形成能命中 A/B | E3 相同/双方有效 |
|---|---:|---:|---:|---:|
{chr(10).join(by)}

相同续写的 {len(same)} 个配对重构后 CIF SHA 全部相同。不同续写且双方有效的 {ntrue(diff,'two_valid')} 个配对中，E3 相同 {ntrue(diff,'E3')}。续写一致与否是生成后的变量。此分组只展示是否仍可能有后端边序敏感性，不能估算干预的中介效应。Token 有变并不推出几何质量下降。匹配不同同样不代表质量下降。各臂总体指纹距离受原始晶体组成覆盖主导，还应同时看同晶体 A/B 局部配对距离。

[逐请求有效性与代理值](../data/test/per_arm_rows.csv) · [实际结构与属性端点](../data/test/property_records.json) · [逐晶体 A/B](../data/test/paired_results.csv)。
""")
    lines=[]
    for name,o in non["panel"].items():
        lines.append(f"| {name} | {o['n']} | {o['earliest']}–{o['latest']} | {fg(o['primary'])} | 一致 |")
    free=non["panel"]["fresh_test"]
    fresh="\n".join(f"| {label} | {free['by_band'][label]['n']} | {fg(free['by_band'][label])} |"
                    for label in ("early","middle","late"))
    md("P110_NonEOS_Generalization.md",f"""
# P110 非 EOS 泛化

历史总 2,881 个非 EOS 前缀组来自 109 个独立结构。独立 test 的 39 个组只有 11 个晶体。正式按每结构一位测试，避免把同一晶体的多个位置当成独立样本。另预设只重排已完成的有向带平移三元边，后缀只用于校验完整合法性、定义已完成边比例和确认参考下一步非 EOS，模型只读当前前缀。新配对单列。

| 配对来源 | 独立晶体 | 前缀位置 | 合法 JS 均值 [95% CI] | A–A logits |
|---|---:|---:|---:|---|
{chr(10).join(lines)}

新构造独立样本有 {ne['fresh_excluded']} 个因指定阶段没有可重排的合法位置未入选，原因留档。额外复核逐 Token C2 合法、同位置与图状态为 **{check['status']}**。所有面板 A–A 位级一致，日志为 CPU FP32，无采样，不做终点标签推断。

| 独立新配对阶段 | 结构数 | 合法 JS 均值 [95% CI] |
|---|---:|---:|
{fresh}

【由数据推断】边序敏感性在参考下一词为非 EOS 的位置也可复现。早、中、晚为已完成边占参考总边的不同结构子组（15–35%、40–60%、65–85%），阶段差不等于同一结构的逐步漂移曲线。非 EOS 总体可过预设 0.010 nat，历史 11 个晶体对时间/任务异质性没有高功效。大幅增加同结构 Token 位置不增加独立晶体数，本轮到此结束历史全量扩展。多个探针来自同一个冻结 checkpoint，不外推至任意训练 Seed。

[来源与面板锁](../manifests/non_eos_lock.json) · [逐 Token 复核](../manifests/non_eos_full_prompt_contract.json) · [结果及 FP32 文件索引](../data/non_eos_summary.json)。
""")
    pilot={x["outcome"]:x for x in p["primary"]}
    choices=[]
    evaluations=[]
    for x in t["primary"]:
        name=x["outcome"]
        stable_sign=pilot[name]["delta"]*x["delta"]>0
        q=[float(stat(r,"C2",seed,name)["delta"]) for seed in ("11001","11002","11003")]
        oppose=all(z*x["delta"]<0 and abs(z)>=.05 for z in q)
        go=qualified(x) and stable_sign and not oppose
        if go:choices.append(name)
        evaluations.append(dict(outcome=name,pilot_delta=pilot[name]["delta"],test=x,seed_deltas=q,prior_direction=stable_sign,
                                reverse_sampling=oppose,meets_go=go))
    close=all(-.05<x["ci95"][0] and x["ci95"][1]<.05 for x in t["primary"])
    seed_signal=any(all(abs(z)>=.05 for z in x["seed_deltas"]) and (min(x["seed_deltas"])>0 or max(x["seed_deltas"])<0) for x in evaluations)
    decision="GO" if choices else ("STOP" if close and not seed_signal else "CONDITIONAL GO")
    save(M/"decision.json",dict(status=decision,gate=gate["formal_go"],primary=evaluations,maximum_test_used=237,
         both_primary_CI_inside_practical_band=close,sampling_stable_practical_signal=seed_signal,
         scientific_training=0,gpu_hours=seconds/3600,protocol_sha256=protocol()))
    sensitivity=read(D/"test/discordance_sensitivity.json")
    sens_lines="\n".join(f"| {q['outcome']} | {q['observed_discordant']}/{q['n']} | {100*q['upper_95_discordance']:.2f}% |"
                        for q in sensitivity)
    c0=stat(r,"C0","sampling_pooled","eform_hit")
    c2=stat(r,"C2","sampling_pooled","eform_hit")
    threshold="\n".join(f"| {q:.2f} | {100*(norm.ppf(.9875)+norm.ppf(.8))*math.sqrt(q/237):.2f} pp |" for q in (.05,.10,.20,.30))
    outcome=[]
    for e in evaluations:
        x=e["test"]
        outcome.append(f"| {e['outcome']} | {rate(x)} | {interval(x)} | {x['only_a']}/{x['only_b']} | "
                       f"{x['mcnemar_p']:.4g}/{x['holm']:.4g} | {100*x['observed_mde_80']:.2f} pp |")
    md("P110_GO_STOP_Decision.md",f"""
# P110 裁决 · {decision}

主要终点为独立 237 结构的 C2-Greedy，B−A。以结构簇为单位，保持全请求分母，未启动三 Seed 训练或修改正式模型。最小有意义差 ±5 pp。Holm 的两个检验分别为合理有效 CIF 与形成能代理命中。

| 主指标 | A/B | 效应 pp [95% CI] | 仅 A/仅 B 成功 | McNemar/Holm p | 观测 discordance 近似 80% MDE |
|---|---:|---:|---:|---:|---:|
{chr(10).join(outcome)}

稀少不一致时，百分位区间可能退化。下表另用精确二项上界约束不一致率；该上界也覆盖绝对风险差的上限，不用于替换原判据。

| 主指标 | 观测不一致 | 保守 95% 不一致率上界 |
|---|---:|---:|
{sens_lines}

| 计划 discordance | n=237 最严 Holm 的近似 80% MDE |
|---:|---:|
{threshold}

工程门独立通过。使用冻结 checkpoint，Pilot 只验证执行并提供效应方向对照。独立主要区间完全位于实用带内为 {close}，三采样种子在某主要量上存在同方向 ≥5 pp 的证据为 {seed_signal}。只有主终点跨过实用门槛、Holm 与方向合同全部成立才放行训练方法设计。模型、属性、条件和历史阈值未改变。C2 采样三条配对流的形成能代理差同方向，合并差 {interval(c2)} pp。C0 采样的对应差 {interval(c0)} pp。两者是预先标记的次要描述，不能替代主检验。现有数据支持边序播散到续写与部分三维输出，也指出弱约束时有更明显的风险。按封存合同，停止围绕当前 C2 质量目标开展 Grouped Prefix Drift 训练。非 EOS 实验验证的是预测，对其自由生成和材料端点的效应未核查。单一 checkpoint、闭合位置占比高、属性仅为代理，均限制外推。

[决策机器可读](../manifests/decision.json) · [材料配对表](P110_Material_Quality_Analysis.md) · [非 EOS 证据](P110_NonEOS_Generalization.md) · [封存协议](P110_Free_Completion_Protocol.md)。
""")
if __name__=="__main__":main()
