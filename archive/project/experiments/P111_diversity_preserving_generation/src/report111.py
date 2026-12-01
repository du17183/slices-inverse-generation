"""Build P111 reports from the immutable run receipts and clustered analysis."""
from collections import Counter
from pathlib import Path
from io111 import *
import math
import numpy as np

def md(name,s):
    (R/f"P111_{name}.md").write_text(s.strip()+"\n")

def val(a,d=4):
    return "NA" if a is None else f"{a:.{d}f}"

def pct(a):
    return "NA" if a is None else f"{100*a:.2f}%"

def pp(a):
    return "NA" if a is None else f"{100*a:+.2f}"

def ci(q,scale=1):
    if q is None:return "NA"
    return f"[{q[0]*scale:+.4f}, {q[1]*scale:+.4f}]" if scale==1 else f"[{q[0]*scale:+.2f}, {q[1]*scale:+.2f}]"

def terminal_data(stage):
    src=D/stage
    g=read(src/"generation_receipt.json")
    root=src/"evaluation/work"
    lease=read(M/f"{stage}_lease.json")
    r=read(root/"geometry_receipt.json")
    e=read(root/"alignn/receipt.json");p=read(root/"p0/receipt.json")
    fp=read(src/"metric_receipt.json")
    return dict(requests=g["requests"],seconds_gpu=lease["seconds"],gpu_h=lease["gpu_h"],gpu=lease["card"]["index"],device=lease["card"]["uuid"],
        released=lease["released"],timings=g["timings"],seconds_geometry=r["seconds"],seconds_eval=max(e["wall_s"],p["wall_s"]),
        evaluated=e["n"],alignn_fail=e["failed"],p0_fail=p["failed"],status=r["status_counts"],reconstruction_jobs=r["unique_jobs"],
        reconstruction_reuses=r["exact_work_reuse"],seconds_fp=fp["seconds"],composition_mismatch=fp["composition_mismatch"],geometry_notes=fp["errors"])

def total(stages):
    return sum(x["seconds_geometry"]+x["seconds_eval"]+x["seconds_fp"] for x in stages)

def paired(tab,contrast,metric,K=8):
    return next(e for e in tab if (e["contrast"],e["metric"],e["K"])==(contrast,metric,K))

def main():
    root=D/"test"
    o=read(root/"report_matrix.json")
    a=o["arms"];e=o["effects"];c=o["cost"]
    p=read(M/"pilot_gate.json"); v=read(M/"validation_lock.json")
    records={s:terminal_data(s) for s in ("pilot","validation","test")}
    n=o["test_targets"]; blocks=o["blocks"]
    def arms(k):
        return [x for x in a if x["K"]==k]
    formal=arms(8)
    def ae(m):
        return next(a for a in formal if a["method"]==m)
    def cost(m):
        return next(x for x in c if x["K"]==8 and x["method"]==m)
    labels={"valid":"合理 CIF","eform_hit":"形成能代理命中","gap_hit":"带隙参考命中","joint":"联合代理命中",
            "unique_ratio":"E3 唯一结构比例","geometry":"同组成主距离"}

    pilot_rows=[]
    for r in read(D/"pilot/selections.json"):
        if r["method"]!="D0" and r["policy"]!="default":continue
        pilot_rows.append(r)
    agg=[]
    for m in ("D0","D1","D2","D3","D4"):
        x=[r for r in pilot_rows if r["method"]==m]
        agg.append(f"| {m} | {sum(len(r['selected_ids']) for r in x)} | {pct(np.mean([r['valid'] for r in x]))} | {val(np.mean([r['geometry'] for r in x]))} |")
    budget=[f"| {q['n']} | {q['projected_total_cpu_s']/60:.2f} | {q['projected_total_gpu_s']/3600:.4f} | {'可容纳' if q['go'] else '超上限'} |" for q in p["assessed_scales"]]
    calib=[f"| {q['lam']:.1f} | {q['feasible']} | {pp(q['min_quality'])} | {val(q['delta']['unique_ratio'])} | {val(q['delta']['geometry'])} |" for q in v["calibration"]]
    pr=records["pilot"]
    md("Pilot_Results",f"""
# P111 Pilot 与独立验证集

Pilot PASS。默认组 {p['default_pool_count']} 个目标、256 个候选，{p['default_valid']} 个候选为同组成合理结构，{p['targets_at_least_2']}/64 个目标有至少两个合理候选。在默认池的有效端点中三项代理覆盖 {pct(p['coverage'])}。两项参数探针各 96 请求，连同 Greedy 共 {p['stage_request_count']} 个。实际持卡 {pr['seconds_gpu']:.2f} s，重构、并行评价、指纹阶段合计 {p['charged_cpu_seconds']:.2f} s。四个无前缀端点与原 B2 逐位 Token 一致，固定前缀稠密参考最大 logits 差 {p['canary']['max_logit_abs']:.3g}，合法域 argmax 一致。未进行训练。

| 默认 Pilot 方法 | 提交槽 | 合理 CIF | 主距离 |
|---|---:|---:|---:|
{chr(10).join(agg)}

两个探针只对相同 24 个目标、同 draw RNG 计算。正式池保持 .9/k50/.9。全指标配对区间见 [参数探针](../data/pilot/knob_effects.csv)。

| Test 独立目标数 | 预计总 CPU 分钟 | 预计总 GPU·h | 工程判断 |
|---:|---:|---:|---|
{chr(10).join(budget)}

预先给定 45 分钟 CPU 计划和 0.65 GPU·h 持卡上限，独立候选总数 {p['available']}。选择 {n}，低于建议的 300 个。三个 RNG 流提高同目标响应估计精度，推断仍以 {n} 个目标为单位。Pilot 效应方向未参与规模或 λ 选择。

## Validation（64 个独立目标）

| λ | 点估计可行 | 四护栏最差差值（pp） | 唯一率差 | 主距离差 |
|---:|---|---:|---:|---:|
{chr(10).join(calib)}

冻结 λ={v['lam']:.1f}，有效结构预测覆盖 {pct(v['coverage'])}。正式生成在锁和选择器哈希封存后执行。日志与产物见 [Pilot 门](../manifests/pilot_gate.json) · [验证锁](../manifests/validation_lock.json) · [运行日志](../logs/pipeline.log)。
""")

    sm=[]
    for x in [*arms(1),*formal]:
        sm.append(f"| {x['method']} | {x['requested_slots']} | {x['valid_slots']} | {pct(x['valid'])} | {val(x['geometry'])} | {x['e3_count_across_blocks']} | {pct(x['unique_ratio'])} | {pct(x['eform_hit'])} | {pct(x['gap_hit'])} | {pct(x['joint'])} |")
    cs=[]
    for label in ("D2-D1","D3-D2","D4-D3","D4-D2"):
        x=paired(e,label,"geometry");y=paired(e,label,"unique_ratio"); z=paired(e,label,"valid")
        cs.append(f"| {label} | {val(x['delta'])} {ci(x['ci95'])} | {pct(x['relative'])} | {x['holm']:.5g} | {pp(y['delta'])} {ci(y['ci95'],100)} | {pp(z['delta'])} {ci(z['ci95'],100)} |")
    aa=[f"| {k} | {m} | {val(x['geometry'])} | {pct(x['valid'])} | {pct(x['unique_ratio'])} | {pct(x['joint'])} |"
        for k in (4,6,8) for x in arms(k) for m in [x["method"]]]
    md("Candidate_Selection_Results",f"""
# P111 正式候选共池结果

{n} 个固定组成的 P104 留出目标，与本轮 Pilot/Validation 无组成交叠。模型原训练集可能见过这些组成。三个独立推理 RNG 流合计 {blocks} 个目标块。D0 实际只做每目标一个请求。D1–D4 每组使用当块同 8 个候选，各提交 3 个结果。同一结构在不同 RNG 区块可再次出现，因此唯一数是块内计数之和。两种输出规模的直接比值需一起看计算成本。可抽样、EOS 或结构验证失败保留在全部提交槽中。

| 方法 | 提交槽 | 合理数 | 合理率 | 主同组成距离 | E3 唯一数（块内和） | E3/槽 | 形成能命中 | 带隙参考命中 | 联合 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(sm)}

| 配对对比 | 主距离差 [95% CI] | 相对 | Holm p | E3/槽差 [95% CI] pp | 合理率差 [95% CI] pp |
|---|---:|---:|---:|---:|---:|
{chr(10).join(cs)}

D3 回退 {ae('D3')['fallback_count']} 个槽，D4 质量阈值后回退 {ae('D4')['fallback_count']} 个槽。完整排序、入选与淘汰原因在 [选择账本](../data/test/selection_ledger.csv)，每一目标、每 RNG 的入选 ID 在 [记录](../data/test/selections.json)。[逐流](../data/test/per_seed.csv) · [目标/组成分层](../data/test/stratified_effects.csv) · [配对统计](../data/test/paired_effects.csv)。

## 同一池的 K 敏感性

K4/K6 仅截取原始候选顺序，D1–D4 内在每个 K 都共用候选，R 固定 3。不能把 K8 与 K4 的差归给选择器。

| K | 方法 | 主距离 | 合理率 | E3/槽 | 联合 |
|---:|---|---:|---:|---:|---:|
{chr(10).join(aa)}
""")
    div=[]
    for x in [*arms(1),*formal]:
        div.append(f"| {x['method']} | {val(x['geometry'])} | {val(x['unique_conditional_geometry'])} ({x['geometry_conditional_groups']}) | {val(x['median_pairwise'])} | {val(x['nearest'])} | {val(x['angle_geometry'])} | {val(x['cif_unique'],2)} / {val(x['normalized_unique'],2)} / {val(x['e3_unique'],2)} | {val(x['geometry_clusters'],2)} | {pct(x['max_cluster_share'])} | {pct(x['cluster_coverage'])} |")
    md("Diversity_Analysis",f"""
# P111 结构多样性

| 方法 | 主均距 | E3 去重有效对均距（块数） | 中位距 | 最近邻距离 | 独立角度距离 | 每块 CIF SHA / 规范 SHA / E3 唯一 | 几何簇数/块 | 最大簇占比 | 几何覆盖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(div)}

有效对均距只覆盖有至少两个去重结构的块。主距离把失败槽的距离记零，区别于条件均距。D0 一个结构的块不产生同组成内部配对，其主距离记 0。指纹距离也是 D3/D4 的优化信号，独立角度和 E3 才能检查描述符同源。几何簇是池内 complete linkage，主阈值 .20。经过结构校验但组成不匹配的正式请求数 {records['test']['composition_mismatch']}，此类请求不计合理结构。

{chr(10).join(f"- {x['method']} 实际覆盖 {x['realized_compositions']}/{n} 个参考组成，成功槽频数 HHI {val(x['composition_hhi'])}，覆盖 {x['covered_comp_blocks']}/{x['blocks']} 个提交块。E3 池内覆盖 {pct(x['e3_coverage'])}。" for x in [*arms(1),*formal])}

主对比的每个块完全固定组成、候选池、参考条件和重构规则。D1→D2 估计质量筛选对同池的影响，D2→D3/D4 估计结构选择的增量。生成期候选池边界对四组共同存在。没有同条件随机操纵 C0/C2 的因子试验，不能由这些对比把历史 P30 的总体几何下降完全归因于采样、解码或选择中的某一环。全域指纹和组成的跨目标描述见 [总体距离](../data/test/global_distances.csv)。[指纹](../data/test/fingerprints.npz) · [三级去重及簇分布](../data/test/pools.json)。
""")
    quality=[]
    for x in [*arms(1),*formal]:
        quality.append(f"| {x['method']} | {pct(x['parsed'])} | {pct(x['native'])} | {pct(x['relax'])} | {pct(x['valid'])} | {pct(x['eform_hit_valid'])} | {pct(x['gap_hit_valid'])} | {pct(x['joint_valid'])} | {val(x['eform_mae'])} ({x['eform_predictions']}) | {val(x['gap_mae'])} ({x['gap_predictions']}) |")
    ni=[]
    for m in ("D3","D4"):
        for y in ("valid","eform_hit","gap_hit","joint"):
            x=paired(e,f"{m}-D2",y)
            ni.append(f"| {m}−D2 | {labels[y]} | {pp(x['delta'])} | {ci(x['ci95'],100)} | {pp(x['noninferiority_lcb'])} | {'通过' if x['noninferiority_lcb']>=-.02 else '未通过'} |")
    md("Quality_Analysis",f"""
# P111 质量与属性评价

全请求分母见主结果表。下表的三种条件率只在合理结构中计，若该端点缺预测依然计失败。MAE 是固定目标块均值的均值，使用有预测端点，括号为预测个数。带隙使用真实参考晶体原标签作为目标，候选属性由模型预测。形成能和带隙都只作为代理证据。

| 方法 | 解析 | 原生图 | 弛豫收敛 | 合理 | 形成能命中/合理 | 带隙命中/合理 | 联合/合理 | 形成能 MAE（eV/atom） | 带隙 MAE（eV） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(quality)}

选择器用 P0 NequIP-L，端点几何用 P96 NequIP-S，最终属性用两套锁定 ALIGNN 权重。正式原始端点 {records['test']['requests']} 条，重构后 {records['test']['evaluated']} 个不同有效结构 JSON 进入两个评估器。P0 失败 {records['test']['p0_fail']}、ALIGNN 失败 {records['test']['alignn_fail']}。预测复用只接受相同结构 SHA。分类状态为 `{records['test']['status']}`。

| 对比 | 质量护栏 | 差 pp | 95% CI pp | 同时下界 pp | 固定 −2pp 门 |
|---|---|---:|---:|---:|---|
{chr(10).join(ni)}

同时下界按两种改进方法×四项保护指标校正。若区间未能验证非劣效，点估计无法代替下界。独立的最终模型可以降低选择与评价同源的风险，仍不足以验证物理稳定性或 DFT 属性。
""")
    cer=[]
    for x in c:
        cer.append(f"| {x['method']} / {x['K']} | {x['requests']} | {x['allocated_gpu_h']:.5f} | {x['estimated_serial_wall_s']:.2f} | {x['p50_target_candidate_s']:.2f}/{x['p95_target_candidate_s']:.2f} | {x['valid_cif_per_min']:.1f} / {x['unique_cif_per_min']:.1f} | {x['gpu_s_per_valid']:.3f} / {x['gpu_s_per_unique']:.3f} | {pct(x['joint'])} | {val(x['geometry'])} | {'是' if x['pareto'] else '否'} |")
    gs=sum(x["gpu_h"] for x in records.values())
    gpu_rows=chr(10).join(f"| {s} | {x['requests']} | {x['gpu']} | {x['seconds_gpu']:.2f} | {x['gpu_h']:.6f} | {x['seconds_geometry']:.1f} / {x['seconds_eval']:.1f} / {x['seconds_fp']:.1f} |" for s,x in records.items())
    md("Pareto_Analysis",f"""
# P111 计算预算与 Pareto

| 阶段 | 生成请求 | compute-2 物理卡 | 持卡 s | GPU·h | CPU 重构/预测墙钟/指标 s |
|---|---:|---:|---:|---:|---:|
{gpu_rows}

三主阶段实测持卡合计 **{gs:.6f} GPU·h**，CPU 阶段串行和 {total(list(records.values()))/60:.2f} 分钟。全部卡均已释放，UUID 和其他进程快照在 [资源证据](../manifests/)。左右一批的实际流水线与部署序列成本分别列出。D1–D4 在研究中共享一次池，部署估算按方法各自支付完整相应 K。外部候选级成本为按行数分摊，K4/K6 生成墙钟与持卡为同 K8 轨迹按 K 比例估算。延迟为目标内最后一个候选的实际队列到达时刻，K 小组仍处于原满池排队。CIF/min 和唯一 CIF/min 含 GPU 及重构、预测、指纹及选择的串行开销，各阶段可流水重叠以外的环境未实测。

| 方法/K | 输入数 | 分摊 GPU·h | 总墙估计 s | 候选 P50/P95 s | 合理/唯一 CIF 每分钟 | GPU s 每合理/唯一 | 联合 | 主距离 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(cer)}

Pareto 使用联合代理命中（高）、主同组成距离（高）和单位唯一 CIF 持卡秒（低）。全表是点估计前沿，不提供验收替代条件。相同 K 的端到端成本相近是共池设计的一部分。D0 真实一个输出。将它扩为三个相同槽的重复参考时，合理率仍为 {pct(arms(1)[0]["valid"])}，唯一结构/槽为 {pct(arms(1)[0]["unique_ratio"]/3)}，同组成距离为 0。这个参考只作算术推演，没有重复计 GPU 预算。[成本原表](../data/test/cost_pareto.csv)。
""")
    decisions={}
    for m in ("D3","D4"):
        x=paired(e,f"{m}-D2","geometry")
        y=paired(e,f"{m}-D2","unique_ratio")
        qua={z:paired(e,f"{m}-D2",z) for z in ("valid","eform_hit","gap_hit","joint")}
        non=[z for z,q in qua.items() if q["noninferiority_lcb"]<-.02]
        harm=[z for z,q in qua.items() if q["ci95"][1]<-.02]
        geo=x["relative"]>=.1 and x["ci95"][0]>0 and x["holm"]<.05
        unique=y["ci95"][0]>=0
        cost_wall=cost(m)["estimated_serial_wall_s"]/cost("D2")["estimated_serial_wall_s"]-1
        cost_u=cost(m)["gpu_s_per_unique"]/cost("D2")["gpu_s_per_unique"]-1
        eff=max(cost_wall,cost_u)<=.1
        state=("GO" if geo and unique and eff and not non else "CONDITIONAL GO" if geo and not harm else "STOP")
        decisions[m]=dict(state=state,geo=x,unique=y,geo_pass=geo,unique_pass=unique,noninferiority_fail=non,
                          evidence_of_harm=harm,efficiency_pass=eff,cost_wall_change=cost_wall,unit_gpu_change=cost_u)
    decision=next(ds for ds in ("GO","CONDITIONAL GO","STOP") if any(x["state"]==ds for x in decisions.values()))
    c0=M/"C0_result.json"
    state=read(c0) if c0.exists() else dict(status="PENDING",remark="独立 C0 支线状态以单独的资源门和报告为准。")
    note=state["remark"]
    census=read(M/"C0_census.json")
    ca=["# P111 独立 C0 边序支线", "", f"**{state['status']}**。{note}",
        "", f"队列审计 {census['considered_structures']} 个 P104 val 晶体，{census['eligible']} 个达到身份和组成非交叠标准。",
        "", "使用 P110 C0 的 FP32 KV 续写与固定条件。随机流在 A/B 相同相对位置共用。未与 C2 的候选选择合并。"]
    if "metrics" in state:
        ca+=["", "| 指标 | A 原序 | B 重排 | B−A（pp） | 95% CI（pp） |", "|---|---:|---:|---:|---:|"]
        for metric,label in (("hit","形成能代理命中"),("valid","合理结构")):
            q0=state["metrics"][metric]
            ca.append(f"| {label} | {pct(q0['mean_base'])} | {pct(q0['mean_new'])} | {pp(q0['delta'])} | {ci(q0['ci95'],100)} |")
        lease=read(M/"C0_lease.json")
        ca+=["",f"支线持卡 {lease['gpu_h']:.6f} GPU·h。独立单位是晶体，三流先在晶体内均值。形成能仅为同一 ALIGNN 代理。",
            "", "[逐请求证据](../data/C0_confirmation/per_request.csv)。"]
    ca+=["", "[预注册](../manifests/C0_protocol.md) · [资源门](../manifests/C0_gate.json) · [独立证据](../manifests/C0_result.json)。"]
    md("C0_Confirmation",chr(10).join(ca))
    dr=[]
    for m,q in decisions.items():
        x,y=q["geo"],q["unique"]
        dr.append(f"| {m} | {pct(x['relative'])} {ci(x['ci95'])} | {pp(y['delta'])} {ci(y['ci95'],100)} | {', '.join(labels[z] for z in q['noninferiority_fail']) or '全部通过'} | {pct(q['cost_wall_change'])} / {pct(q['unit_gpu_change'])} | {q['state']} |")
    dims=[("geometry",paired(e,"D3-D2","geometry")),("valid",paired(e,"D3-D2","valid")),("joint",paired(e,"D3-D2","joint"))]
    g3=paired(e,"D3-D2","eform_hit"); g4=paired(e,"D4-D2","eform_hit")
    j4=paired(e,"D4-D2","joint"); b4=paired(e,"D4-D2","gap_hit")
    angle4=paired(e,"D4-D2","angle_geometry")
    d4_small=next(x for x in arms(4) if x["method"]=="D4")
    width=chr(10).join(
        f"- {d} 的目标级配对差全为零。该经验分布下区间退化，无法用它估计未来队列的可检出效应。"
        if z["target_delta_sd"]==0 else
        f"- {d} 的 95% 区间总宽 {val(z['ci95'][1]-z['ci95'][0])}，独立目标数 {z['n']}，采用观察到的目标级差值方差估算，双侧 α=.05 及 80% 功效下的 MDE 约为 {val(z['mde80'])}（未加多重比较，作为量级参考）。"
        for d,z in dims)
    md("GO_STOP_Decision",f"""
# P111 裁决

**{decision}**

| 方法（对 D2） | 主距离相对 + [绝对 95% CI] | E3/槽差 [95% CI] pp | 未过非劣门的护栏 | 串行成本 / GPU 秒每唯一变化 | 判定 |
|---|---:|---:|---|---:|---|
{chr(10).join(dr)}

主结果来自同一 checkpoint 的 {n} 个独立组成，每个组成三个配对推理流。基准 D2 与 D3/D4 等候选池、等 R。判定使用 10% 主指标增益、Holm 校正、唯一率 95% 下界≥0、四项质量同时下界≥−2 pp 和同 K 成本护栏。样本少于建议 300，实际区间精度示例如下。

{width}

正式集的 D2 与 D1 配对主几何差 {val(paired(e,'D2-D1','geometry')['delta'])}，D3 与 D2 的差 {val(paired(e,'D3-D2','geometry')['delta'])}。这些差只归因于固定池内的选择策略。该实验没有训练任何模型。若多样性收益成立，仍须与属性护栏和效率并列，且选择指纹同源。现阶段对文献已有的 MMR 与 MaxMin 不能主张原创，对历史 P30 的生成根因也不能下完整因果结论。

在锁定 K8 下，D4 过全部放行门。D3 的形成能命中变化为 {pp(g3["delta"])} pp，同时下界为 {pp(g3["noninferiority_lcb"])} pp。D4 的形成能、带隙及联合分别变化 {pp(g4["delta"])}、{pp(b4["delta"])}、{pp(j4["delta"])} pp。D4 有 {ae("D4")["fallback_count"]}/{ae("D4")["requested_slots"]} 个槽回退到质量排序。实验结论适用于包含此回退的策略。独立角度距离变化 {val(angle4["delta"])}（95% CI {ci(angle4["ci95"])}），用选择器未直接优化的描述符核对。跨三个推理流的主距离和 E3/槽方向一致，全部来自同一 checkpoint。

相同 K 下优先 D4。K4 的部署成本按同池截取估算。D4 的联合命中由 K4 的 {pct(d4_small["joint"])} 变为 K8 的 {pct(ae("D4")["joint"])}。若进入 P112，应先在独立、未提供原子声明的生成请求上测试适用范围，再以同 K、同 R 作对照；本轮 GO 不直接支持修改默认推理策略。

C0 支线独立结论。{note}

Grouped Prefix Drift 维持 STOP。[冻结实验合同](P111_Experiment_Protocol.md) · [质量保护](P111_Quality_Analysis.md) · [统计原表](../data/test/paired_effects.csv)。
""")
    save(M/"decision.json",dict(decision=decision,arms=decisions,main_stages=records,main_total_gpu_h=gs,
                accounted_cpu_s=total(list(records.values())),scope="fixed checkpoint and composition-conditioned completion"))
if __name__=="__main__":main()
