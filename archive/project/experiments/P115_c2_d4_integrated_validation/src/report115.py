"""Render the archived P115 evidence and the prespecified decision."""
from collections import Counter
from math import isfinite
import json

from core115 import *
from analyze115 import RATES
from select111 import QUALITY

NAMES={"parsed":"CIF 解析","native":"原生图合法","valid":"合理 CIF","eform_hit":"形成能代理命中",
       "gap_hit":"带隙参考代理命中","joint":"联合代理命中","unique_ratio":"唯一有效结构率",
       "geometry":"同组成平均指纹距离","median_pairwise":"同组成中位指纹距离","nearest":"最近邻距离",
       "geometry_clusters":"簇数/池","max_cluster_share":"最大簇占比","cluster_coverage":"几何簇覆盖率",
       "e3_coverage":"E3 类覆盖率","eligible_n":"有资格候选/池","unique_conditional_geometry":"唯一对的条件距离",
       "C0":"C0","C2":"C2"}
TO_REPORT=("valid","eform_hit","gap_hit","joint","unique_ratio","geometry")


def table(names, lines):
    return "\n".join(["| "+" | ".join(names)+" |","| "+" | ".join(["---"]*len(names))+" |",
                   *["| "+" | ".join(map(str,x))+" |" for x in lines]])


def fm(x,d=4,sign=False):
    if x is None or not isfinite(x):
        return "—"
    if abs(x)<.5*10**-d:
        x=0.
    return f"{x:{'+' if sign else ''}.{d}f}"


def val(x,met="",sign=False):
    return fm(x*100 if x is not None and met in RATES else x,2 if met in RATES else 5,sign)


def interval(values,met=""):
    return "—" if values is None else "["+", ".join(val(x,met,True) for x in values)+"]"


def historical():
    l=read(M/"experiment_lock.json")
    md("Historical_Audit",f"""
# P115 历史审计与复用

| 阶段 | 对本轮的证据 | 匹配结论 |
| --- | --- | --- |
| P111 | D4 原选择、P0 .35 质量过滤、MaxMin、回退、C2 候选池；独立 C0 边序支线 {l["p111_c0_observed_rows"]} 条 | C0 起自已完成边的前缀并比较边序，权重 `{l["p111_c0_checkpoint"]}`、目标、条件身份与本轮不同 |
| P112 | D4 过滤、相同首选、MaxMin、回退消融 | 曾用共享数值 rng 但含模型身份的请求 ID，跨模型实际 sampling tape 不一致。同池消融可用 |
| P113 | MLE 9301–9303 三个冻结 step 2000、统一 C2、匹配目标及 RNG | 正式 104 条件全部可复用，256 个 Pilot C2 和 2,496 个正式 C2 |
| P114 | C2+MLE 作为默认基础生成，最终仍支持 D4 | K2 的等更新候选池结果不进入本实验 |

【已核查】封存 P113 矩阵复算了 {l["panels"]["pilot"]["selection_blocks"]} 个 Pilot 和 {l["panels"]["test"]["selection_blocks"]} 个正式 MLE 选择区块，D2/D4 选中顺序、联合率和回退数与原档案匹配。历史 C0 支线与 P113 的任一 MLE 检查点、固定组成前缀及候选合同无法组成严格四组。本阶段只补两面板 C0。P113 的 104 条目标来自 P111 的测试排序，全部先前曾作评价，没有在 P115 中重挑或用于调整阈值。「独立」限于初始训练/开发排除后的目标；P115 的新增信息来自同目标匹配的 C0。

[锁定来源](../manifests/experiment_lock.json) · [P111 C0](../../P111_diversity_preserving_generation/reports/P111_C0_Confirmation.md) · [P112 消融](../../P112_algorithm_combination_reva_audit/reports/P112_D4_Combination_Results.md) · [P113 完整结果](../../P113_pra_k2_d4_triple_combination/README.md) · [P114 裁决](../../P114_c2_k2_incremental_benefit/reports/P114_GO_STOP_Decision.md)。
""")
    md("Checkpoint_Verification",f"""
# P115 权重、推理与端点身份

{table(("训练 seed","原 MLE 权重","SHA256","步数"),[(r["training_seed"],"[step_2000.pt]("+Path(r["path"]).as_posix()+")","`"+r["sha256"]+"`",r["step"]) for r in l["models"]])}

已重算三权重及全部源锁 SHA。P113 的 D20000、初始化和参考条件沿用原训练。共享条件包括相同 183 词表、415 限制、宽度 20、T=.9/top-k50/top-p=.9 和 FP32（TF32 关闭）。本轮 C0 用 B2 逐位置取原词表，经过相同提示验证才解除后续 mask。随机数流继承原 request_id 和原 rng，按实际 PCG64DXSM 复算 415 个 uniform 的 SHA。P114 权重证据与原 P113 配套原件只读保存。历史 CIF 路径按请求与 SHA 索引。

[B2 源码](../src/generate115.py) · [CPU 静态行等价](../manifests/cpu_gate.json) · [权重锁](../manifests/experiment_lock.json) · [正式请求](../manifests/test_requests.json)。
""")


def final():
    root=D/"test"
    gate=read(M/"pilot_gate.json")
    ev=read(M/"test_delivery_evidence.json")
    s={r["label"]:r for r in read(root/"summary.json")}
    ef=read(root/"effects.json")
    x={(r["layer"],r["contrast"],r["metric"]):r for r in ef}
    costs=read(root/"compute_by_cell.json")
    c0,c2=s["C0"],s["C2"]
    def effect_rows(keys):
        rr=[]
        for layer,c,m in keys:
            q=x[layer,c,m]
            if not q["n"]:
                continue
            rr.append((c,NAMES.get(m,m)+(" pp" if m in RATES else ""),val(q["delta"],m,True),
                       fm(100*q["relative"],2,True) if q["relative"] is not None else "—",
                       interval(q["ci95"],m),interval(q["seed_ci95"],m),
                       ", ".join(val(z,m,True) for z in q["by_seed"]),
                       fm(q.get("holm_p"),5)))
        return table(("对比","指标","绝对差","相对差 %","目标配对 95% CI","训练 seed 95% CI","逐 seed 差","Holm p"),rr)
    def grid(names,metrics):
        return table(("组/池","固定分母",*[NAMES.get(m,m) for m in metrics]),[
           (a,s[a]["slots"],*[f'{s[a]["counts"][m]} ({val(s[a][m],m)}%)' if m in s[a]["counts"] else val(s[a][m],m)
                         for m in metrics]) for a in names])
    def b0check(lease,r):
        p=[q["chunks"][0]["parity"]["max_abs"] for q in r["timings"]]
        return (lease["host"],lease["card"]["index"],max(p))
    p,c=(read(M/f"{a}_lease.json") for a in ("pilot","test"))
    p1,p2=(b0check(l,read(D/a/"generation_receipt.json")) for a,l in (("pilot",p),("test",c)))
    gpu=p["gpu_h"]+c["gpu_h"]
    paired_logits=read(M/"test_cross_host_parity.json")
    assert paired_logits["status"]=="PASS"
    full_same=sum(q["same_prefixes"] for q in paired_logits["rows"])
    max_cross=max(q["all_same_prefix_maxabs"] for q in paired_logits["rows"])
    first_same=sum(q["first_prefixes"] for q in paired_logits["rows"])
    assert gpu<=.25 and p["device_released"] and c["device_released"]
    md("Protocol",f"""
# P115 执行、统计和样本量

沿用封存的 [科学协议](../manifests/protocol.md) 及 [SHA](../manifests/prereg.sha256)。四单元 A=原 C0+D2，B=C0+D4，C=C2+D2，D=C2+D4。每池 K8，固定选出 R3 槽。四组有同一 MLE 权重、条件前缀、验证和抽样流。D2/D4 不重新调用模型。B0 保留为固定槽参考，抽样首步与 C0 B2 严格对齐；正式仅 B2。

32 个 Pilot 条件的四组工程门 **{gate["status"]}**，新增 C0 候选 256 个、合理结构 {gate["valid_c0"]}、代理覆盖率 {fm(100*gate["prediction_coverage"],2)+"%" if gate["prediction_coverage"] is not None else "未知"}。以实测外推含 35% 余量的累计新 GPU 秒 {gate["projected_total_gpu_s"]:.2f}。C0/C2 首步 CPU logits 逐位一致，仅支持集合改变；Pilot 和正式抽检 C0 缓存最大差为 {p1[2]:.3g}、{p2[2]:.3g}，允许阈值 1e-4 且首选一致。正式记录中可比的 {full_same:,} 个相同前缀在新旧宿主的主头偏差最大为 {max_cross:.3g}，{first_same} 个初始前缀的未屏蔽 Top-1 全同。

{table(("证据","Pilot 目标差 SD","规划效应量","80% 所需目标","104 目标估计功效","104 目标 MDE"),
 [(k,fm(v["sd"]),fm(v["design_effect"]),v["required_n_80"],
   fm(v["approx_power_104"],3),fm(v["mde80_104"])) for k,v in gate["power"].items()])}

Pilot 方差用于设计，效应方向与 P 值不决定规模。正式用足 104 条匹配历史 C2 条件；若最小几何差功效不足，照常保留区间，不增采。每个训练权重区组有一个匹配推理流表，所以可报告训练 seed 稳定性，无法独立拆分训练波动和同一权重下抽样波动。目标为配对 bootstrap 簇，重抽 20,000 次。主距离与交互各自 Holm；质量 8 项单侧同时下界为 .05/8 分位。

[compute-1 GPU 补记](../manifests/resource_addendum.md) · [compute-2 CPU 接续](../manifests/cpu_backend_addendum.md) · [并发补记](../manifests/cpu_parallelism_addendum.md) · [工程门](../manifests/pilot_gate.json) · [Pilot 跨宿主同前缀](../manifests/pilot_cross_host_parity.json) · [正式跨宿主同前缀](../manifests/test_cross_host_parity.json)。
""")
    md("Candidate_Pool_Results",f"""
# P115 选择前候选池

{grid(("C0","C2"),("parsed","native",*QUALITY,"eligible_n"))}

{effect_rows([("pool","C2−C0",m) for m in ("parsed","native",*QUALITY,"eligible_n")])}

合理 CIF 包括后端几何接受且与目标约化组成一致。原生图合法率来自同一个 P96 原生图检查。整数计数使用全部 {s["C2"]["slots"]:,} 条每臂候选为分母。C0 与 C2 的原始候选按相同组成、训练 seed 和抽样位置配对。CIF、失败状态、代理预测、P0 分值、形状和 RNG 都可从索引回溯。没有选择前把原始池结果与所选槽混用。

[候选逐对](../data/test/paired_candidate_index.csv) · [池级全部结果](../data/test/pools_by_target_seed.csv) · [完整 CIF 索引](../data/test/cif_asset_index.csv)。
""")
    violations=read(root/"prefix_violation_summary.json")
    vd=table(("首个 C2 拒绝原因","C0","C2"),[
        (name,violations["C0"].get(name,0),violations["C2"].get(name,0))
        for name in sorted(set(violations["C0"])|set(violations["C2"]))])
    md("C2_Effect_Analysis",f"""
# P115 C2 的独立效果

{effect_rows([("pool","C2−C0",m) for m in ("valid","native","eligible_n")]+
 [("selected",lab,m) for lab in ("C−A","D−A","C2 main") for m in TO_REPORT])}

全池结果识别在相同模型和固定组成提示下的解码策略差。C−A 持 D2 不变，D−A 是完整配置相对原始基线。C2 移除非法续词及闭合不可达候选，从相同前缀开始；这一机制由保持缓存 logits 和配对流的工程验收支持。是否出现活跃端点和属性收益由上表估计。计时来自不同宿主与时段，见单独成本审计。

### 对原始轨迹的离线回放

{vd}

计数为 C0 已生成前缀沿原轨迹首个违反 C2 支持的 token 调查。该计数描述被约束影响的位置。单项规则作用量需要另有组件消融。

[首违规账本](../data/test/prefix_violations.csv) · [配对系数和实现](../src/analyze115.py) · [全部正式效果](../data/test/effects.csv)。
""")
    dlogs=[r for r in rows(root/"selection_ledger.csv") if r["cell"] in ("B","D")]
    def filters():
        data=[]
        for a in ("B","D"):
            t0=[r for r in dlogs if r["cell"]==a]
            good=sum(r["eligible"]=="True" for r in t0)
            ns=Counter(q["reason"] for q in t0 if q["selected"]=="True")
            data.append((a,len(t0),good,len(t0)-good,ns["quality-start"],ns["MaxMin"],ns["quality-fallback"],
                         f'{100*ns["quality-fallback"]/s[a]["slots"]:.2f}%'))
        return data
    old_path=P113/"data/test/paired_effects.csv"
    check(old_path,digests(P113)[str(old_path.relative_to(P113))])
    secondary=[r for r in rows(old_path) if r["contrast"]=="G101-G100" and r["metric"] in TO_REPORT]
    assert len(secondary)==len(TO_REPORT)
    emit(root/"historical_pra_cross_model_effects.csv",secondary)
    md("D4_Effect_Analysis",f"""
# P115 两候选池上的 D4

{table(("单元","候选","过质量过滤","未过过滤","质量锚点","MaxMin","回退","回退比例"),filters())}

{effect_rows([("selected",c,m) for c in ("B−A","D−C","D4 main") for m in TO_REPORT])}

逐条使用 P111 的同一函数。B、D 中无足够合格项时填回质量排序未入选项。R=3 计所有槽，失败与重复匹配保留。累计 D4 用时在成本页。此阶段沿用 .35 eV/atom P0 过滤，没有在本队列校准。候选评分阶段与选择策略共享，D4 不调用模型。实际枚举时序固定。

### PRA-MLE+C2 的历史跨模型验证

{table(("同池比较","指标","绝对差","95%目标区间","训练 seed 区间"),
  [("G101−G100",NAMES.get(r["metric"],r["metric"]),val(float(r["effect"]),r["metric"],True),
    interval(json.loads(r["ci95"]),r["metric"]),interval(json.loads(r["seed_ci95"]),r["metric"])) for r in secondary])}

原 P113 PRA-MLE+C2 仅作为跨模型支撑，P115 不新增 PRA 或 K2 推理。上述区间属于历史 P113 验证。

[全部滤选与回退日志](../data/test/selection_ledger.csv) · [同池详细结果](../data/test/selected_by_target_seed.csv)。
""")
    md("Interaction_Analysis",f"""
# P115 C2 × D4 交互

交互为 D−C−B+A。两个主效应分别基于另一个因素的两个水平做等权平均。相对差是绝对对比除以对比系数的负向加权参考，简单比较时等于除以对应基线。交互的相对量以 B+C 为分母；解释主要基于绝对差与 CI。

{effect_rows([("selected",lab,m) for lab in ("C2 main","D4 main","Interaction") for m in ("valid","unique_ratio","geometry")])}

以每个目标为簇，先把三训练 seed 同一目标上的效果平均，再重抽目标。三训练 seed 差的 t 区间用于敏感性补报。对三项交互的目标块双侧符号翻转检验使用 Holm，依赖配对差可交换的零假设。总体组合可以因两种方法各自有效而获得收益；三项交互需要分别核查，结论按指标限定。

[逐效应量与 CI](../data/test/effects.csv)。
""")
    ni=[]
    quality_ok={}
    for k in ("B−A","D−C"):
        quality_ok[k]=True
        for m in QUALITY:
            q=x["selected",k,m]
            passed=q["simultaneous_lcb_8"]>=-.02
            quality_ok[k]&=passed
            ni.append((k,NAMES[m],val(q["delta"],m,True),val(q["simultaneous_lcb_8"],m,True),"PASS" if passed else "FAIL"))
    md("Quality_Analysis",f"""
# P115 最终选出质量与护栏

{grid("ABCD",QUALITY)}

{table(("同池差值","护栏","差 pp","同时下界 pp","−2 pp 门"),ni)}

{effect_rows([("selected","D−A",m) for m in QUALITY])}

两候选池各四项同时置信，单侧 Bonferroni .05/8。形成能匹配用冻结 ALIGNN 预测距输入值 ≤0.35 eV/atom；带隙匹配用 ALIGNN 预测距参考带隙 ≤0.50 eV；联合要求同一端点两者均命中。表内均为代理评价，带隙标签只用于评价。D4 的筛分使用另一个 P0 形成能代理。每组 936 槽，缺失结构与预测按失败报。没有对 DFT 稳定性作推断。

[质量账本](../data/test/effects.csv) · [原始代理与结构路径](../data/test/paired_candidate_index.csv)。
""")
    comp=read(root/"composition_audit.json")
    md("Diversity_Analysis",f"""
# P115 结构与组成多样性

{grid(("C0","C2",*"ABCD"),("unique_ratio","geometry","median_pairwise","nearest","geometry_clusters","max_cluster_share","cluster_coverage"))}

{effect_rows([("selected",lab,m) for lab in ("B−A","D−C","D−A") for m in ("unique_ratio","geometry","unique_conditional_geometry","median_pairwise","nearest","geometry_clusters","max_cluster_share")])}

{table(("候选池","固定目标组成数","合理结果覆盖的目标组成","后验发现组成偏离候选"),
 [(z["decode"],z["target_compositions"],z["valid_compositions"],z["composition_changes"]) for z in comp])}

同组成矩阵在固定目标且组成一致的有效端点之间计算。无效槽保留并在固定槽距离中记零。仅有效唯一对的条件几何量另存。结构簇用冻结 0.20 complete-linkage。各单元独立计算跨三训练 seed 的 E3 去重，按不重复的 104 个目标组成分组，再用相同 StructureMatcher 双向阈值去重。未将相同 CIF 多次计入全局唯一数。全局匹配例外/单向情况有 {ev["global_match_warnings"]} 个记录，采用既有双向口径。池内唯一率适用于目标×训练 seed 比较，全局唯一数用于效率口径，两者均单列。

{table(("单元","有效数","池内唯一发生","跨 seed 唯一","跨 seed 唯一率 %"),[
 (v["cell"],v["valid"],v["local_unique"],v["global_unique"],fm(100*v["global_unique_rate"],2)) for v in costs])}

[原 C2 结构指纹](../../P113_pra_k2_d4_triple_combination/data/test/fingerprints.npz) · [新增 C0 指纹](../data/test/fingerprints.npz) · [跨 seed 去重明细](../data/test/global_unique_ledger.csv)。
""")
    md("Compute_Cost_Analysis",f"""
# P115 计算成本

本轮新增持卡 **{gpu:.6f} GPU·h**。先前 C2 缓存池复用，历史训练与历史 GPU 资源分开列示。Pilot 在 {p["host"]} GPU{p["card"]["index"]} 占卡 {p["seconds"]:.2f} 秒。正式在 {c["host"]} GPU{c["card"]["index"]} 占卡 {c["seconds"]:.2f} 秒。两阶段均已释放。CPU 评价在 compute-2，无 CUDA。两次 CPU 冷启动失败日志保留，随后在 compute-2 用 4 个重构 worker 运行，接续过程中没有重生成。

{table(("单元","生成宿主","候选数","GPU采样秒","持卡 GPU·h","请求 P50 / P95 秒","选择 μs/池","合理 CIF/GPU min",
 "合理 CIF/摊销 min","GPU 秒/合理 CIF","GPU 秒/全局唯一 CIF","全局唯一/GPU·h"),
 [(z["cell"],z["decode_host"],z["candidate_requests"],fm(z["sampling_GPU_s"],2),fm(z["allocated_hold_gpu_h"],6),
   f'{fm(z["p50_generation_request_s"],2)} / {fm(z["p95_generation_request_s"],2)}',
   fm(z["selector_us_per_pool"],2),fm(z["valid_CIF_per_GPU_min"],2),fm(z["valid_CIF_per_e2e_min"],2),
   fm(z["gpu_service_s_per_valid"]),fm(z["gpu_service_s_per_unique_global"]),fm(z["global_unique_per_GPU_h"],1))
  for z in costs])}

请求延迟是从候选入队到生成终态。单候选的含 CPU 尾延迟无完整诊断；以完整后端墙钟分摊估计端到端吞吐。C0 采用持卡实测，C2 为原 P113 正式 lease 按 MLE 采样时长比例分摊，包含守卫和中断开销。使用跨 seed、按构型标准化去重后的唯一数计算每 GPU·h 产出。每个部署单元承担完整 K8 计算，研究同池只计一次。D4 的选择秒不含共同重构与打分。跨宿主 C0/C2 时钟只是部署成本量级，不能当作 C2 提速的同机证据。历史 C2 端到端吞吐门未通过，保持原结论。

[逐单元效率](../data/test/compute_by_cell.csv) · [CPU/GPU 账本](../data/test/cost_receipt.json) · [原 C2 吞吐边界](../../P30_constrained_curriculum/reports/P30_parallel_throughput.md)。
""")
    primary=x["pool","C2−C0","valid"]
    fit={}
    for lab in ("B−A","D−C"):
        q=x["selected",lab,"geometry"]
        u=x["selected",lab,"unique_ratio"]
        fit[lab]=q["n"]>0 and q.get("relative") is not None and q["relative"]>=.10 and q["ci95"][0]>0 and q["holm_p"]<.05 and u["ci95"][0]>=0
    c2_gain=primary["delta"]>0 and primary["ci95"][0]>0
    quality_fail=any(x["selected","D−C",m]["ci95"][1]<-.02 for m in QUALITY)
    blocked=(primary["ci95"][1]<=0 or quality_fail)
    result="GO" if c2_gain and fit["D−C"] and quality_ok["D−C"] else ("STOP" if blocked else "CONDITIONAL GO")
    c2distance=x["selected","D−C","geometry"]
    inter=x["selected","Interaction","geometry"]
    qtext={m:x["selected","D−C",m]["simultaneous_lcb_8"] for m in QUALITY}
    raw_n=x["pool","C2−C0","eligible_n"]
    full=x["selected","D−A","valid"]
    interaction_supported=[m for m in ("valid","unique_ratio","geometry") if x["selected","Interaction",m]["holm_p"]<.05 and
                                                    x["selected","Interaction",m]["ci95"][0]>0]
    md("GO_STOP_Decision",f"""
# P115 最终裁决

**{result}。**

1. C2 全池合理 CIF 变化 {val(primary["delta"],"valid",True)} pp，目标 95% CI {interval(primary["ci95"],"valid")}，合格候选/池变化 {val(raw_n["delta"],"",True)}。
2. D4 的多样性门 C0 为 **{"PASS" if fit["B−A"] else "未通过"}**，C2 为 **{"PASS" if fit["D−C"] else "未通过"}**。在 C2 同池相对距离 {fm(100*c2distance["relative"],2,True) if c2distance["relative"] is not None else "—"}%，绝对 95% CI {interval(c2distance["ci95"])}。质量护栏的最低同时下界 {val(min(qtext.values()),"valid",True)} pp，C2 质量 {"PASS" if quality_ok["D−C"] else "未通过"}，C0 质量 {"PASS" if quality_ok["B−A"] else "未通过"}。
3. 完整系统 D−A 的合理 CIF 差 {val(full["delta"],"valid",True)} pp，95% CI {interval(full["ci95"],"valid")}。几何交互 {val(inter["delta"],"",True)}，95% CI {interval(inter["ci95"])}，Holm p {fm(inter["holm_p"],5)}。有证据的正交互指标为 {", ".join(NAMES[m] for m in interaction_supported) if interaction_supported else "目前未确认"}。
4. 固定 K8/R3、104 个原留出固定组成条件和三组历史训练权重。C2 与 D4 可以分别归因；结论范围限于冻结检查点、单一匹配抽样流的 seed 区组和代理指标。端到端速度受跨宿主和旧吞吐边界限制。
5. {"按已封存门槛将 C2+MLE+D4 作为论文完整方法，PRA-MLE+C2+D4 作为跨模型验证，转入撰写。" if result=="GO" else "完整系统的相应结论保持条件性，论文可用已过的子项；保留其他结果和预注册判定。"}

新增 {gpu:.6f} GPU·h。正式核验 {ev["paired_requests"]:,} 对候选请求与 {ev["verified_cif_files"]:,} 个独立 CIF 文件，保持历史 C2 原件。原始池、全部评分、候选、指纹与选择结果可复算。

[机制与统计](P115_C2_Effect_Analysis.md) · [质量护栏](P115_Quality_Analysis.md) · [归档和成本](P115_Compute_Cost_Analysis.md)。
""")
    save(M/"decision.json",dict(status="PASS",verdict=result,c2_pool_gain=c2_gain,d4_diversity=fit,quality=quality_ok,
         positive_interactions=interaction_supported,primary_C2=primary,primary_D4=c2distance,geometry_interaction=inter,
         global_unique=ev["global_unique"],gpu_h=gpu,stop_algorithm_expansion=result=="GO"))
    reports=["Historical_Audit","Protocol","Checkpoint_Verification","Candidate_Pool_Results","C2_Effect_Analysis",
       "D4_Effect_Analysis","Interaction_Analysis","Quality_Analysis","Diversity_Analysis","Compute_Cost_Analysis","GO_STOP_Decision"]
    (H/"README.md").write_text(f"""# P115 · C2 × D4 系统验证

**{result}**。复用 P113 C2，补齐 C0 的固定 104 个目标、三个训练 seed、同 RNG 的 2,496 对候选。D2/D4 共池 K8/R3。新增 {gpu:.6f} GPU·h。

{chr(10).join(f"- [{q}](reports/P115_{q}.md)" for q in reports)}

[正式原始数据](data/test/) · [配对和区间](data/test/effects.csv) · [资源账本](data/test/compute_by_cell.csv) · [复算脚本](src/) · [SHA256SUMS](SHA256SUMS)。
""")
    print("P115",result,"C2",c2_gain,"D4",fit,"quality",quality_ok,"GPU",gpu,flush=True)


if __name__=="__main__":
    import sys
    historical()
    if len(sys.argv)==1 or sys.argv[1]!="history":
        final()
