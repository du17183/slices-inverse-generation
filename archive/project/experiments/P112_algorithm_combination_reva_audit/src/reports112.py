"""Receipts to human-readable reports with coherent resource and evidence scopes."""
from core112 import *

def num(x,dp=4):
    return "NA" if x is None or x=="" else f"{float(x):.{dp}f}"
def pct(x):
    return "NA" if x is None or x=="" else f"{float(x)*100:.2f}%"
def pp(x):
    return "NA" if x is None or x=="" else f"{float(x)*100:+.2f}"
def parse(x):
    return json.loads(x) if isinstance(x,str) and x else x
def ci(x,scale=1):
    x=parse(x)
    return "NA" if not x else "["+", ".join(f"{float(y)*scale:+.3f}" for y in x)+"]"
def tab(cols,x):
    return "| "+" | ".join(cols)+" |\n| "+" | ".join("---" for _ in cols)+" |\n"+"\n".join("| "+" | ".join(str(y) for y in r)+" |" for r in x)+"\n"
def dur(path):
    r=read(path)
    return num(r.get("gpu_h",0),5)
def old_audit():
    p=rows(D/"history/D4_arm_summary.csv")
    p={r["method"]:r for r in p}
    d=p["D4-Fallback"]
    assert abs(float(d["fallback"])*480-525)<1e-10
    ready=D/"history/D4_fallback_strata.csv"
    spans=[r for r in rows(ready) if r["attr"]=="all"] if ready.exists() else []
    f=tab(("K","缺额回退（槽）","R 槽总数","回退率","候选 P0 绝对误差"),[[r["K"],r["fallback"],r["selected_slots"],pct(r["fallback_rate"]),num(r["P0_MAE"])] for r in spans])
    metrics=tab(("方法","合理","形成能命中","带隙命中","联合命中","E3/槽","几何均距"),
        [[k,pct(z["valid"]),pct(z["eform_hit"]),pct(z["gap_hit"]),pct(z["joint"]),pct(z["unique_ratio"]),num(z["geometry"])] for k,z in p.items()])
    md("Historical_Audit",f"""
# 历史核查与试验边界

## P111 D4 原始代码、回退及成本

D2 对通过重构的候选按 NequIP-L P0 的形成能误差排序，Q=exp(−|P0−目标|/.35)。同分由原 draw 序处理。D4 先筛合法、有指纹、有 P0 且误差≤.35 的候选，首个选择质量最高，之后最大化到当前集合的最小距离，通过质量与 draw 决胜。补不满 3 个时沿 D2 在未选中项补齐。主距离沿 P38 的 0.75 RDF 余弦、0.15 元素比例余弦、0.10 每原子体积对数相近度。每目标在三个 RNG 内固定组成、K=8、R=3，全槽计算主距离与双向 E3 去重唯一率。无结构槽的几何贡献计零。合理、形成能命中、带隙参考、联合均由同一后端和独立 ALIGNN 代理获得。

P111 有 480 个块，其中 164 个块完全没有质量合格候选。13/7 个块仅 1/2 个合格。缺口为 164×3+13×2+7×1=525。没有证据显示回退来自算法异常。以下前缀截取敏感性同池、R 不变，按组成元素数、晶系、节点数及条件目标的表是描述性。各组没有独立操作组成分布。
{f}

复算 P111 原始池、追加过滤及回退消融所得：
{metrics}

P111 时钟把 GPU 生成租期分给同 K 请求，共池研究只付一次。部署成本中每种策略支付完整 K。质量/唯一率护栏以目标簇配对，先在三个 RNG 内平均；四护栏两选择方法单侧 Bonferroni。持卡 0.178888 GPU·h 含 C0 支线，三 C2 阶段为 0.171122。历史正式 D4 四护栏同时下界分别为 0、0、−1.32、−1.32 pp。

[候选评分与回退](../../P111_diversity_preserving_generation/src/select111.py#L13) · [距离](../../P38_token_level_diversity_attribution/src/geometry38.py#L41) · [质量线](../../P111_diversity_preserving_generation/reports/P111_Quality_Analysis.md) · [历史复算](../data/history/D4_paired_effects.csv) · [回退分层](../data/history/D4_fallback_strata.csv)。

## 历史训练三线

K2/PRA 的 P89/P91/P92/P93 各自指标、checkpoint 与预算另证。P93 采用同 Seed 四臂，联合率是原条件与合理唯一等约束下的产出，P112 D4 的联合属性为形成能和带隙参考同时命中。两套指标各自保留。

P29 是单 Seed 42、1,847 组锚点、六轮，四组同 1,604,730 个主 Token/463 更新，同 P27 干净初始化。规范模型 vs A2 的替代 NLL 4.781→2.348、C2 合理唯一 21/24→14/24。固定合法随机 A1 的替代 NLL 也在 2.35 附近。P104 从 P17 权重做 D20000 一轮，三训练 Seed、每臂 2,876,001 Token/625 更新。原序训练→REVA 的替代 NLL 3.22262→1.83774（−42.97%），组内方差下降 81.02%，合理唯一变化 −0.33 pp [−3.32,+2.65]。P29 与 P104 都使用原通用词表，但训练初始权重、结构曝光、评价器和队列不一致。P104 原裁决继续 STOP。P112 四臂在同一新锁下单独比较。

[P29 实际配置](../../P29_serialization_cfg/reports/P29_serialization_implementation.md) · [P29 结果](../../P29_serialization_cfg/reports/P29_serialization_pilot.md) · [P104 训练合同](../../P104_equivalence_aware_transformer_pilot/manifests/training_contract.json) · [P104 原结果](../../P104_equivalence_aware_transformer_pilot/reports/P104_final_decision.md)。
""")
    raw=rows(D/"P93_factorial_recompute.csv")
    wanted=[r for r in raw if r["contrast"] in ("average K2 main","average PRA main","次要 · 交互")]
    table=tab(("效应","指标","差 pp","三训练 Seed","Seed 95% CI","配对请求 95% CI"),[
        (r["contrast"],r["metric"],num(r["mean"]),r["seeds"],ci(r["seed_ci"]),ci(r["request_ci"])) for r in wanted])
    md("PRA_K2_Factorial_Review",f"""
# 已冻结 PRA × K2 因子复算

原始三 Seed 共 6,000 请求，全部 500/臂/Seed。核对 ID、生成收据、权重 SHA、原质量记录和冻结预算。沿用 P93 的组级 bootstrap tapes 和原去重定义。K2 主效应取有、无 PRA 时的 K2−无 K2 均值；PRA 主效应同理。交互为组合−PRA−K2+MLE。效果不能替代不同训练时钟下的因果效应。

{table}

ALIGNN 联合的交互为 +0.13 pp，Seed CI [−4.89,+5.16]。两项主效应和交互分开。历史长距引用融合 Top-1 的变化小，PRA 在 K2 上的合法节点概率质量约 +0.19 pp，三 Seed CI [0.15,0.22]；加入 K2 后的 PRA 长引用 Top-1 变化为 −1.82 pp，Seed CI [−2.41,−1.23]。这些教师前缀局部指标不能替代最终结构。各臂按匹配 seed 的相同主标签和更新数训练，K2 另有辅助约 9.138M 标签，每臂每 Seed 主 9.201–9.203M 标签。配对训练 event 和完整 wall 账本保留。没有发起额外训练。

[复算全表](../data/P93_factorial_recompute.csv) · [训练与推理原始输入](../data/P93_source_arm_results.csv) · [P93 端点读出](../../P93_pra_k2_synergy_validation/reports/P93_long_range_reference_analysis.md)。
""")

def combo():
    root=D/"test"; receipt=root/"D4_decision.json"
    if not receipt.exists():
        md("D4_Combination_Results","# D4 组合\n\nH2 尚未交付正式统计。Pilot 和阶段失败分别见 manifests/ 与 logs/。")
        return {}
    r=read(receipt)
    group=rows(root/"D4_arm_summary.csv");f=rows(root/"D4_paired_effects.csv")
    s=tab(("模型","选择方式","合理 CIF","E3/槽","几何","形成能","带隙","联合","均可选数","回退/块"),[
        (z["model"],z["method"],pct(z["valid"]),pct(z["unique_ratio"]),num(z["geometry"]),pct(z["eform_hit"]),
         pct(z["gap_hit"]),pct(z["joint"]),num(z["eligible_n"],2),num(z["fallback"],2)) for z in group])
    p=tab(("比较","指标","差","95% CI（目标块）","同时下界","Seed 95% CI"),
        [(z["contrast"],z["metric"],num(z["delta"]),ci(z["ci95"]),num(z["noninferiority_lcb"]),ci(z["seed_ci95"]))
         for z in f if z["contrast"].endswith(("D4-Fallback-D2",":interaction")) and z["metric"] in
         ("geometry","unique_ratio","valid","eform_hit","gap_hit","joint","fallback")])
    d=read(root/"generation_receipt.json")
    full_path=root/"full_pool_vs_MLE.csv"
    full=tab(("模型 vs MLE","全 K 指标","点差","配对目标 95% CI","Seed 95% CI"),[
        (z["model"],z["metric"],num(z["delta"]),ci(z["ci95"]),ci(z["seed_ci95"])) for z in rows(full_path)
        if z["metric"] in ("valid","geometry","unique_ratio","joint","eligible","P0_mae","eform_mae")]) if full_path.exists() else ""
    anchor_path=root/"D4_anchor_diagnostic.csv"
    anchor=tab(("模型","相同首选项后 MaxMin−随机","点差","95% CI"),[
        (z["model"],z["metric"],num(z["delta"]),ci(z["ci95"])) for z in rows(anchor_path)
        if z["comparison"]=="D4-MaxMin−D4-Random-Anchor" and z["metric"] in ("geometry","unique_ratio","joint")]) if anchor_path.exists() else ""
    t=tab(("训练 Seed","模型","请求","实测墙秒","GPU 峰 byte"),
        [(q["model"]["training_seed"],q["model"]["method"],q["requests"],num(q["wall_s"],2),q["peak_allocated_bytes"]) for q in d["timings"]])
    md("D4_Combination_Results",f"""
# P112 D4 跨既有模型与归因

**K2＋D4 {r['K2']['verdict']}，PRA＋D4 {r['PRA']['verdict']}。**

正式数据 {d['requests']} 个候选，基于 104 个独立条件、3 训练 Seed、三套现成模型。每块每模型只生成 8 个候选，所有选择组交付 3 个槽，缺槽记 0。归因比较过滤前随机、过滤后随机、同合格集 MaxMin 与回退补全。D4-Random 和 D4-MaxMin 的有效槽数在代码上相同，故其几何差含同覆盖下的排序差。原来的 D2 到过滤随机还改变了排序；过滤的单独比较见无过滤随机。

{s}

{p}

交互是 (处理模型 D4−D2)−(MLE D4−D2)。目标重抽和三训练 Seed 区间并列。几何主终点看相对 10% 和配对显著性，质量看固定 −2pp 同时下界，不能据多抽得益。所有选择使用同一模型的冻结合格集合。因果端点错误无法从无参考自由生成反推，声明地址和早期预测取证只用于解释。跨模型候选池的可选数、全 K 有效数及 P0 误差在统计原表，不能以 D4 输出的质量冒充原候选质量。

## 选择前的全候选池

{full}

模型是否改善池依据全 K 分布。不同打分量的区间各自解释。回退率为表内每块回退槽均值除以 3。K2 的结果可能在有效性和几何上同向，在 P0 误差、联合命中和回退上不一致。PRA 的池与输出差亦不能以某单一指针准确率解释。

## 单独拆出首候选影响

{anchor}

这项诊断让两臂都以质量最高者开局，后续在同合格集中随机或 MaxMin。空槽按共同分母记录。也保留对照中无固定首项和固定首项的差，区分初始质量锚点与后续排序。未参与正式放行。

[全池原表](../data/test/full_pool_vs_MLE.csv) · [同首选项诊断](../data/test/D4_anchor_diagnostic.csv)。

## 实耗

{t}

B2 接线冒烟使用每模型 64 条，只检验数值和调度。正式每模型每训练 Seed 为 832 条。每条请求完整保留 Token、终态和代理评分，逐位置全词表 FP32 logits 另存于每模型每 Seed 的首批 208 条与整个冒烟队列。

Pilot {dur(M/'combination_pilot_lease.json')} GPU·h，正式 {dur(M/'combination_test_lease.json')} GPU·h。GPU 有效候选成本包含首次加载及计时插桩，单模型内部对比应支付相同共池而非重复计总账。后端 CPU 时间另查重构及预测收据。

[组别原表](../data/test/D4_arm_summary.csv) · [所有配对和因子效应](../data/test/D4_paired_effects.csv) · [逐目标选择及回退原因](../data/test/D4_selection.json) · [原始生成](../data/test/generated.json) · [结构和 CIF 原索引](../data/test/evaluation/work/endpoint_records.json)。
""")
    return r

def reva_reports():
    summary=D/"reva_training_summary.csv"
    gstat=D/"reva/free_generation_by_seed.csv"
    decision=D/"reva/REVA_decision.json"
    if not summary.exists():
        pilot=M/"H3_pilot_gate.json"
        md("REVA_Training_Results","# REVA 训练\n\n"
            +("Pilot 已通过，正式训练的阶段产物见 data/models 和 logs。"
              if pilot.exists() else "训练 Pilot 等待 H2 完成。正式训练结果尚不可用。"))
    else:
        training=tab(("Seed","臂","步","主监督 Token","替代曝光","CUDA 更新秒","墙秒","选定步"),
                [(r["seed"],r["model"],r["steps"],r["tokens"],r["views"],num(r["train_event_s"],2),num(r["wall_s"],2),r["best"])
                  for r in rows(summary)])
        p=rows(D/"reva_prediction_contrasts.csv")
        nll=tab(("比较","面板","视图","NLL 差","目标 95% CI","Seed 95% CI","调整后 p"),[
            (f"{r['arm']}−{r['baseline']}",r["panel"],r["view"],num(r["delta"]),ci(r["ci95"]),ci(r["seed_ci95"]),num(r.get("holm"),5))
            for r in p if r["metric"]=="nll"])
        overview=rows(D/"reva_prediction_groups.csv")
        vals=[]
        for a in ("A0","A1","A2","A3"):
            for label in ("heldout_structure","seen_unseen"):
                q=[r for r in overview if r["model"]==a and r["method"]==label and r["view"]=="A1"]
                vals.append((a,label,num(sum(float(g["agreement"]) for g in q)/len(q)),
                             f'{sum(float(g["variance"]) for g in q)/len(q):.7g}'))
        stability=tab(("臂","面板","Top-5 重叠","共享合法集合预测方差"),vals)
        md("REVA_Training_Results",f"""
# REVA 公平训练和未见视图

工程 Pilot 的真实损失、梯度及 Token 等值由原收据证明。三 Seed 正式每组主监督按完全相同 tape 和逐 token 长度计算。动态与均衡两轮的实际替代曝光不固定为相同，它们是采样方式的结果。阈值、比较、选步没有根据生成结果修订。训练墙钟、更新事件时间和守卫 GPU·h 三种口径分开。

{training}

## Canonical 与未见视图配对

A0 位是 Canonical。A1 位是原面板替代视图标签。每组 NLL 是序列每 token 平均，再按结构配对。保留三个训练 Seed 估计的区间和目标簇区间。输入到模型的属性保持相同。

{nll}

## 同一结构最终闭合位置

{stability}

Top-5 与方差限于逐对严格相同的合法集合，在 EOS 决策位测量。完整词表 FP32 logits 可从各训练臂的 NPZ 核对。这是序列预测鲁棒性证据。自由生成判定另见下一报告。

[训练均值](../data/reva_training_summary.csv) · [保留点与日志](../data/models) · [逐晶体预测](../data/reva_prediction_groups.csv) · [完整配对](../data/reva_prediction_contrasts.csv)。
""")
    if not gstat.exists():
        md("REVA_Generation_Results","# REVA 自由生成\n\n正式端点评价尚未产出，不据训练曲线、NLL 或历史数据赋予新四组科学结果。")
        return {}
    rows_=rows(gstat);ds=read(decision)
    table=tab(("Seed","臂","请求","合理 CIF","唯一","几何","形成能命中","带隙命中","联合","几何覆盖"),
        [(r["seed"],r["arm"],r["n"],pct(r["valid"]),pct(r["unique_ratio"]),num(r["geometry"]),pct(r["eform_hit"]),
          pct(r["gap_hit"]),pct(r["joint"]),pct(r["cluster_coverage"])) for r in rows_])
    eff=tab(("臂","指标","差 pp","目标 95% CI（pp）","同时下界","Seed 95% CI（pp）"),
        [(a,r["metric"],pp(r["delta"]),ci(r["ci95"],100),pp(r["noninferiority_lcb"]),ci(r["seed_ci95"],100))
          for a,g in ds.items() for r in g["quality"]])
    md("REVA_Generation_Results",f"""
# REVA 三 Seed 自由生成与品质护栏

**A2 {ds['A2']['verdict']}，A3 {ds['A3']['verdict']}。** 每行 312 请求，全部实验 3,744 候选。失败计入分母。固定组成续写使用共同配对抽样、C2/B2、P96及独立 ALIGNN 代理形成能和带隙。联合既包含结构可用也需两项属性阈值命中。

{table}

{eff}

所有自由生成记录保留逐 Token 和终态，每臂首批 156 项另存全词表 logits。保留训练端点两套面板的完整组别 NLL 与 EOS logits。结构级配对、三训练 Seed 差及固定窗口指标原样保留。标准门需要视图鲁棒性与自由端点的非劣效同时成立。达到前者只支撑序列层结论。A1 的比较同时列档，只有胜过固定随机视图才主张动态方式的增量。带隙参考并非输入属性，代理与 DFT 结论严格分开。

[自由生成收据](../data/reva/generation_receipt.json) · [逐目标与几何](../data/reva/free_generation_by_target.csv) · [配对指标](../data/reva/free_generation_effects.csv) · [裁决脚本](../src/reva_stats112.py)。
""")
    return ds

def compatibility(comp,r):
    t=tab(("组合","接口","科学状态"),[
        ("PRA × K2","P93 双因果路径；t+2 走原生主干和共享词表投影","历史交互 +0.13 pp，区间跨零"),
        ("D4 × K2","原 K2 主头、同 B2 固定组成候选池",comp.get("K2",{}).get("verdict","待实测")),
        ("D4 × PRA","PRA 槽位键/状态独立；B2 密集参照与合法 argmax 验证",comp.get("PRA",{}).get("verdict","待实测")),
        ("REVA × K2","从实际所选序列重算 t+2，CPU 72,801 标签全部通过","待 REVA 独立科学门及实验"),
        ("REVA × PRA","声明身份不变，边顺序变换后扫描完整前缀获得合法节点；41,694 标签通过","工程兼容，组合收益留给独立门"),
        ("REVA × PRA × K2","三个机制同时启用需要新假设","本合同不自动执行")])
    md("Algorithm_Compatibility",f"""
# 组合工程与科学边界

{t}

D4 只改变相同模型已经花完的候选池中交付 R 个结果的规则。用同一模型内部的配对差识别它的作用，用跨模型差上差识别交互。模型×候选分布主效应固定 D2 并报告跨两种选择平均，两口径都计算。B2 保持原默认调度与公共 C2，PRA 专用 slot 的声明键和阶段状态随槽重置，原 B0 实验入口继续用于冻结 MLE 路径。预测等价强度限于 CPU/真实 H20 的抽查及同前缀，不外推所有未来 LLM 情景。

REVA 训练按同一结构的不同合法边事件表示重算 next-token 目标。更换视图绝不复用历史 token 位置或节点查询标签。H5 依结果门决定，没有预设两种组合有增益。
[缓存实现](../src/scheduling112.py) · [B2 CPU 核验](../manifests/B2_CPU_gate.json) · [REVA 调度、端点标签](../manifests/REVA_schedule_CPU_gate.json)。
""")

def final(comp,r):
    leases=[read(p) for p in sorted(M.glob("*_lease.json"))]
    count=sum(q["gpu_h"] for q in leases)
    train=sum(q["gpu_h"] for q in leases if q["stage"].startswith(("reva_train","reva_pilot")))
    rest=count-train
    comp_text=", ".join(f"{k} {v['verdict']}" for k,v in comp.items()) or "H2 正式裁决待出"
    reva_text=", ".join(f"{k} {v['verdict']}" for k,v in r.items()) or "H4 正式裁决待出"
    gpu=tab(("阶段","卡","状态","GPU·h"),[
        (q["stage"],q.get("card",{}).get("index","—"),q["status"],num(q["gpu_h"],6)) for q in leases])
    d4=any(v.get("verdict")=="GO" for v in comp.values())
    dyn=any(v.get("verdict")=="GO" for v in r.values())
    notes=("D4 已在另一个模型的共池上跨过全部预注册护栏，作为论文的第二个应用研究贡献最清楚。"
        if d4 else "D4 仍以 P111 的特定模型证据为边界。")
    md("Final_Innovation_Decision", f"""
# P112 研究裁决及论文定位

1. **C2 排第一，保留为领域算法贡献。** 任务特定机制是周期图节点可寻址、动态覆盖预算和 EOS 可行状态。P16 合理结构 +47.7 pp，三训练 Seed 方向一致，串行端到端门未通过。它可以立为生成有效性算法贡献，保留吞吐和多样性局限。通用语法 masking 已有文献。
2. **K2 作为强基线，停止申报独立创新。** 支持部分固定预算下的联合产出。等训练时钟的独立主结果 +0.33 pp、区间宽且 Seed 方向不同。标准目标也与公开工作重合。
3. **PRA-MLE 是更具任务结构的适配。** 有结构产出证据及额外成本，历史融合端点 Top-1 和多属性效果不足以解释稳定净增益。C2 下可以作为结构对照。PRA×K2 旧因子交互未识别为正协同。
4. **D4 组合。** {comp_text}。{notes} MaxMin 本身属于既有子集选择。独立学术价值来自强基线下的跨模型验证、质量和多样性归因，不能称为一种新 Transformer 或通用优化器。
5. **REVA。** {reva_text}。{"通过的独立配置只支持该等价族和任务的实验结论，仍需相对固定随机视图及近邻文献证明调度机理。" if dyn else "保留数据证书与序列层结果。未获独立放行时停止消耗组合训练资源。"}
6. **论文组合。** 首选 C2 结构约束解码与可归因的等预算多样性选择研究。第二部分能否按独立算法创新认定，须与导师明确任务适配的要求。已有交付不支持两项通用原创算法。PRA 适合补机制和消融，K2 适合对照，已有 STOP 的边序一致性训练继续归档。

## 资源

{gpu}

累计 **{count:.6f} GPU·h**，训练（含工程 Pilot）{train:.6f}，推理 {rest:.6f}。各计时均以守卫持卡记账，历史资产和 H0/H1 CPU 不重算 GPU。资源冲突和失败保留原始 JSON。代理结果适用本任务的固定组成条件。

[历史](P112_Historical_Audit.md) · [D4 正式实验](P112_D4_Combination_Results.md) · [REVA 自由生成](P112_REVA_Generation_Results.md) · [近邻文献](P112_Literature_Novelty_Audit.md)。
""")

if __name__=="__main__":
    old_audit()
    d=combo()
    r=reva_reports()
    compatibility(d,r)
    final(d,r)
