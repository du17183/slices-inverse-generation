"""Render the requested P114 reports from the verified, reusable statistics."""
from collections import Counter
from pathlib import Path

import numpy as np

from core114 import *
from stats114 import RATES

CELLS=("G000","G001","G010","G011","G100","G101","G110","G111")
TOP=("D2 (G010−G000)","D4 (G011−G001)","K2 main (PRA off)","K2×D4 (PRA off)")
POOL=("All K, PRA off",)
PRA=("PRA stratum D2","PRA stratum D4","PRA stratum interaction")
NAMES={
 "parsed":"CIF 解析","native":"原生图合法","valid":"合理 CIF","natural_eos":"自然 EOS",
 "complete_prefix":"边界闭合+全覆盖","endpoint_reference_legal":"端点地址合规","eos_decision_legal":"EOS 合规",
 "empty_support":"空支持终止","token_limit":"达到上限","relax":"弛豫标记","unique_ratio":"唯一有效结构率",
 "geometry":"同组成平均成对距离","unique_conditional_geometry":"唯一对的条件距离",
 "median_pairwise":"池内成对距离中位数","nearest":"最近邻距离","angle_geometry":"角度指纹距离",
 "geometry_clusters":"平均几何簇数","max_cluster_share":"最大簇占比","cluster_coverage":"覆盖本池几何簇","e3_coverage":"覆盖本池 E3 类",
 "eform_hit":"形成能代理命中","gap_hit":"带隙参考代理命中","joint":"联合代理命中","eform_mae":"形成能有限项 MAE","gap_mae":"带隙有限项 MAE",
 "h1_top1":"主头 Top-1","h1_c2_top1":"主头 C2 掩码 Top-1","h1_top1_outside":"主头首选在 C2 集外",
 "endpoint_top1":"参考端点主头 Top-1","endpoint_c2_top1":"参考端点掩码 Top-1","eos_recall":"参考 EOS 召回",
 "eos_c2_recall":"参考 EOS 掩码召回","continue_specificity":"参考继续特异度","continue_c2_specificity":"合法可停位的掩码继续特异度",
 "eos_balanced":"EOS 平衡准确率","eos_c2_balanced":"EOS 掩码平衡准确率",
 "h2_top1":"辅助头 t+2 Top-1","h2_top1_outside":"辅助首选在真实中间词后的 C2 集外",
 "eligible_n":"D4 有资格候选/池","generated_tokens":"新生成 token/请求",
}


def table(columns, lines):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |",
                       *["| "+" | ".join(map(str,line))+" |" for line in lines]])


def num(value, d=3, signed=False):
    if value is None or not np.isfinite(value):
        return "—"
    if abs(value)<.5*10**(-d):
        value=0.
    return f"{value:{'+' if signed else ''}.{d}f}"


def display(value, metric, signed=False):
    return num(value*100 if value is not None and metric in RATES else value,2 if metric in RATES else 5,signed)


def interval(values, metric):
    return "—" if values is None else "["+", ".join(display(x,metric,True) for x in values)+"]"


def metric_name(metric,delta=False):
    unit=(" pp" if delta else " %") if metric in RATES else ""
    return NAMES.get(metric,metric)+unit


def body():
    effects={(x["layer"],x["contrast"],x["metric"]):x for x in read(OUT/"paired_statistics.json")}
    arms={(x["layer"],x["arm"],x["metric"]):x for x in read(OUT/"arm_mean_sd_by_seed.json")}
    ci=read(MANIFESTS/"cif_verification.json")
    audit=read(MANIFESTS/"replay_verification.json")
    verify=read(MANIFESTS/"statistics_verification.json")
    identity=read(MANIFESTS/"source_identities.json")

    def effect_table(layer, pairs, metrics):
        result=[]
        for key in pairs:
            for met in metrics:
                x=effects[layer,key,met]
                result.append((key,metric_name(met,True),display(x["effect"],met,True),display(x["seed_sd"],met),
                               ", ".join(display(s,met,True) for s in x["seed_values"]),
                               interval(x["seed_ci95"],met),interval(x["target_ci95"],met)))
        return table(("对比","指标","均差","训练 seed SD","9301 / 9302 / 9303","训练 seed 95% CI","目标 bootstrap 95% CI"),result)

    def means_table(layer, selected, metrics):
        result=[]
        for a in selected:
            for met in metrics:
                x=arms[layer,a,met]
                result.append((a,metric_name(met),display(x["mean"],met),display(x["seed_sd"],met),
                               *(display(x[f"seed_{s}"],met) for s in SEEDS)))
        return table(("组","指标","三 seed 均值","SD",*(str(s) for s in SEEDS)),result)

    def row_table(layer, selected, metrics):
        return table(("组",*(metric_name(m) for m in metrics)),
               [(a,*(display(arms[layer,a,m]["mean"],m) for m in metrics)) for a in selected])

    report("Historical_Audit",f"""
# P114 历史数据与复用范围

【已核查】P113 八单元共用冻结 C2，四个模型各在 9301、9302、9303 的 step 2000 上生成。104 个不同组成条件，每目标每模型每训练 seed 有 8 条请求，按 D2 或 D4 保留 3 个槽。每个模型 2,496 个候选，每个选择单元 936 个槽。四模型共 {audit["candidate_requests"]:,} 个请求，重算 {audit["paired_tapes"]:,} 个跨模型随机 tape，模型之间提示、属性、晶系、组成与抽样位置一致。D2 与 D4 共享同一候选池。本轮不把其输出重复算作新增候选。原 P113 SHA256SUMS 为 `{ci["source_archive_sha256"]}`。[协议](../manifests/analysis_contract.md) · [训练身份及配置](../manifests/source_identities.json) · [配对回放](../manifests/replay_verification.json)。

【已核查】2,496 个选出块从原始池的 8 条重算，选择次序、E3、距离及质量指标和 P113 一致。{len(verify["reproduced_p113_full_pool_estimates"])} 个完整分母候选池效应的点估计和目标区间与 P113 一致。已逐字节核验 {ci["cif_files"]:,} 个原始独立 CIF 文件。{ci["indexed_cif_requests"]:,} 条请求有候选 CIF 路径，{ci["rejected_geometry_checksum_only"]} 条几何拒绝请求仅留原始散列。失败计入请求分母。[请求与 CIF 索引](../data/candidate_c2_replay_and_cif_index.csv) · [唯一文件索引](../data/unique_cif_asset_index.csv) · [重算验证](../manifests/statistics_verification.json)。

P113 的权重、端点指标、配对和 C2 配置均完整。现存数据足以复算全部主要生成与属性指标。这一固定 C2 设计给出 K2 在 C2 下的条件效应。要识别 C2×K2 交互，需要同队列 C2-off 臂。P46 历史上在另一任务和模型组中比较过 C0 与 C2，整体裁决 INCONCLUSIVE。P55 的约束压力交互在控制角色、难度等因素后未通过，不能代替 P113 的 C2-off 反事实。[P46 结论](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P55 约束交互](../../P55_constraint_triggered_mtp/reports/P55_decision.md)。

[原完整八组](../../P113_pra_k2_d4_triple_combination/README.md) · [P113 候选池](../../P113_pra_k2_d4_triple_combination/reports/P113_Candidate_Pool_Analysis.md) · [P113 因子结果](../../P113_pra_k2_d4_triple_combination/reports/P113_Factorial_Interaction_Analysis.md)。
""")
    report("C2_K2_Compatibility",f"""
# P114 C2 与 Parallel K2 兼容性

**兼容。** P93 单独 K2 的 t+1、t+2 使用共享 Transformer 状态 (h_t) 和共享 183 词表投影 (W)。主头对应 (Wh_t)，辅助由额外因果 block (B(h_{{\leq t}})_t) 变换后经 (W) 输出。单独 MLE 的部署接口与 K2 主头一致。P113 明确将 `model.base` 交给 B2，缓存路径末端调用 `base.head`。K2 辅助 block 只在训练及独立 teacher 诊断中调用，C2 在推理时取得主头 logits。[原 K2/MLE 前向](../../P45_advanced_sequence_architecture/src/mtp45.py#L63) · [P93 模型选择](../../P93_pra_k2_synergy_validation/src/combination.py) · [P113 生成入口](../../P113_pra_k2_d4_triple_combination/src/generate113.py) · [B2 主头](../../P107_c2_aware_active_row_scheduling/src/kv_cache_compaction.py#L61)。

### C2 状态和终止

- 状态由头部语法、已声明节点数、边阶段、待配对端点与覆盖位集确定。端点只能指向当前已声明的节点，并且受剩余 token 预算检验。补齐未覆盖节点 (m) 的整边成本下界为 (3\lceil m/2\rceil)。首端、次端、周期 image 阶段分别计入剩余半边成本及新覆盖。这是语法和节点覆盖预算，双向连通、几何可实现性和三维重构由后续检查处理。[B2 掩码](../../P30_constrained_curriculum/src/mask30.py#L32) · [底层图状态](../../../p15_20261122/src/constraints.py#L72)。
- B2 在每一步应用当前 C2 掩码，再以温度 0.9、top-k 50、top-p 0.9 取下一个 token。EOS 只在边界且全节点都已覆盖时允许。空支持时的哨兵与自然 EOS 独立计数。415 的窗口上限可使已闭合前缀在无显式 EOS 时终止。正式数据 {audit["raw_terminals"]["EOS_FINISHED"]:,} 条合规自然结束、{audit["raw_terminals"]["TOKEN_LIMIT"]} 条到上限，0 个空支持哨兵、0 个非法端点、0 个违规 EOS。样本在窗口上限可以闭合到合法前缀，仍按 P113 规则记为未完成输出。[B2 截断和 EOS](../../P108_b2_grouped_prefix_drift/inference/scheduler_interface.py#L118) · [逐步 Replay](../src/replay114.py)。
- 若未来使用多 token 部署，第二个 token 的合法集必须用实际接受第一个 token 后的状态重新计算。保存的 H2 诊断只在真实中间词之后检查合法性，无法代替部署合约。[冻结诊断](../data/teacher_c2_replay_diagnostic.csv)。

### 训练标签、损失和共享梯度

P93 的实际目标为 `0.5*CE(t+1)+0.5*CE(t+2)`，每头按各自非 padding 标签计均值，`ignore_index=-100`。t+2 从 t+1 标签移一位；真实 EOS 是合法标签，EOS 之后的填充无监督。复算三个 seed 各 64,000 例曝光的 tape、t+1/t+2 packed mask 和全部 12 张训练更新日志。20,000 条不同训练例按原语法逐 token 回放全部通过。因此在固定数据上，未发现时间错位、越样本边界或有效期后 padding 监督。2,000 次更新中的实际主辅平均与日志一致。[标签构造](../../P45_advanced_sequence_architecture/src/data45.py#L47) · [CE 和权重](../../P45_advanced_sequence_architecture/src/mtp45.py#L85) · [本轮掩码审计](../data/train_label_audit.json)。

主干与输出投影收到两项梯度，辅助 block 只收到辅助损失。P93 保存合成后训练梯度和特定权重范数，无法从记录恢复每批主辅梯度夹角。P48 的另一批 SLICES K2 探针中，标准权重初始化有 23/32 批共享梯度内积为负，500、1000、2000 步整批探针未见负内积。该现象属于 P48 的批与快照，P93 的实际冲突频率未知。[P93 更新日志语义](../../P93_pra_k2_synergy_validation/src/train93.py#L93) · [P48 梯度实测](../../P48_mtp_auxiliary_task_optimization/reports/P48_gradient_conflict_diagnostics.md)。
""")
    ckpts=rows(OUT/"checkpoint_verification.csv")
    report("Checkpoint_Verification",f"""
# P114 检查点核验

**PASS。** {len(ckpts)} 个权重文件重新计算 SHA256，与 P93 原档案、P113 锁和推理账本逐个一致。各 seed 的四臂共享初始化主干在 P113 step 0 测试中已逐位核验。训练输入冻结为 D20000，所有比较同 seed 共用 tape、数据划分、更新数、优化器及主任务曝光。C2、语法、词表和 P113 运行入口文件一并绑定。历史 GPU 以 B2、FP32 运行，width 20、window 415、T=.9、k=50、p=.9；缓存等价探针最大误差 {max(float(q["cache_maxabs"]) for q in ckpts):.3g}。[权重与配置](../data/checkpoint_verification.csv) · [P113 起点审计](../../P113_pra_k2_d4_triple_combination/manifests/historical_initialization_check.json)。

{table(("训练 seed","模型","步数","主 Token","辅 Token","P113 候选","SHA256"),[(z["training_seed"],z["method"],z["step"],z["tokens"],z["auxiliary_tokens"],z["candidates"],'`'+z["sha256"]+'`') for z in ckpts])}

[源文件 SHA 锁](../manifests/source_identities.json) · [C2 端点回放](../manifests/replay_verification.json)。
""")
    report("K2_Main_Effect",f"""
# P114 K2 主效应与交互

PRA 关闭的 G010−G000 是主要对比。等权平均 D2 与 D4 的 K2 差给出 K2 主效应。K2×D4 为 D4 下 K2 差减去 D2 下 K2 差。已固定 C2，无法估计 C2×K2 的因子交互。

{effect_table("selected",TOP,("valid","eform_hit","gap_hit","joint","unique_ratio","geometry"))}

同候选数量的未筛池对比在最后筛选前计算。

{effect_table("all-candidates",POOL,("valid","joint","geometry","eligible_n"))}

PRA 打开的结果仅供分层佐证。下表每一对都在相同 PRA 状态。

{effect_table("selected",PRA,("valid","joint","unique_ratio","geometry"))}

主要训练单位只有三个。以三条配对差估出的 SD、双侧 α=.05 与 80% 功效近似规划，D2 合理率 MDE 为 {100*effects["selected",TOP[0],"valid"]["seed80_mde"]:.2f} pp，联合命中 MDE 为 {100*effects["selected",TOP[0],"joint"]["seed80_mde"]:.2f} pp。合理率接近 100%，可改善空间很小。该规划只用三个历史 seed 估方差，小效应仍有很大不确定性。目标 bootstrap 的 20,000 次重抽估计固定三组权重下的目标变异，训练 seed CI 单独列出。[全量统计](../data/paired_statistics.csv) · [每组逐 seed 均值和 SD](../data/arm_mean_sd_by_seed.csv)。
""")
    endpoints=rows(OUT/"candidate_c2_replay_and_cif_index.csv")
    total_rows=[]
    for arm in ARMS:
        r=[q for q in endpoints if q["model"]==arm]
        z=Counter(q["terminal"] for q in r)
        total_rows.append((arm,len(r),z["EOS_FINISHED"],z["TOKEN_LIMIT"],sum(int(q["complete_prefix"]) for q in r),
                           sum(int(q["endpoint_n"]) for q in r),sum(int(q["endpoint_bad"]) for q in r)))
    report("Generation_Quality",f"""
# P114 结构、端点与终止

### 全 K 候选池和最终输出

{row_table("all-candidates",ARMS,("parsed","valid","native","natural_eos","complete_prefix","endpoint_reference_legal","eos_decision_legal"))}

{row_table("selected",CELLS,("parsed","valid","native","natural_eos","complete_prefix","endpoint_reference_legal","eos_decision_legal"))}

未筛 K2 合理率从 92.79% 升至 95.11%，三个训练 seed 均正向。原生图合法记录和自然 EOS 完成率没有改善。D2 与 D4 的合理率差都只有 +0.21 pp，提升来自 9302 的 2 个选出槽。原生合法用 P96 已记录的图检查结果，C2 闭合和合同合规则从实际 token 逐位复算。

{effect_table("all-candidates",POOL,("parsed","valid","native","natural_eos","complete_prefix","endpoint_reference_legal","eos_decision_legal"))}

{means_table("selected",CELLS[:4],("parsed","valid","native","natural_eos"))}

### 真实采样与参考动作

{table(("模型","请求","自然 EOS","窗口耗尽","闭合前缀","生成的端点引用","违规端点"),total_rows)}

采样时端点分母为模型实际选出的索引 token，提示给定的首端点排除。采样 EOS 合规分母为实际 EOS 决策，空支持哨兵也计入，达到长度上限属于另一终止原因。对生成结构，存在多个合法后续，因此用参考前缀与已知续词来评估预测准确率。EOS 平衡准确率将参考 EOS 召回和 EOS 已合法但参考仍应继续的位置特异度等权平均。参考分数在 top-k/p 之前计算。

{row_table("teacher",ARMS,("h1_top1","h1_top1_outside","endpoint_top1","endpoint_c2_top1","eos_c2_recall","continue_c2_specificity","eos_c2_balanced","h2_top1","h2_top1_outside"))}

{effect_table("teacher",POOL,("h1_top1","endpoint_c2_top1","eos_c2_recall","eos_c2_balanced"))}

K2 的参考主头端点 Top-1 小幅下降，三个 Seed 同向；这与未筛合理 CIF 略升可以同时成立。EOS 平衡准确率差区间宽。H2 在给定真实中间词后的估计只作为离线诊断。[逐条 CIF 和闭合记录](../data/candidate_c2_replay_and_cif_index.csv) · [参考计数](../data/teacher_c2_replay_diagnostic.csv)。
""")
    report("Material_Property_Analysis",f"""
# P114 属性代理表现

形成能用 ALIGNN 预测距输入形成能 ≤0.35 eV/atom 定义命中。带隙用 ALIGNN 预测距材料参考标签 ≤0.50 eV 定义命中，带隙参考用于评价。联合要求同一端点两项均命中。所有候选/槽都计入命中率分母。D4 选择用 NequIP-L P0 形成能代理，最终评分使用 ALIGNN。属性结论限于冻结代理指标。

{row_table("all-candidates",ARMS,("eform_hit","gap_hit","joint","eform_mae","gap_mae"))}

{row_table("selected",CELLS,("eform_hit","gap_hit","joint","eform_mae","gap_mae"))}

{effect_table("all-candidates",POOL,("eform_hit","gap_hit","joint"))}

{effect_table("selected",TOP,("eform_hit","gap_hit","joint"))}

未筛 K2 盘中联合命中 +2.00 pp，三个 seed 为正。这一优势进入 D2 后为 +0.43 pp，进入 D4 后为 −0.11 pp，训练 seed CI 都跨零。形成能变化与带隙参考变化方向不同，D4 下带隙三个训练 seed 都下降，区间仍包含零，质量没有建立普遍提升。[逐 seed 指标](../data/arm_mean_sd_by_seed.csv) · [逐目标选出记录](../data/selected_by_target_seed.csv)。
""")
    report("Diversity_Analysis",f"""
# P114 候选池与最终几何多样性

{row_table("all-candidates",ARMS,("unique_ratio","geometry","unique_conditional_geometry","nearest","geometry_clusters","max_cluster_share"))}

{row_table("selected",CELLS,("unique_ratio","geometry","nearest","geometry_clusters","max_cluster_share","cluster_coverage","e3_coverage"))}

{effect_table("all-candidates",POOL,("unique_ratio","geometry","unique_conditional_geometry","nearest","geometry_clusters","max_cluster_share","eligible_n"))}

{effect_table("selected",TOP,("unique_ratio","geometry","cluster_coverage"))}

同组成条件固定。主距离为所有候选/所选槽的平均成对结构指纹距离，失败槽的距离记零。仅唯一结构的条件距离仍不确定，因此未筛池主距离的变化亦可能反映有效率提高。E3 按 P113 双向 StructureMatcher 分组，几何簇用原池 complete linkage 0.20。未筛全池覆盖自身几何簇是恒等项，信息体现在簇数量、最大簇和选择后的覆盖率。D4 下唯一有效率 82.16%→82.48%，K2×D4 的距离交互区间宽，未辨识增量。[完整原始指纹](../../P113_pra_k2_d4_triple_combination/data/test/fingerprints.npz) · [原池重算](../data/raw_pool_by_target_seed.csv)。
""")
    tr=rows(OUT/"training_resources.csv")
    train=dict()
    for a in ARMS:
        ar=[r for r in tr if r["model"]==a]
        train[a]=dict(main=sum(int(r["main_tokens"]) for r in ar),
                      aux=sum(int(r["auxiliary_tokens"]) for r in ar),
                      params=int(ar[0]["parameters"]),updates=sum(int(r["updates"]) for r in ar),
                      event=sum(float(r["cuda_update_s"]) for r in ar),
                      held=sum(float(r["gpu_hold_h"]) for r in ar),
                      wall=sum(float(r["train_full_clock_s"]) for r in ar),
                      train_loop_ms=float(np.mean([float(r["training_loop_ms_per_update"]) for r in ar])))
    tm,tk=train["MLE"],train["K2"]
    ud=100*(tk["event"]/tm["event"]-1)
    hd=100*(tk["held"]/tm["held"]-1)
    pd=100*(tk["params"]/tm["params"]-1)
    history=[x for x in read(OUT/"historical_budget_differences.json") if x["metric"]=="alignn_joint_pp"]
    cells={i["group"]:i for i in rows(TEST/"eight_cell_summary.csv")}
    report("Compute_Cost",f"""
# P114 资源与公平预算

本轮 **0 GPU·h**。以下为冻结 P93 训练和 P113 推理的不同账本。

{table(("模型","三 seed 更新","主标签","辅助标签","合计标签","训练参数","CUDA 更新 s","CUDA ms/步","循环 ms/步","完整时钟 s","训练持卡 GPU·h"),
       [(a,q["updates"],q["main"],q["aux"],q["main"]+q["aux"],q["params"],num(q["event"],2),
         num(1000*q["event"]/q["updates"],2),num(q["train_loop_ms"],2),num(q["wall"],2),num(q["held"],6))
        for a,q in train.items()])}

{table(("训练 seed","方法","主标签","辅助标签","CUDA ms/步","循环 ms/步","持卡 GPU·h"),
       [(r["seed"],r["model"],r["main_tokens"],r["auxiliary_tokens"],num(float(r["cuda_ms_per_update"]),2),
         num(float(r["training_loop_ms_per_update"]),2),num(float(r["gpu_hold_h"]),6)) for r in tr if r["model"] in ("MLE","K2")])}

固定步数的 K2 比 MLE 多 {tk["aux"]:,} 个未来标签、{tk["params"]-tm["params"]:,} 个训练参数（+{pd:.2f}%）。CUDA 更新事件累计 +{ud:.2f}%，训练持卡 +{hd:.2f}%。训练 CUDA 时间和持卡时间分别记录。实际包含不同历史卡及账户状态，参数规模和多一项监督是确定差异。P113 控制主任务曝光与更新数，比较的效应包含 K2 训练配置整体的变化。等总标签预算与等训练时间不能从该对比推出。

### 历史等预算面板各自复核

{table(("来源","预算","ALIGNN 联合差 pp","各 seed 差 pp","训练 seed 95% CI"),
       [(x["study"],x["budget"],num(x["effect"],2,True),
         ", ".join(num(v,2,True) for v in x["seed_differences"]),
         "["+", ".join(num(v,2,True) for v in x["seed_ci95"])+"]") for x in history])}

P93 的 updates 为固定步 2000，tokens 为 200 万主标签，clock 为约 120 秒完整训练时钟。P83 B1 固定更新、B2 固定 200 万主标签、B3 固定约 60 秒同步 CUDA 更新时钟。两套历史面板与 P113 固定组成场景分别统计，使用各自的联合产出定义。两个时间匹配面板的置信区间均跨零。

### P113 推理成本

{table(("选出组","原候选","有效/唯一","生成 GPU s","服务延时均值 s","服务延时 p95 s","合理 CIF/GPU min","合理 CIF/管线 min","唯一 GPU s/个","唯一 CIF/分摊 GPU·h"),[
       (g,q["candidates"],f'{q["valid_n"]}/{q["unique_n"]}',num(float(q["gpu_service_wall_s"]),2),
        num(float(q["conditional_mean_request_service_latency_s"]),2),num(float(q["conditional_p95_request_service_latency_s"]),2),
        num(float(q["reasonable_cif_per_gpu_min"]),2),num(float(q["reasonable_cif_per_amortized_pipeline_min"]),2),
        num(float(q["unique_gpu_s_per_cif"]),4),num(float(q["unique_cif_per_allocated_lease_gpu_h"]),1))
       for g,q in cells.items()])}

服务延时以候选请求为分母。GPU s/唯一用采样窗口时间计量。分摊持卡包括初始化、停止段、中间诊断。管线速率用 P113 共享 CPU 后端时钟按提交请求分摊的估计。每个可独立部署的配置承担自己的完整 8 候选池，真实工程持卡账本不会对 D2/D4 重复收费。compute-2 GPU1 正式持卡 0.355986 GPU·h，Pilot 0.054217 GPU·h。MLE 和 K2 推理都只用主头，观测服务时钟接近，属于该共享环境和样本长度分布。P113 第一段守卫中止前采样秒为逐块日志数值，精度 0.01 秒，部分峰值仅在续接段存档。

[逐 Seed 训练账本](../data/training_resources.csv) · [逐 Seed 推理](../data/inference_resources_by_seed.csv) · [逐 Seed 历史预算面板](../data/historical_budget_panel.csv) · [P113 GPU 和 CPU 账本](../../P113_pra_k2_d4_triple_combination/reports/P113_Compute_Cost_Analysis.md)。
""")
    main=effects["selected",TOP[0],"valid"]
    d4=effects["selected",TOP[1],"joint"]
    raw=effects["all-candidates",POOL[0],"valid"]
    report("GO_STOP_Decision",f"""
# P114 裁决

**CONDITIONAL GO，保留 K2 作训练增强对照。默认系统沿用 MLE 或 PRA-MLE 主干配合 C2 和 D4。**

1. **兼容性通过。** K2 推理主头使用 C2 的原状态机与原词表，完整回放有 0 个违规端点及 EOS 决策。
2. **K2 的收益出现在全候选池。** 合理 CIF {display(raw["effect"],"valid",True)} pp，训练 seed 95% CI {interval(raw["seed_ci95"],"valid")}，三个 seed 同向；联合代理命中 +2.00 pp。这是等更新、等主标签的实测差异。
3. **最终选出结构的收益尚未确认。** D2 和 D4 的合理 CIF 都只增加 {display(main["effect"],"valid",True)} pp，训练 seed 区间 {interval(main["seed_ci95"],"valid")}。D2 形成能代理命中 +1.18 pp，带隙参考 −1.07 pp，联合 +0.43 pp。D4 联合 {display(d4["effect"],"joint",True)} pp。最终阶段这些属性差的训练 seed CI 均含零。
4. **候选分布可能改变。** 未筛唯一率 +2.92 pp、固定槽距离 +0.00530，两个训练 seed 区间均含零。D4 后唯一率增量 +0.32 pp，K2×D4 距离交互 +0.00314，区间跨零。EOS 与参考端点预测也缺少正向机制证据。C2×K2 在本数据中不可识别。
5. **额外计算明确，最终回报不确定。** K2 的训练 CUDA 更新时钟多 {ud:.2f}%，相同 C2 下的推理延时接近。P93/P83 的等时预算联合命中区间均含零。
6. **历史证据已闭合。** 12 权重、8 单元、配对随机流和 CIF 均核验，主指标可恢复。0 GPU·h，全部结果由历史原件复算。

{table(("配置","推荐等级","定位"),[
 ("C2+MLE","A · 默认基础生成","结构约束主线与成本清楚的强基线，可直接接 D4"),
 ("C2+K2","B · 训练增强对照","报告全候选池改善，最终收益和等时可迁移性未确认"),
 ("C2+K2+D4","B · 可选系统对照","支持 D4 在该模型上运行，K2 对最终端点的增量未过证据门"),
 ("C2+PRA-MLE+D4","A · 保留系统展示","P113 较简洁的联合对照，D4 的等候选预算多样性证据明确")])}

最低复杂度的完整实现为 C2+MLE+D4，PRA-MLE+D4 可作为 D4 跨模型复验。核心贡献保持 C2 与 D4。训练和属性结论限于固定组成、三个训练 seed 与已冻结代理。[候选及最终结构](P114_Generation_Quality.md) · [因子效应](P114_K2_Main_Effect.md) · [成本](P114_Compute_Cost.md)。
""")
    docs=("Historical_Audit","C2_K2_Compatibility","Checkpoint_Verification","K2_Main_Effect","Generation_Quality",
          "Material_Property_Analysis","Diversity_Analysis","Compute_Cost","GO_STOP_Decision")
    (ROOT/"README.md").write_text(f"""# P114 · C2 × K2 增量审计

**CONDITIONAL GO。** K2 与 C2 兼容，未筛合理 CIF +2.32 pp，最终输出只增加 +0.21 pp。默认 C2+MLE，D4 的模型扩展示例保留 PRA-MLE+D4。P114 全程 CPU，使用 P113 的 9,984 个候选、12 个 checkpoint，重新核验 {ci["cif_files"]:,} 个 CIF 文件。

{chr(10).join(f"- [{d}](reports/P114_{d}.md)" for d in docs)}

[全部配对效应](data/paired_statistics.csv) · [分训练 Seed](data/arm_mean_sd_by_seed.csv) · [CIF 索引](data/candidate_c2_replay_and_cif_index.csv) · [训练与推理成本](data/training_resources.csv) · [审计源码](src/) · [SHA256SUMS](SHA256SUMS)。

以固定环境 CPU 重算可运行 `bash src/reproduce.sh`。P113 原件和软件环境保持只读。
""")
    save(MANIFESTS/"decision.json",dict(status="PASS",verdict="CONDITIONAL GO",adopt_k2_as_default=False,
         default_base="C2+MLE",default_d4="C2+MLE+D4",additional_example="C2+PRA-MLE+D4",k2_role="training comparator",
         capability="C2 main-head compatibility",c2_k2_interaction="not identifiable with fixed C2",
         raw_reasonable_effect=raw,final_d2_reasonable_effect=main,final_d4_joint_effect=d4,
         additional_gpu_h=0,training_cuda_overhead_pct=ud,complete_source_coverage=True))
    print("All requested reports and decision rendered",flush=True)


if __name__=="__main__":
    body()
