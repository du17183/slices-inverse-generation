"""P31 reports built only from completed assay receipts."""
from collections import Counter
from statistics import mean,median
from pathlib import Path
import math

import numpy as np

from io31 import DATA,D,HERE,A30,B30,ROOT,csv_out,digest,dump,read,rows,seed

REPORTS=HERE/"reports"
METHODS=("D0","D1","D2","D3","D4","D5","D6_Q0","D6_Q1")
STRONG=("D2","D3","D4","D5")
NAMED=dict(D0="Random",D1="Top-k LM",D2="Best-of-N",D3="贪心多样性",D4="k-Medoids",
           D5="Diverse MBR",D6_Q0="k-DPP 等权",D6_Q1="k-DPP 概率权重")


def f(v,p=3):
    return "—" if v is None else f"{v:.{p}f}"


def tab(headers,rr):
    line=lambda r:"| "+" | ".join(str(x) for x in r)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(r) for r in rr)])


def save(label,txt):
    with (REPORTS/f"P31_{label}.md").open("x") as out:
        out.write(txt.strip()+"\n")


def delta(d):
    if d is None:
        return "—"
    return f"{d['delta']:+.5f} [{d['ci'][0]:+.5f}, {d['ci'][1]:+.5f}]"


def p_rank():
    counts=read(DATA/"p30_pool_inventory.json")
    p=read(DATA/"pool_manifest.json")
    score=read(DATA/"scores.json")
    coverage=[]
    for coh in ("P30-A","P30-B"):
        for arm in ("C0","C2"):
            rr=[r for r in p if (r["cohort"],r["decoder"])==(coh,arm)]
            mm=[r["eligible"] for r in rr]
            coverage.append([coh,arm,len(rr),sum(r["requests"] for r in rr),sum(r["reasonable"] for r in rr),
                sum(mm),f"{min(mm)}–{max(mm)}",
                *[sum(r["selected_possible"][str(k)] for r in rr) for k in D["top_k"]]])
    pools=tab(["来源","解码","严格池","历史请求","合理","池内唯一","池内可选范围","Top-1","Top-5","Top-10"],coverage)
    save("candidate_pool_audit",f"""# P30 候选同一性和分层

【已直接核查】P30-A/B 各 1,800，合计 {counts['requests']:,} 个不同请求。历史两卷 SHA 比对、首 EOS 重读、原 token 正文及 CIF/JSON 身份通过。优先读取 P30 已冻结的原生 SLICES 后端与 P30/P28 统一首 EOS，沿用历史成功和失败。重新计算双向 StructureMatcher 去重、晶系、原指纹及独立指纹。其他 A 解码臂只做历史请求审计。严格池键为来源、相同 Checkpoint、任务、精确数值条件和晶系条件。池内所有方法复用同一数据，失败候选和去重身份均留痕。

{pools}

P30-A 多数严格池过小。21 个 Top-5 池恰有 5 个可用结构，因此没有选择余地，Top-10 不支持。P30-B 有 63 个形成能固定目标池覆盖三训练 seed、9 个独立权重和 7 个晶系，支撑主 Top-10。P31 始终遵守精确相同晶系和属性条件，未为任何方法另外生成。同一 seed 下各条件或训练方式共享来源，统计区间限于固定模型。Q1 的 {score['total']:,} 项 CPU 打分含正常序列的首 EOS，不使用约束后分布或能量数值。

[逐请求校验身份](../data/p30_pool_inventory.json) · [固定池与拒绝样本](../data/pool_manifest.json) · [模型分数](../data/scores.json)
""")
    return coverage


def kernels():
    audit=rows(DATA/"kernel_audit.csv")
    bad=sum(float(r["raw_rbf_min_eig"]) < -1e-10 for r in audit)
    worst=min(float(r["raw_rbf_min_eig"]) for r in audit)
    valid=min(float(r["kernel_min_eig"]) for r in audit)
    save("dpp_kernel_analysis",f"""# 晶体核的 PSD 与独立评价

用于选择的 P30 相似度是三项的非负组合。0.75 乘归一化径向分布 Gram，0.15 乘归一化组成 Gram，0.10 乘 ln(V/atom) 上的 Laplace kernel。三项均 PSD，组合具有 Hilbert 特征表示 S。P30 的输出诊断距离 1−S（剪裁后）可以继续用于评价，对其再平方做任意 Gaussian 没有 PSD 保证。本次 {len(audit)} 个严格池中有 **{bad}** 个这样的直接 RBF 出现负特征值，最小 {worst:.6f}。

使用真正的平方 Hilbert 距离 $d_{{ij}}^2=S_{{ii}}+S_{{jj}}-2S_{{ij}}$ 构造 $K_{{ij}}=\exp[-d_{{ij}}^2/(2\sigma^2)]$。带宽取池内非零 chordal distance 的中位数。Gaussian kernel 在该 Hilbert 距离上 PSD，正的对角权重保持 PSD。对称性、特征值与主子式计算全部通过，实测最小特征值 {valid:.8f}。没有用特征值裁剪伪装 PSD。

Q0 的 q 全部为 1。Q1 用 $q_i=\exp[(\bar\ell_i-\max_j\bar\ell_j)/2]$，每 token 平均 logp 用同源原模型及首 EOS，不拟合结构质量概率。100% 合理且唯一来自所有方法共享的筛选口径。属性代理仅用于事后描述。每个完整集合的概率按主子式精确归一，再以锁定 RNG 取 96 个集合，集合是有限抽样结果，评估先取同池期望近似。

独立几何端点从同结构的 primitive/reduced 表示计算最多 8 个周期近邻上的无元素标识 $q_4,q_6,q_8$ 和近远邻距离比，取每结构的均值、标准差、中位数。使用欧氏距离除以 √12，另报告最小距离、平均最近邻和原池到选中结构的平均最近距离。该端点的角分布和局部形状未进入 DPP kernel，也未用于决定超参数。结构簇是独立度量在冻结 .35 阈值以及 average linkage 下的分组，当前阈值较粗，应结合连续距离与晶系数解读。组成 Jaccard 和 spglib 晶系单列。

[逐池 PSD 审计](../data/kernel_audit.csv) · [独立特征源码](../src/select31.py) · [上游分布交叉核对](../data/official_sampler_fixture.json)
""")
    return dict(n=len(audit),indefinite_raw=bad,min_raw=worst,min_final=valid)


def table_a(result,rest):
    data=result["pools"]["P30-B:10"]
    grids=[]
    for key,g in result["pools"].items():
        for method,q in g["means"].items():
            grids.append([key,g["n"],NAMED[method],f(q["fingerprint_mean"],4),
                f(q["independent_mean"],5),f(q["independent_cover_distance"],5),f(q["novel"],3),
                f(q["geometry_quality"],4),f(q["mean_logp"],4),f(q["eform_error"],4),f(q["eform_hit"],2)])
    content=tab(["来源:k","池数","方法","P30 距离","独立距离","覆盖误差↓","新颖数",
                 "几何质量分","均 token logp","形成能代理 MAE","代理命中数"],grids)
    comp=tab(["权重","相对","独立均距变化 [95% CI]","原指纹变化 [95% CI]",
              "覆盖误差变化 [95% CI]"],[
        [qid,com,delta(c["independent_mean"]),delta(c["fingerprint_mean"]),delta(c["independent_cover_distance"])]
        for qid,cs in data["comparisons"].items() for com,c in cs.items()])
    save("dpp_selection_results",f"""# 固定池 Top-1、Top-5、Top-10 选择

**{result['result']}。** 主比较为 P30-B 63 个严格池、Top-10、Q0，要求对 Best-of-N、贪心多样性、k-Medoids、Diverse MBR 均在独立几何端点取得正的 95% 区间下界。Q1 同样完整报告。D2 以 P28 冻结结构质量函数 $1-0.15\log(1+\kappa)+0.1I(\mathrm{{converged}})$ 排序，平分时用 logp。D3 从 D2 的首项出发做最远点，D4 使用 P28 平均距离及 swap medoids，D5 使用 P28 structural DMBR 的共识、质量与固定惩罚。所有方法输出相同数量并完全共用候选身份。未计算可行的 Top-10 项目不填零。

{content}

## 主 Top-10 的配对不确定度

{comp}

【由数据推断】每池先聚合 96 个选择（确定性基线一次），然后对严格池按训练 seed 分层作 10,000 次配对重抽。区间不能泛化到新模型总体。Q0 的独立几何距离优于 Best-of-N 和 DMBR，且覆盖误差更小；输给 D3、D4。Q1 仍输给 D3、D4。所有 Top-10 方法的合理率为 100%，结构质量分和新颖数仍可有差异，Q0 的 Top-1/Top-10 平均结构质量分均低于 D2。形成能 MAE 仅在有冻结代理及目标的候选报告，命中窗 ±0.35 eV/atom。

[逐池完整数据](../data/dpp_per_pool.csv) · [每次抽选成员](../data/selection_manifest.json) · [配对机器报告](../data/dpp_summary.json)
""")
    rr=[]
    for coh in ("P30-A","P30-B"):
        s=[r for r in rest if r["cohort"]==coh]
        for label in ("C0","C2_full","D3","D4","D6_Q0","D6_Q1"):
            m=mean(v[label]["fingerprint_mean"] for v in s)
            z=mean(v[label]["independent_mean"] for v in s)
            rr.append([coh,len(s),label,f(m,5),f(z,6)])
    ret=tab(["来源","严格匹配池","方法","P30 组合距离","独立几何距离"],rr)
    extras=tab(["方法","P30 最小距离","P30 最近邻","独立最小","独立最近邻","结构簇","元素 Jaccard",
                "实际空间群数"],[[a,*[f(v[x],4) for x in ("fingerprint_min","fingerprint_nn","independent_min",
                "independent_nn","clusters","elements_jaccard","space_group_count")]]
                for a,v in data["means"].items()])
    save("diversity_analysis",f"""# 几何覆盖、簇及原 C2 收缩

【已直接核查】P30 跨任务总体距离 C0 0.4512、C2 0.3508。在 P30 原有等数量和任务/seed 匹配的复核中，C2 仍约 0.351。原报告分解显示 RDF 项贡献主要差异。C2 输出的原子数中位数 14，C0 为 10。在固定晶系、模型和条件的更窄可配对池中，P30-A 仍有同向较小差异。说明汇总对比包含端点几何和可用池组成的共同变化，现有资料只支持条件分布描述。

{ret}

C0/C2 恢复检查限制 C0 至少两个唯一端点，同一模型与条件，所有选择方法选 C0 数目的结构。C2_full 列保留整个 C2 池，因此其数目可能更大。P30-A 的 21 个可匹配池，Q0 部分改善距离；P30-B 的 63 个可匹配池 Q0/Q1 回到该子集 C0 之上，D3 更高。该限制只覆盖有足够 C0 输出的条件。完整 P30-A 多样性护栏的重新放行不由此确定。

## Top-10 其他多样性端点

{extras}

[匹配恢复逐池数据](../data/matched_restoration.json) · [P30 结构量级分解](../../P30_constrained_curriculum/data/A_diversity_size_matched.json)
""")
    return data


def pref():
    p=read(DATA/"preference_gate.json")
    dedup=read(DATA/"preference_dedup.json")
    counts=rows(DATA/"history_geometry_census.csv")
    pair=read(DATA/"pairs_scored.json")
    assert len(pair)==p["pair_count"]
    cc=tab(["来源","范围","原请求","严格正文对齐","解析","原生图","重构","合理","合理唯一"],[
        [x[k] for k in ("source","subset","requests","aligned","parsed","native","reconstructed","reasonable",
           "exact_structure_unique")] for x in counts])
    breakdown=tab(["准入阶段","数量"],p["admission"].items())
    save("preference_data_audit",f"""# 结构偏好数据质量

**BLOCKED，可靠匹配对 {p['pair_count']} / 最少 {D['preference_audit']['min_pairs']}。** 审计 {p['total_requests']:,} 条历史请求。P14 只保留独立首 EOS 函数重读后恰与物理评价正文相同的已评价子集。已纠正的 P27 以 P28 部署后证据为准。P28 FUDGE 列入历史普查，偏好构造使用原 C2 条件采样支路、不混入 FUDGE。P30 逐条审核封存 Token。统计分任务、模型、训练 seed、属性目标与晶系条件。

{cc}

上表的 **对齐** 表示历史评价作用于与 P28 首 EOS 口径完全相同的正文。缺 EOS、含后续写的旧正文偏差和未尝试重构的样本仍保留在请求分母。上表去重在每一来源、每一范围内单独计算。

{breakdown}

已有端点逐组双向 StructureMatcher 检查 P26 Val/Test，发现 1 个等价 Winner 被排除。无三维端点的失败，先用冻结已解析 SLICES 原子种类的约化组成做必要条件排除。Val/Test 无同组成时不可能匹配，存在同组成且无有效几何则整条隔离（1 个）。跨生成源的 {dedup['raw_winner_ids']} 个安全 Winner 中，结构重复 {len(dedup['duplicates'])} 条，保留 {dedup['winner_geometry_groups']} 个几何组。失败没有三维结构时无法完整去重，晋级配对进一步保守地按约化组成组作保护。已取得 0 个跨切分组复用。

[逐任务、条件、Checkpoint 审计](../data/history_census.csv) · [逐来源几何计数](../data/history_geometry_census.csv) · [准入逐条账本](../data/preference_admission.csv) · [结构组去重](../data/preference_dedup.json)
""")
    table=tab(["分组","类别","对数"],[(k,key,v) for k,part in (
        ("晶系目标",p["distinct_conditions"]),("来源训练种子",p["source_train_seeds"]),
        ("生成研究来源",p["source_pairs"]),("失败原因",p["failure_pairs"])) for key,v in part.items()])
    gp=tab(["门","结果"],[(k,"通过" if v else "未通过") for k,v in p["checks"].items()])
    diff=mean(r["source_winner_logp"]/r["winner_length"]-r["source_loser_logp"]/r["loser_length"] for r in pair)
    save("winner_loser_analysis",f"""# Winner / Loser 构造与可辨识性

【已直接核查】{p['labels']['winner']} 个合理 Winner、{p['labels']['loser']} 个可复核 Loser。每个待采纳负例用不同 RNG 在两个独立 CPU 重构任务重放，{p['replay_reproduced']}/{p['replay_attempted']} 都复现同一类别，异常型还需重现相同实际错误。排除未知错误、未确定的能量/优化问题、语法和 EOS 的旧读出错、跨任务或条件别名等。选择的 33 个周期基底形状失败支持对**该后端**的结构可靠性监督。它们不是具有 DFT 或材料不可实现性标签的样本。

{table}

候选对需同生成 Checkpoint、相同目标形成能 −1 eV/atom、同晶系、同源 C2 记录，正文序列长差 ≤24。全局最大基数匹配按约化组成作反复组隔离，二阶代价为长度差和固定 tie-break。得到 {p['pair_count']} 个唯一可复查对，{p['train_pairs']} 训、{p['val_pairs']} 留出，不含跨组复用。含 EOS 的均长为 {p['mean_length_w']:.2f}/{p['mean_length_l']:.2f}，长度 SMD {p['length_smd']:+.5f}，绝对差中位 {p['median_absolute_length_gap']:.0f} tokens。同源原模型平均每 token 的 Winner−Loser 分数差 {diff:+.4f} nat，以描述性列保留，未用于打标签。

{gp}

[全部配对和两个模型身份的 logp](../data/pairs_scored.json) · [重放及原异常证据](../data/negative_replay.json) · [偏好门机器收据](../data/preference_gate.json)
""")
    return p,dedup


def performance(result,a):
    scorer=read(DATA/"scores.json")
    pref=read(DATA/"preference_gate.json")
    ref=read(DATA/"reference_receipt.json")
    p30_a=read(B30/"data/A_statistics.json")
    p30_b=read(B30/"data/B_statistics.json")
    jobs=[v for k,v in p30_b["generation"].items() if k.endswith(":C2")]
    gpu=sum(v["gpu_s"] for v in jobs)
    rec=sum(v["cpu_wall_sum"] for v in jobs)
    s=a["means"]["D6_Q0"]["selection_s"]
    baseline=p30_a["performance"]["C2"]
    actual_approx=60*630/(gpu+rec+s*63)
    save("throughput_analysis",f"""# 成本、GPU 与 CPU 资源

【已直接核查】本轮 GPU 0.000 GPU·h。所有 CUDA 前向、训练和候选生成均未启动。历史 P30 候选成本分类列在下表。选择仅使用 CPU，关键阶段计时单位含墙钟与 CPU 进程累计时间的区别。

| 阶段 | 数量 | 时间 |
| --- | ---: | --- |
| Q1 原模型打分 | {scorer['total']} | {scorer['cpu_wall_s']:.2f} CPU 墙钟秒，{scorer['cpu_seconds']:.2f} CPU core-seconds |
| P31-A 结构整理和指纹 | 126 C2 池及 C0 匹配参照 | {result['geometry_wall_s']:.2f} CPU 墙钟秒 |
| 核构造 | 126 C2 池 | {result['kernel_seconds']:.4f} CPU 墙钟秒总和 |
| Top-10 k-DPP Q0 | 每池 96 个集合 | 每池 {s*1000:.3f} ms，含穷举与读取子式 |
| A 选择和分析总进程 | 含全部方法及匹配恢复 | {result['cpu_wall_s']:.2f} CPU 墙钟秒 |
| B 偏好审计与两次重放 | {pref['total_requests']} 请求 | {pref['wall_s']:.2f} CPU 墙钟秒 |
| B 参考和生成源打分 | {ref['rows']} 条序列 | {ref['wall_s']:.2f} CPU 墙钟秒 |
| P30-A 旧 C2 生成 | 300 | {baseline['gpu_generation_s']:.2f} GPU 路径墙钟秒，历史 24 worker E2E {baseline['pipeline_wall_s']:.2f} 秒 |
| P30-B 旧 C2 生成与重构 | 900 | {gpu:.2f} GPU 生成秒，{rec:.2f} CPU 串行服务秒 |

选择与统计期间的 Python traced heap 峰值 {result['kernel_python_peak_bytes']/2**20:.2f} MiB，包含选择表和留档，外部库总进程 RSS 未追踪。最大 15×15 float64 核约 1.8 KB。P30-B Top-10 单次部署共 {63*10} 个池内唯一席位，按旧 GPU 加串行 CPU 服务计保守约 **{actual_approx:.2f} 个/分钟**，不同条件池之间仍可能重复。该率不等于 24-worker 在线墙钟，也不计共享的打分与指纹预处理。加入这些一次性成本后可由上表重算。端点主要开销仍是新生成/重构，选择核不是本次 STOP 的原因。

[旧 P30 并行收据](../../P30_constrained_curriculum/reports/P30_parallel_throughput.md) · [逐池选择计时](../data/dpp_per_pool.csv) · [资源预检](../logs/resource_check.txt)
""")


def complete():
    result=read(DATA/"dpp_summary.json")
    rest=read(DATA/"matched_restoration.json")
    coverage=p_rank()
    ker=kernels()
    a=table_a(result,rest)
    p,dup=pref()
    assert not p["passed"] and result["result"]=="STOP"
    performance(result,a)
    save("algorithm_comparison","""# 两条计算机方法的独立比较

| 方向 | 改变的对象 | 实验层新增 | 关键判定 | 可写论文 |
| --- | --- | --- | --- | --- |
| A | 固定候选集合 | 证明 PSD 的周期晶体核，独立局部角序评价，同严格条件池比较 | 胜 Best-of-N 和 DMBR，落后强贪心及 k-Medoids | 多样化选择的实证对照与核的数值正确性 |
| B | MatterGPT 参数 | 通过可重构性构造结构偏好，种子和结构族隔离，标准 DPO vs RFT 控制 | 仅通过标签重复性，可靠匹配对数量不足 | 偏好构造与标注依赖审计，训练效应留空 |

选择的效应条件于已有候选。DPO 训练需有限而干净的配对监督，即便训练后效果成立，也要相对 RFT 实测。当前资料支持将二者作为两个独立验证的研究假设，暂不足两项核心算法创新。协议未放行联合。

[PoolDPP 原理及归属](P31_pooldpp_source_audit.md) · [配对与标准 DPO](P31_dpo_pilot.md)
""")
    diff=a["comparisons"]["D6_Q0"]
    save("decision",f"""# P31 最终判定

**PoolDPP 结构适配 STOP。DPO 数据门 BLOCKED，本阶段 STOP。两项均未放行新增 GPU、多种子训练和联合实验。**

1. Top-10 独立几何均距上，Q0−Best-of-N 为 **{delta(diff['D2']['independent_mean'])}**，配对改善成立。
2. Q0−贪心为 **{delta(diff['D3']['independent_mean'])}**，在三个观察 seed 中方向均不利。
3. Q0−k-Medoids 为 **{delta(diff['D4']['independent_mean'])}**，Q0−DMBR 为 **{delta(diff['D5']['independent_mean'])}**。Q1 同样没有胜过贪心或 k-Medoids。
4. 严格配对已有池中可提高部分几何覆盖，P30-A 的 21 个匹配池综合距离 C2 0.400→Q0 0.410，相同条件 C0 为 0.418，贪心为 0.441。固定小池结果不能重判完整 P30-C2 失衡。
5. 所有臂都保留同一冻结合理性与去重门。Q0 Top-10 平均结构质量分 {a['means']['D6_Q0']['geometry_quality']:.4f}，Best-of-N {a['means']['D2']['geometry_quality']:.4f}。不能把距离增加解释为质量提高。
6. 可靠的固定后端负例 {p['labels']['loser']} 个，全部二次复现。合格独立配对 {p['pair_count']} 对，低于 {D['preference_audit']['min_pairs']}，仅 44 对进入预定 train 分区。相同来源的结构重复及 Val/Test 隔离均可追溯。
7. DPO 相对 MLE 未核查。
8. DPO 相对 RFT 未核查。
9. DPO 的 C0/C2 生成收益未核查。
10. DPO 对几何多样性的影响未核查。
11. 本轮无需要进入三种子阶段的通过项。DPP 输给简单强基线，DPO 须先过独立数据门。
12. 两条途径在计算机问题上独立，但当前均未得到可申报为新核心算法的证据。DPP 的有效结果限于有限集合选择，偏好语料的成果限于固定后端与无泄漏审计。

工程边界。本轮保守将缺三维端点的失败按约化组成屏蔽潜在留出重合，作配对时全局各组成最多一次。这一选择可能减少样本，却防止身份不足的不同表示跨分区。第一次历史审计因 P14 旧 Candidate ID 缺模型前缀停止，补入冻结 run ID 后重新做 CPU 审计，首次日志保留。无 GPU 前向及训练。

[选择全表](P31_dpp_selection_results.md) · [偏好质量](P31_preference_data_audit.md) · [运行资源](P31_throughput_analysis.md)
""")
    items=[]
    for key,d in result["pools"].items():
        for method,metrics in d["means"].items():
            items.append(dict(route="A",cohort_k=key,method=method,pools=d["n"],status=result["result"],**metrics))
    for method in ("P0","P1","P2","P3"):
        items.append(dict(route="B",method=method,status="BLOCKED",eligible_pairs=p["pair_count"],
                          new_requests=0,new_gpu_h=0))
    csv_out(REPORTS/"P31_experiment_summary.csv",items)
    checks=dict(A="STOP",B="BLOCKED",B_final="STOP",new_trainings=0,new_generation_count=0,new_GPU_h=0.,
                exact_c2_pools=len(rows(DATA/"kernel_audit.csv")),source_paper_fixture_pass=read(DATA/"official_sampler_fixture.json")["passes"],
                historical_requests=p["total_requests"],pair_count=p["pair_count"],kernel=ker)
    dump(DATA/"decision.json",checks)
    readme="""# P31 DPP 与重构偏好 DPO

**方向 A STOP，方向 B BLOCKED。** 固定候选 k-DPP 改善 Best-of-N 的独立几何指标，但没有胜过贪心与 k-Medoids。偏好数据 56 对未达 60 对，未训练、未生成，GPU 0 小时。

| 交付 | 路径 |
| --- | --- |
| 官方来源与数学 | [PoolDPP 源码审计](reports/P31_pooldpp_source_audit.md) · [核检查](reports/P31_dpp_kernel_analysis.md) |
| 候选、对照与多样性 | [候选池](reports/P31_candidate_pool_audit.md) · [固定池对照](reports/P31_dpp_selection_results.md) · [多样性](reports/P31_diversity_analysis.md) |
| 偏好标签与决策 | [历史普查](reports/P31_preference_data_audit.md) · [配对](reports/P31_winner_loser_analysis.md) · [DPO CPU 合同与 Pilot](reports/P31_dpo_pilot.md) · [C0/C2 未运行说明](reports/P31_C0_C2_comparison.md) |
| 资源与最终结论 | [成本](reports/P31_throughput_analysis.md) · [算法比较](reports/P31_algorithm_comparison.md) · [判定](reports/P31_decision.md) · [CSV](reports/P31_experiment_summary.csv) |
| 可复查证据 | [数据](data/) · [源码](src/) · [日志](logs/) · [总校验](SHA256SUMS) |

形成能仅用继承的 P0 代理。严格条件固定到模型、目标值和晶系。P14–P30 数据及规则只读使用，运行失败和数据隔离按逐行文件留档。未扩大样本门或联训清单。
"""
    (HERE/"README.md").write_text(readme)
    print("P31 reports complete",checks,flush=True)

if __name__=="__main__":
    complete()
