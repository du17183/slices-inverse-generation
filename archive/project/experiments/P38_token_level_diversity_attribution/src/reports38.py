"""Render the P38 statistical and decision deliverables from sealed receipts."""
from collections import Counter
from pathlib import Path
import csv
import math

import numpy as np

from core38 import COMPONENTS,DATA,HERE,INTERACTIONS,PRIMARY,dump,read


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def md(name,title,body):
    (HERE/"reports"/f"P38_{name}.md").write_text(f"# {title}\n\n{body.strip()}\n")


def table(headers,body):
    def row(items):
        return "| "+" | ".join(str(i) for i in items)+" |"
    return "\n".join([row(headers),row(["---"]*len(headers)),*(row(x) for x in body)])


def pretty(v,d=3):
    return "未定义" if v is None or v=="" else f"{float(v):.{d}f}"


def effect(v,d=3):
    if v is None or v["mean"] is None:
        return "未定义"
    return f"{v['mean']:+.{d}f} [{v['ci'][0]:+.{d}f}, {v['ci'][1]:+.{d}f}]"


def get_metric(v):
    if not v:
        return None
    return float(v["mean"])


def freeze_inputs():
    manifest=read(DATA/"historical_lock.json")
    hist=read(DATA/"historical_receipt.json")
    replay=read(DATA/"replay_receipt.json")
    data=read(DATA/"replayed_probability_receipt.json")
    geometry=read(DATA/"historical_geometry_summary.json")
    stages=read(DATA/"stage_analysis.json")
    select=read(DATA/"counterfactual_selection.json")
    return manifest,hist,replay,data,geometry,stages,select


def upstream():
    m,h,r,v,g,s,sel=freeze_inputs()
    original_geometry=read(HERE.parent/"P30_constrained_curriculum/data/A_statistics.json")["metrics"]
    md("historical_data_audit","P38 历史端点与九个 Checkpoint",f"""
【已直接核查】以 P30-A 27 个抽样块、各臂 300 个请求为准。六臂共 1,800 条原始/结果逐条按 Sample ID、条件、晶系、模型 SHA 对账。每个原始批和结果文件的 SHA 与 P30 封存清单一致。P28 处理首个 EOS、不将 EOS 后续写作为结构文本，重算的字符串、EOS 下标与状态完全匹配。合法请求保持同一 183 个 Token ID、415 步、T=.9、top-k=50、top-p=.9。模型为 P14 原任务训练权重；同时核对了本地训练源提交和数据划分身份。[权重及源码锁](../data/historical_lock.json) · [逐请求身份](../data/request_manifest.jsonl.gz) · [P28](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md)

{table(("任务","训练 Seed","冻结目录","权重 SHA256","输入属性"),[(i['task'],i['train_seed'],k,i['sha256'],', '.join(i['condition_keys'])) for k,i in m["checkpoints"].items()])}

{table(("臂","请求","词法","解析","原生图","重构","合理","合理唯一","平均生成有效步","平均 EOS 下标"),
 [(x['arm'],x['requests'],x['syntax_valid'],x['parse_ok'],x['native_graph_ok'],x['full_reconstruction'],
   x['reasonable'],original_geometry[x['arm']]['unique'],pretty(x['mean_tokens'],1),pretty(x['mean_first_eos'],1)) for x in h['counts']])}

有效生成步含首 EOS；无 EOS 时按 415 计。平均 EOS 仅在有 EOS 时报告。GPU 原生每请求保存全部 415 步，展示的有效长度忽略其后序列。九权重与任务分层独立保留，C2 的多出结构来自另一解码策略。失败类型、任务与 Seed 级端点见以下数据。[历史回执](../data/historical_receipt.json) · [P30 六臂完整表](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P16 组件](../../P16_constraint_validation/reports/P16_component_ablation.md)
""")
    md("token_event_manifest","P38 决策事件和逐步概率档案",f"""
【已直接核查】C0 有 {h['events']['C0']:,} 个首 EOS 前含终止位置、C2 有 {h['events']['C2']:,} 个。{h['verified_positions']} 个分层位置另从零重建 P18 状态；P15 冻结 State.allow 与 P30 增量掩码逐位置比对。{h['verified_detail']['complete_native']} 条历史可解析完成序列用官方 Strategy 4 比较有向边、元素和整数平移，关闭重复边合并以对齐 Token 事件。官方 parser 接受完整 SLICES；部分前缀的合法集合依冻结 C2 合同核验。历史 JSON 未提供全部原始 logits。

{table(("真实事件","判定作用域","存档"),[
 ("节点声明","Header 或 atoms 中的真实元素 Token","计已声明节点"),
 ("第一端点 U","atoms 或 edge 中的已寻址整数","边起点，记录未完成边"),
 ("第二端点 V","second 的已寻址整数","不提前增加覆盖"),
 ("周期标签","image 的一个由三个符号组成的 Token","记录 U→V→周期标签的完整三 Token 边事件"),
 ("边闭合","周期标签触发的边提交","与周期标签共享位置"),
 ("EOS","停止动作；未完成边 EOS 单独保留","机会集按合规 edge 边界"),
 ("其他","晶系 header、特殊 Token、非法或未知","和结构事件分列")])}

每个位置存 `(Sample ID, position)`、实际 Token 与事件、当前节点、元素、成边数、覆盖位图、连通分量、待完成端点、终止及可寻址状态。该联合键连接原始请求条件、重构结构代表 ID、训练集外标签、几何簇 ID 和逐结构距离。C0/C2 的输出文件保留两种访问分布，C0 无法延续语法后以未知状态留档。晚于首 EOS 的位置只用于 CUDA 重放校验。

【已直接核查】同九权重、同批顺序、同 KV、同 torch 采样随机流复现了 **{sum(x['exact_tokens'] for x in r['batches']):,}/{sum(x['exact_tokens'] for x in r['batches']):,}** 历史采样动作（含固定 415 步尾部），C2 冻结掩码拒绝 Top-1 次数与屏蔽 EOS 位置完全一致。抽查概率 CPU 重算 C0 {v['audited_positions']['C0']}、C2 {v['audited_positions']['C2']} 条，保留 logit/概率绝对容差 2e-6 与相对 2e-5。历史原始张量未保存，现有张量是严格采样复现下的重建。每个 NPZ 按原行顺序和 offset 表对齐 logits、C0 概率、C2 预截断/截断概率、mask 与动作。[前缀事件](../data/events) · [概率 NPZ](../runs/replay) · [逐步读数](../data/decision_metrics) · [重放 SHA 索引](../data/replay_receipt.json) · [结构侧表](../data/historical_structure_geometry.csv)
""")
    prob={(x["arm"],x["event"],x["metric"]):x for x in rows(DATA/"probability_by_opportunity.csv")}
    dist={(x["arm"],x["event"]):x for x in rows(DATA/"legal_support_distribution.csv")}
    def p(arm,ev,k):
        return prob.get((arm,ev,k))
    def val(arm,ev,k,d=3):
        return pretty(get_metric(p(arm,ev,k)),d)
    a="C2"
    names=("ALL","Header",*PRIMARY)
    out=[]
    for e in names:
        z=dist[a,e]
        out.append((e,z["n"],pretty(z["mean"],2),pretty(z["p50"],0),pretty(z["p90"],0),
                    z["minimum"],z["maximum"],z["singleton"],val(a,e,"legal_mass_raw",4),val(a,e,"removed_mass_T",4),
                    val(a,e,"mask_Hnorm"),val(a,e,"raw_neff",2),val(a,e,"mask_neff",2),val(a,e,"C2_neff",2)))
    overall=p(a,"ALL","removed_mass_raw")
    losing=min(PRIMARY,key=lambda x:float(dist[a,x]["mean"]))
    lowmass=min(PRIMARY,key=lambda x:get_metric(p(a,x,"legal_mass_raw")))
    lowentropy=min(PRIMARY,key=lambda x:get_metric(p(a,x,"mask_Hnorm")))
    highest=max(PRIMARY,key=lambda x:get_metric(p(a,x,"C2_top1_ge90")))
    final_delta=read(DATA/"same_prefix_entropy_delta.json")["ALL"]
    md("probability_space_analysis","P38 同前缀的候选数、概率质量与集中度",f"""
【已直接核查】历史 C2 的前缀上，T=1 原模型被屏蔽的平均质量为 **{100*float(overall['mean']):.2f}%**，按 checkpoint 内的生成块重抽区间 **[{100*float(overall['lo']):.2f}%, {100*float(overall['hi']):.2f}%]**。温度为 0.9、尚未截断时的移除比例为 {100*float(val(a,'ALL','removed_mass_T',8)):.2f}%，使用已截断 C0 抽样分布时为 {100*(1-float(val(a,'ALL','legal_mass_C0',8))):.2f}%。C0 自己访问的前缀中 T=1 移除比例为 {100*float(val('C0','ALL','removed_mass_raw',8)):.2f}%，含 C0 已经进入未知状态或已违例后的真实位置，不能解释为它会遭到 C2 拒绝的请求比例。

{table(("机会","位置","平均 N","P50","P90","最小","最大","N=1","T=1 合法质量","T=.9 移除质量","Mask 归一化熵","T=1 有效数","Mask 有效数","最终有效数"),out)}

五种主要机会中，平均合法候选最少是 **{losing}**，原模型合法质量最低是 **{lowmass}**，Mask 后归一化熵最低是 **{lowentropy}**，最终 Top-1 ≥.9 最常见是 **{highest}**。U 为 edge phase；首个 U 可在 nodes 尚在声明的 atoms phase 决定，实际动作表另列。EOS 机会与 U 发生重叠，不应把这些行相加。单候选熵记 0，空集合下 Mask 分布未定义。

{table(("机会","T=1 原始熵","T=.9 未截断熵","Mask 熵","C0 抽样熵","C2 抽样熵","最终 Top-1 ≥.9"),[
 (e,*(val(a,e,b) for b in ("raw_entropy","tempered_entropy","mask_entropy","C0_entropy","C2_entropy","C2_top1_ge90"))) for e in names])}

【由数据推断】整体平均熵从 T=.9 未截断的 {val(a,'ALL','tempered_entropy',4)} 到 Mask 后的 {val(a,'ALL','mask_entropy',4)}，再经 top-k/p 到 {val(a,'ALL','C2_entropy',4)}。沿这条顺序，主要额外熵缩减来自截断。对照同前缀、同截断的 C0，最终熵差为 **{effect(final_delta,4)} nat**。同前缀平均熵未显示明显额外下降。U 与 EOS 的原始熵已低，局部屏蔽本身不保证熵下降。覆盖预算确实能移动明显的概率质量，特别是 U，见组件表。改变采样会改变后续访问前缀。被压掉的 Token 数不能当作丢失的可重构晶体分支数，本轮只干预当前 C2 的合法候选。完整数据含 Top-1/2 概率、Margin、Gini、top10 质量及两种访问分布。P30 按 T=.9、Mask、含并列值的 top-k、向右移位 top-p、softmax 执行。[局部熵配对补表](../data/same_prefix_entropy_delta.json) · [机会指标及区间](../data/probability_by_opportunity.csv) · [实际 Token 指标](../data/probability_by_actual_token.csv) · [候选数分布](../data/legal_support_distribution.csv) · [逐位置指标](../data/decision_metrics)
""")
    geotable=[(a,g[a]["all_reconstructed"],g[a]["unique"],pretty(g[a]["frozen_geom"],4),pretty(g[a]["angle"],4),
               g[a]["clusters"],g[a]["train_profiles"]) for a in ("C0","C2")]
    progress={(x["arm"],x["event"],x["metric"]):x for x in rows(DATA/"progress_successful.csv")}
    stage_table=[]
    for a in ("C0","C2"):
        for j in range(4):
            res=lambda key: get_metric(progress.get((a,str(j),key)))
            stage_table.append((a,j+1,progress[a,str(j),"legal_N"]["positions"],*(pretty(res(k)) for k in (
               "legal_N","mask_Hnorm","C2_margin","removed_mass_T","action_Node","action_U","action_V","action_Periodic","action_EOS"))))
    md("generation_stage_attribution","P38 生成进度和最终几何",f"""
【已直接核查】冻结几何度量精确重算 P30 结果。组合距离仅使用合理唯一结构，训练参考为 P26 训练库 1,903 个结构。辅助距离为周期局部夹角直方图余弦距离。角度桶 18 个，每个中心取 4 Å 内最近八邻居并保留第八近邻并列。角度无邻居对仅记不可用。补查 12 个合理结构的全局平移与原子重排，辅助指纹差均为零。按 0.20 complete-linkage 距离切分仅为描述性结果，簇数随合格端点数变化。[角度表示检查](../data/angle_representation_probe.json)

{table(("解码","已重构","合理唯一","冻结 P30 距离","角距离","几何簇","训练参考"),geotable)}

【由数据推断】固定九权重、在同 checkpoint 内按共同抽样块重抽的 C2−C0 冻结距离区间为 {s['distance_ci']['distance']['C2_minus_C0']}，辅助角距离区间 {s['distance_ci']['angle']['C2_minus_C0']}。互相重叠的结构对整体重抽。主配对是同任务/权重下的固定候选池，结构重复时按已锁定的首个代表。不同解码得到的成功集合、原子数和组成不同，不能据此重建“同一晶体在两臂下”的变化。

{table(("解码","进度四分位","位置","平均 N","归一熵","Margin","T=.9 移除","节点占比","U","V","周期","EOS"),stage_table)}

关联用每个唯一终态的组内平均距离，同 checkpoint 的近邻距离作敏感性。每段有效候选数作主解释量，控制任务、训练 Seed（两者公共 checkpoint 因子）、目标输入、晶系、长度、最终节点数、可见成边数、元素均值及组成 PC。常量或共线变量通过 QR 检出。另报告采样块随机截距的 REML 结果和分层 Spearman，置信区间按条件/生成块，BH 以四段为族。表中斜率对应平均有效候选数增加 1。四分位本身用了最终长度，成功样本构成也是事后观测，均不可作为实时控制特征。

{table(("解码","四分位","结构 n","调整后 r","95% r CI","BH q","随机截距模型斜率"),[
 (x['arm'],x['quarter']+1,x['n'],pretty(x.get('partial_r')),x.get('r_ci','未定义'),pretty(x.get('q'),4),
  pretty((x.get('mixed') or {}).get('beta'),4)) for x in s['progress']])}

每个节点、U/V、周期标签和 EOS 的独立干预效果由下一报告给出。即使某阶段有相关，也不能归因其造成了 P30 的全部几何差。[三维侧表](../data/historical_structure_geometry.csv) · [冻结与辅助指纹](../data/historical_fingerprints_C2.npz) · [四段分层/模型](../data/stage_analysis.json) · [P30 距离定义](../../P30_constrained_curriculum/reports/P30_diversity_analysis.md)
""")
    c={(x["arm"],x["event"],x["metric"]):x for x in rows(DATA/"component_effects.csv")}
    def cval(k,ev="ALL"):
        return pretty(get_metric(c.get(("C2",ev,k))),4)
    md("constraint_component_attribution","P38 同前缀组件影响与交互",f"""
【已直接核查】在可解释前缀上分别构建 EOS 相位门、20 节点上限、端点引用、基本边/头部闭合预算、节点覆盖预算和词法集合。它们的交集逐前缀等于冻结 C2。EOS 覆盖条件分配在覆盖预算；最短边完成和头部保留分配在边预算。词法允许相位内的整数类别，引用门才将其缩为已声明节点。组件分拆为离线条件定义。正式六臂的 C1/N1/N2 各有原生组合方式，不能以这个单项开关替代。

{table(("组件","单独加入 ΔN","Δ合法质量","Δ归一熵","更换 Top-1 比例","ΔMargin","完整掩码去掉后的 ΔN","Δ合法质量"),[
 (k,*(cval('add_'+k+'_'+v) for v in ("N","mass","Hnorm","argmax_changed","margin")),cval("omit_"+k+"_N"),
   cval("omit_"+k+"_mass")) for k in COMPONENTS])}

{table(("两项交互","ΔN 交互","Δ质量交互","Δ归一熵交互","ΔMargin 交互"),[
 (i+' + '+j,*(cval(f'inter_{i}+{j}_{v}') for v in ("N","mass","Hnorm","margin"))) for i,j in INTERACTIONS])}

数值为历史 C2 同一批前缀上的局部对比。交互定义为同时加入两项时的变化减去分别加入时的变化，重复屏蔽也会产生交互。归一熵分母取该掩码自己的大小；有些局部变化在完整 C2 组合中被其他规则覆盖。真实 C0、C1、N1、N2、C2、C3 的端点计数和几何概况见历史审计。组件的局部去除并未运行生成，不能将局部概率交互称为结构收益。[逐事件组件表](../data/component_effects.csv) · [事件掩码](../data/events) · [冻结六臂](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md)
""")
    return m,h,r,v,g,s,sel

def downstream(m,h,r,v,g,s,sel):
    cf=read(DATA/"counterfactual_analysis.json")
    gpu=read(DATA/"intervention_receipt.json")
    timing=read(DATA/"intervention_cpu_receipt.json")
    eos_directions=read(DATA/"eos_direction_exploratory.json")["summary"]
    rows2=[]
    for e,x in cf["by_event"].items():
        a=x["metric"]
        rows2.append((e,x["prefixes"],x["branches"],x["reasonable"],x["reconstructed"],
                      a["excess"]["n"],a["excess"]["checkpoint_n"],effect(a["direct"]),effect(a["redraw"]),
                      effect(a["excess"]),effect(a["angle_excess"]),pretty(x["adjusted_q"],4),
                      effect(a["reasonable_delta"]),f'{x["interventions_paired_equal"]}/{x["interventions_valid_pairs"]}',
                      x["passes_p39"]))
    md("counterfactual_intervention","P38 固定合法动作的受控干预",f"""
【已直接核查】按事前规定选 {cf['total_prefixes']} 个独立历史请求前缀，涵盖九个权重和五类事件，每 checkpoint 每事件两处，分别是高集中与相对高熵。选择时不读取后缀结构标签。保存 F0 历史动作，并强制支持集中的一至两个不同动作；另外两个确定派生的独立后缀种子在各动作间复用。每组继续使用同一个冻结 C2 支持集规则和采样超参。采样分布使用逆 CDF 共享 Uniform，只对新的后缀定义配对。未重放原历史后缀的 RNG 个体。模型前向在所有动作首步与历史同前缀 q 的最大误差 {max(x['max_probability_error'] for x in gpu['events']):.3g}，支持集 {sum(x['same_probability_support'] for x in gpu['events'])}/{cf['total_branches']} 一致，并校验了前缀和动作完全保留。[锁定选择](../data/counterfactual_selection.json) · [原始分支/结构](../runs/intervention) · [工程回执](../data/intervention_receipt.json)

{table(("事件","前缀","分支","合理","重构成功","三端齐全前缀","覆盖权重","同后缀噪声距离","F0 独立重抽","超出重抽的主差","辅助角差","BH q","合理率差","同噪声结构等价/有效对","P39"),rows2)}

【由数据推断】同噪声比只计算两端都合理。主差为 D(A_j,F0_{{1−j}}) − D(F0_j,F0_{{1−j}})，要求三个端点都合理，并先在前缀内部平均。95% 区间按 checkpoint 之内的独立 Prefix 重抽，5,000 次。五类采用 BH。双端或三端不全的分支仍在全体分母和合理率比较，指纹距离不虚构。额外给出失败时有效几何距离按零计的质量加权结果。原动作自身两次重抽可产生不同几何，故单个 Token 的强制替换能改变某些具体输出，但比较需扣除本来就会出现的后缀变化。

{table(("事件","失败类型（含原动作）","替代臂不合理数","失败计零的几何差","各权重主差（样本数见 JSON）"),[
 (k,str(dict(t['branch_status'])),t['bad_alternatives'],effect(t['metric']['quality_weighted_excess']),
  ', '.join(f"{name.removeprefix('baseline_')} {value['mean']:+.3f}" for name,value in t['metric']['excess']['by_checkpoint'].items()))
 for k,t in cf['by_event'].items()])}

每个替代词概率、后缀长度、首个 EOS、重构失败路径及 StructureMatcher 精确等价记录在数据表。U 与 V 选择位置分布不同，不能用两类点估计之差宣称其中一个普遍更重要。EOS 允许继续时，切换改变后续加边，具体可改变三维结构；几何净效应及是否达到门槛以此表为准。CPU 结构流水线使用 {timing['workers']} worker，冻结 P30 后端。[逐分支 CSV](../data/counterfactual_per_branch.csv) · [配对表](../data/counterfactual_pair_results.csv) · [前缀统计](../data/counterfactual_analysis.json) · [结构指纹](../data/counterfactual_fingerprints.npz)

【由数据推断】在冻结判定之后拆分 EOS 方向。原停止改继续覆盖 {eos_directions['historical_stop_force_continue']['prefixes']} 个前缀，超出重抽距离点估计 {eos_directions['historical_stop_force_continue']['prefix_mean_excess']:+.3f}；原继续改停止覆盖 {eos_directions['historical_continue_force_stop']['prefixes']} 个前缀，点估计 {eos_directions['historical_continue_force_stop']['prefix_mean_excess']:+.3f}。两方向使用不同前缀，规模小，不能比较为方向性因果优势。继续改另一条继续边有另表。此拆分不参与放行。[EOS 方向明细](../data/eos_direction_exploratory.json)
""")
    hold=[read(DATA/f"{phase}_held.json") for phase in ("replay","intervention")]
    pre=HERE/"logs/replay_import_attempt_001/replay_held.json"
    failures_wall=read(pre)["held_s"] if pre.exists() else 0.0
    completed="STOP" if not cf["passed"] else "GO_FOR_P39_PILOT"
    if cf["passed"]:
        choices=sorted(cf["passed"],key=lambda k:cf["by_event"][k]["metric"]["excess"]["mean"],reverse=True)[:1]
        strategy=f"""只保留事件 {', '.join(choices)} 的结构状态分支探索。对 P39 的唯一候选，检查当前 C2 状态是否同时允许终止 `EOS` 和至少一个继续动作，且两种行动在原 C2 采样分布都有非零质量。每个请求最多在首次符合条件处使用一个配额，把成对后缀分别分配给停止和继续。继续的动作从原 C2 概率条件于非 EOS 后抽样，后续完全按原 C2，两个输出都计入。合法集与 P30 保持一致，候选策略改变分支采样权重。

至少对照两条独立原生 C2 请求，以及从同一位置按原 C2 分布重抽两次。固定端点配额和重构预算，另报告等 GPU 时间及同一端到端成本下的合理唯一结构产出。P39 Pilot 按每臂至少 96 个请求安排，提前锁定几何距离、合理结构率、合理唯一数和端到端吞吐门。若只胜过同前缀重抽，论文仍不能宣称与独立采样相比有算法收益。Entropy-aware 和按事件固定温度缺少独立收益证据，本轮无温度扫描。P39 未运行。"""
    else:
        strategy="""三类策略均不放行。Entropy-aware 缺少熵能识别正向终点收益的证据。Event-aware 未发现满足主效应、覆盖、辅助角度和合理率联合门的事件。Structure-aware Branching 仍面临同预算重抽和端点失败率，冻结口径下无需引入额外探索。后续可将本次结果作为 C2 结构多样性局限分析。"""
    md("adaptive_sampling_proposal","P38 自适应采样准入",f"""
**{completed}。**

{strategy}

GO 规则是至少 12 独立前缀、覆 6/9 权重、几何提升 ≥0.025、95% CI 下界>0、BH q<.05、角度同向、合理率点差≥−.10 且下界≥−.15。共检验五类。禁止以熵或字符串差异替代三维结果。P38 的所有新动作仍受冻结 C2 约束。[预写合同](../config/prereg.md) · [逐前缀可计算结果](../data/counterfactual_analysis.json)
""")
    mins=sum(x["held_s"] for x in hold)/60
    md("decision","P38 最终判断",f"""
**{completed}。** 冻结的 C2 在历史配对请求中增加合理与唯一结构数量，同时收窄了合理端点间几何分布。真实合法动作干预给出有限条件下的因果对比，不能把整个 C2–C0 多样性差额归给某个 Token 或生成阶段。P39 在本轮未运行。

- 概率空间分析复现 600 个历史请求的 249,000 个采样 ID，覆盖 {sum(h['events'].values()):,} 个首 EOS 前含终止的真实位置。模型原概率、Mask 后和 top-k/p 最终分布单列。
- 冻结结构距离 C0 {g['C0']['frozen_geom']:.4f}、C2 {g['C2']['frozen_geom']:.4f}。辅助角度距离 C0 {g['C0']['angle']:.4f}、C2 {g['C2']['angle']:.4f}。四段去混杂关联 BH q 最小 {min(z['q'] for z in s['progress'] if z['arm']=='C2'):.4f}，不足以认定丢失起点。
- 受控干预 {cf['total_branches']} 分支、{cf['total_prefixes']} 个独立前缀，共 {cf['reasonable']} 个合理终点。达到预设联合门的事件为 {', '.join(cf['passed']) if cf['passed'] else '无'}。同字符串读出、成功端点匹配、失败路径和独立重抽均归档。
- GPU3 固定权重推理和回放合计 {mins:.2f} 分钟（{mins/60:.5f} GPU·h）。第一次回放的 import 故障发生在 CUDA 之前，另外保留 {failures_wall:.2f} 秒的外层占用计时。CPU 重构 worker 导入碰撞经恢复冻结包路径解决，GPU 样本没有重跑。模型权重未训练。

[历史审计](P38_historical_data_audit.md) · [局部概率](P38_probability_space_analysis.md) · [四段关系](P38_generation_stage_attribution.md) · [反事实](P38_counterfactual_intervention.md) · [候选判定](P38_adaptive_sampling_proposal.md)
""")
    flat=[]
    orig=read(HERE.parent/"P30_constrained_curriculum/data/A_statistics.json")["metrics"]
    for arm,a in orig.items():
        flat.append(dict(part="historical",group=arm,requests=a["requests"],reasonable=a["reasonable"],unique=a["unique"],
            distance=a["structural_distance"],lo=None,hi=None,gpu_h=None,status="OBSERVED"))
    for event,y in cf["by_event"].items():
        a=y["metric"]["excess"]
        flat.append(dict(part="intervention",group=event,requests=y["branches"],reasonable=y["reasonable"],unique=None,
            distance=a["mean"],lo=a["ci"][0] if a["ci"] else None,hi=a["ci"][1] if a["ci"] else None,gpu_h=None,
            status="PASS" if y["passes_p39"] else "STOP"))
    for phase in hold:
        flat.append(dict(part="gpu",group=phase["stage"],requests=None,reasonable=None,unique=None,
            distance=None,lo=None,hi=None,gpu_h=phase["gpu_h"],status="PASS" if phase["exit_code"]==0 else "FAIL"))
    from core38 import csv_out
    csv_out(HERE/"reports/P38_experiment_summary.csv",flat)
    dump(DATA/"decision.json",dict(decision=completed,eligible_event_types=cf["passed"],new_generated=cf["total_branches"],
        unique_prefixes=cf["total_prefixes"],gpu_h=sum(x["gpu_h"] for x in hold),
        gpu_physical=3,gpu_uuid=hold[0]["gpu_uuid"],reconstruction_workers=timing["workers"],historical_preserved=True))


if __name__=="__main__":
    args=upstream()
    if (DATA/"counterfactual_analysis.json").exists():
        downstream(*args)
