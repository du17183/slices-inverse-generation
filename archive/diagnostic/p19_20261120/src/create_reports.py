"""Generate P1.9 stage reports and provenance disclosures from sealed evidence."""
from collections import Counter
import csv
import json

from p19_common import OUT,ROOT

REPORTS=ROOT/"reports"


def read(name):
    return json.loads((OUT/(name+".json")).read_text())


def csvread(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def table(*v):
    return "| "+" | ".join(map(str,v))+" |"


def write(name,lines):
    with (REPORTS/(name+".md")).open("x") as f:
        f.write("\n".join(lines)+"\n")


def pct(v):
    return f"{100*v:.2f}%" if v is not None else "不可评"


def num(v,n=3):
    return f"{v:.{n}f}" if v is not None else "不可评"


def interval(v,scale=1.):
    if v["mean"] is None:
        return "不可评"
    return " ".join((num(scale*v["mean"]),f"[{num(scale*v['lo'])}, {num(scale*v['hi'])}]"))


def generate_A():
    a=read("orbit_identifiability_summary")
    f=read("orbit_auxiliary_summary")
    source=a["conditions"]
    lines=["# P1.9-A｜周期图到轨道的可辨识性","",
           f"**裸图不足以唯一确定轨道多重度。A3 确定性学习准入未通过。** 固定队列 {a['n_total']} 条均完成轨道标签提取，{a['n_comparable']} 条满足同节点数/满秩连通的工作条件。一条不适用记录保留。{f['standard_site_count_changed']} 条标准常规胞站点数和实际编码胞不同。有显式常规胞正控制 {f['conventional_roundtrip']}。多数输入资源已经在原胞，原生路径本次没有改变它们的节点数。",
           "",
           table("条件","簇","单例簇","多成员中的样本数","确认多重度歧义的样本","全样本表观唯一率及95%CI","仅重复输入唯一率","独立test重复样本数"),
           table("---","---:","---:","---:","---:","---:","---:","---:")]
    for c,v in source.items():
        z=v["all"]
        low,hi=z["unique_case_ci"]
        lines.append(table(c,z["classes"],z["singleton_classes"],z["cases_in_repeated_input"],z["ambiguous_repeated_cases"],
            f"{pct(z['unique_case_rate'])} [{pct(low)}, {pct(hi)}]",pct(z["repeated_case_unique_rate"]),v["test"]["cases_in_repeated_input"]))
    lines += ["",
              "A0 无颜色。A1 加实际编码胞元素计数多重集合。A2 再加晶系。A3 再加精确空间群。A3-site 还要求顶点元素逐点一致。表中的轨道差异用晶体学等价分组的站点多重度多重集合；相同的多重度仍可能对应不同的节点分区。标准 Wyckoff 标签和按元素的多重度另列。单例同时抬高了高条件组的表观唯一率，不能用该数证明模型能预测轨道。经验熵只用已见频率，是歧义代理。",
              "",
              f"**关键实证。** A2 的 {f['A2_pairs'][0]['ids']} 具有相同裸图、组成及单斜晶系，空间群分别为 {f['A2_pairs'][0]['groups']}，轨道多重度为 {f['A2_pairs'][0]['orbit_sizes']}。提升到 A3 后这一个证实的 A2 歧义对被分开。更强的逐站点着色等价仍为 {f['A2_pairs'][0]['colored']}。另有 {f['multiplicity_differing_same_comp_sg']} 组验证了同组成和同 SG 仍可能有不同多重度，但这组周期边数不同，不能当 A3 反例。",
              "",
              f"**匹配边界。** 裸图比较状态 {a['bare_search']}。节点置换、反边、任意逐点整数平移及 GL(3,Z) 变换用显式证书复查。预算未判定会把一些真实等价族分开。A3 和 A3-site 没有已证实的同输入不同轨道对，也没有足量重复输入。尤其冻结 test 的 238 条全部是 A3 单例，可靠的非平凡可比重复样本为 0。0.05 Å 重读检测有 {a['loose_symmetry_change']} 条 SG 改变。",
              "",
              "[分族结果](../results/p19/orbit_ambiguity.csv) · [按晶系、空间群、元素和规模分层](../results/p19/orbit_ambiguity_strata.csv) · [反例与映射证书](../results/p19/orbit_mapping_examples.json) · [A2 反例 CIF](../results/p19/orbit_counterexamples/A2_weaker_pair/certificate.json) · [同组成和同群检索](../results/p19/composition_space_group_polymorphs.csv)"]
    write("P19A_orbit_identifiability",lines)
    return a


def generate_B():
    b=read("perturbation_analysis_summary")
    receipts=read("B_stage_receipt")
    curves=csvread("adjacency_sensitivity_curves")
    rows=csvread("perturbation_status")
    frames={r["unit"]:r for r in rows}
    primary=b["ranks_and_stability"]["primary"]
    witness=read("source_voltage_gauge_receipt")
    by_mode=lambda mode,sd:next(r for r in curves if r["subset"]=="generated" and r["stage"]=="S0" and r["mode"]==mode and float(r["scale_A"])==sd)
    lines=["# P1.9-B｜坐标扰动鲁棒性与邻接预测","",
           f"**边分类可稳定复测，优化候选总体 {b['status']}。** {receipts['units']} 个阶段对象来自 120 个原始 ID。包含 100+20 个 S0 与 S1、44 个可复用 S2、20 个原始 CIF 的独立来源条件。{receipts['completed']:,}/{receipts['planned']:,} 个扰动完成，120 个原生 spanning-tree 镜像证明通过 {sum(r['status']=='PROVEN' for r in witness.values())}。{receipts['native_parity']} 次等价校验验证了向量化实现与锁定版本 EconNN。",
           "",
           "EconNN 固定 cutoff 10 Å，未用元素半径或正负离子筛选。局部距离尺度 MEFIR 进入 w=exp[1−(d/MEFIR)^6]，双向任一超过 tol 即接受对应周期边。tol 是无量纲权阈，symprec=0.01 Å 用于结构分层，互不替代。每个规模 20 独立 Cartesian Gaussian 扰动，单分量尺度与总位移分别记录，晶胞和站点身份固定。图像与扰动几何严格带回解码站点 gauge。S2 缺少轨迹镜像身份，仍计算全图等价，边级指标留空。",
           "",
           table("实验类型","尺度 Å","稳定边平均存在","稳定非边误现","固定候选边翻转率","全分配目标全图等价","全分配与基准全图等价","可用结构"),
           table("---","---:","---:","---:","---:","---:","---:","---:")]
    for name,tol in [("parameter",0.),("parameter_stress",0.)]+[(m,s) for m in ("iid_fixed_coords","iid_joint","iid_joint_stress") for s in (.001,.005,.01,.02,.05)]:
        r=by_mode(name,tol)
        def v(k):
            x=r.get(k+"_mean")
            return pct(float(x)) if x else "不适用"
        lines.append(table(name,tol,v("stable_mean_p"),v("absent_mean_p"),v("edge_flip"),v("equiv_target"),v("equiv_baseline"),
                           f"{r['n_with_any_measurement']}/{r['n_assigned']}"))
    lines+=["","## 主决策检查 生成 S0，0.010 Å，四个保留参数","",
            table("指标","宏平均 [按结构簇95% CI]","结构数／独立簇"),
            table("---","---","---:")]
    for name in ("precision","recall","f1","precision_distance_topk","recall_distance_topk","f1_distance_topk",
                 "auroc","auprc","auroc_distance","auprc_distance","auroc_relative","auprc_relative",
                 "auroc_delta_distance","auprc_delta_distance","auroc_delta_relative","auprc_delta_relative","brier","ece_10"):
        z=primary[name]
        lines.append(table(name,interval(z),f"{z['n']}/{z['n_clusters']}"))
    final=b["checks"]
    orbit_rows=[r for r in curves if r["mode"]=="correlated_orbit_joint"]
    orbit_counts=[dict(subset=r["subset"],n=r["n_with_any_measurement"],allocated=r["n_assigned"]) for r in orbit_rows]
    lines+=["",
            f"正式门禁 {final}。预定跨晶系和元素方向核查 {b['cross_condition']}。外域 .075/.35 的 AUROC 差 {interval(b['ranks_and_stability']['stress']['auroc_delta_distance'])}、AP 差 {interval(b['ranks_and_stability']['stress']['auprc_delta_distance'])}。置信度相对弱距离基线的正差不代表绝对判别可靠。比较目标是输入图的周期边，不能解释为真实化学键。RNG 及每边每次每参位集可分别复验。",
            "",
            f"14 个 S0 原始近重合输入不能定义 MEFIR，保留于主全部分配。可选对称相关扰动分组 {orbit_counts}，零投影自由度逐次保留失败，不伪造匹配幅度。基线最短边取自距阈附近候选与目标的固定并集，扰动后出现的新候选另计。S2 不做边级对照；原始 CIF 图由同一个识别器提供，只作技术正对照。",
            "",
            "首轮直接用字符串镜像标签给解码坐标打分的问题已定位并用生成树积分证明纠正。正式报告来自第二次相同样本、种子和阈值的运行。首轮边级统计不能引用，失败回执和原始位集完整保留。",
            "",
            "[逐边概率](../results/p19/edge_perturbation.csv) · [逐结构鲁棒性](../results/p19/edge_confidence_robustness.csv) · [结构簇曲线](../results/p19/adjacency_sensitivity_curves.csv) · [元素组合](../results/p19/element_pair_prediction.csv) · [分层](../results/p19/perturbation_strata.csv) · [镜像证明](../results/p19/source_voltage_gauge_receipt.json) · [首轮失效说明](../configs/voltage_gauge_correction.md)"]
    write("P19B_coordinate_perturbation",lines)
    return b,receipts,by_mode("iid_joint",.01)


def final():
    a=generate_A()
    b,run,curve=generate_B()
    p=b["ranks_and_stability"]["primary"]
    a3=a["conditions"]["A3"]
    passed=b["admitted"] or a["admitted"]
    t=[
       ("SLICES 节点及原始/标准映射","PASS","一个节点是原生编码实际胞的一个站点，不代表完整对称轨道。2379 条提取成功，常规胞变换案例已验证。"),
       ("裸周期图能否确定轨道多重度","FAIL",f"A0 的重复输入 {a['conditions']['A0']['all']['cases_in_repeated_input']} 条中，有 {a['conditions']['A0']['all']['ambiguous_repeated_cases']} 条在已验证歧义簇内。"),
       ("加组成、晶系和 SG 是否证明可辨识","INCONCLUSIVE",f"唯一率随条件增加而上升。A3 冻结测试 {a3['test']['input_cases']} 条全为单例，评价多重度所需的非平凡重复为 {a3['test']['repeated_nontrivial_cases']}。"),
       ("是否存在精确 A3 反例","INCONCLUSIVE","确证一个较弱 A2 的组成+晶系反例。未确证同周期图、同元素分配、同空间群但多重度不同的真实对。现有稀缺重复不支持对唯一性作判断。"),
       ("坐标微扰下端类稳定","PASS" if b["checks"]["stability"] else "FAIL",
        f"0.010 Å 主网格稳定边存在 {interval(p['stable_mean_p'],100)}%，稳定非边拒绝 {interval(b['stability_absent_rejection'],100)}%。"),
       ("参数与坐标效应是否分别可观测","PASS","参数单变、坐标单变及两者联合均已按独立定义报告。扰动是数值测试。"),
       ("边置信度对目标连接的关联",b["status"],
        f"生成 S0 AUROC {interval(p['auroc'])}，AP {interval(p['auprc'])}。相对距离 AUROC 差 {interval(p['auroc_delta_distance'])}，AP 差 {interval(p['auprc_delta_distance'])}，全分配整图等价 {pct(float(curve['equiv_target_mean']))}。"),
       ("两条方向的统计门禁","FAIL" if not passed else "PASS",f"A3 样本与证据不足。边级正式检查 {b['checks']}。"),
       ("学习模型","INCONCLUSIVE" if not passed else "PASS","两条网络都未准入。保留 M1-Reserve 与原生 SLI2Cry。" if not passed else "仅独立通过的一条路线可进入设计。"),
       ("下一阶段候选算法","INCONCLUSIVE" if not passed else "PASS","优先补独立输入/目标对齐，完成证据门再立项。")]
    lines=["# P1.9｜最终研究决定","",
           "**保留 M1-Reserve 和原生 SLI2Cry。** "+("两条学习路线继续 NO-GO，PGPF/RAPO 继续 NO-GO。" if not passed else "按单项门禁决定下一阶段设计。"),
           "",table("问题","状态","证据"),table("---","---","---")]
    lines.extend(table(*q) for q in t)
    lines += ["","## 研究收口",
           "",
           "轨道方向先补充有竞争关系的输入，而非继续堆单例。只可在同带元素周期图、同规范空间群、同真实映射的多构型或独立晶体中比较轨道集合。锁定至少 50 个独立、非平凡且输入可比的测试状态。若确证一个输入跨多个合法轨道，不再使用单一确定性目标。具体是否值得多假设建模仍需独立的区分信号。",
           "",
           "边方向暂停以固定几何 EconNN 持久度作为直接优化权重。下一次只验证为何输入周期边与可实现的几何邻域分离，先用经过站点对应与镜像认证的独立 CIF 作正对照，再核查生成图经几何恢复能否改善绝对边判别。原位距离、局部归一化距离和以图约束直接重建应并列。若置信度只能超过弱基线而不能给出可靠正向判别，关闭该信号线。",
           "",
           "主实验在 compute-2 CPU 运行。补充的真实 CIF 两胞映射和部分复核用 compute-1 CPU。GPU 使用量 0。没有训练、生成、NequIP 弛豫或 DFT。P1.6–P1.8 冻结成果保留。本轮首个 B 尝试的镜像标签对齐错误已修复、重算与归档，判据不变。",
           "",
           "[源码语义](P19A_slices_node_orbit_semantics.md) · [可辨识性](P19A_orbit_identifiability.md) · [扰动与预测](P19B_coordinate_perturbation.md) · [交付索引](../README.md)"]
    write("P19_final_research_decision",lines)


if __name__=="__main__":
    final()
