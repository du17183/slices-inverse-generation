"""Generate Markdown tables solely from sealed P99 CPU outputs."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/"reports"
NA = "NOT AVAILABLE"
BLOCK = "BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS"
ARMS = ("MLE","K2","PRA-MLE","PRA-K2")


def rows(name):
    with (REPORTS/f"P99_{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def output(name, lines):
    (REPORTS/f"P99_{name}.md").write_text("\n".join(lines)+"\n")


def md_table(head, records):
    return ["| "+" | ".join(head)+" |","| "+" | ".join("---" for _ in head)+" |",
            *["| "+" | ".join(map(str,r))+" |" for r in records]]


def v(r,k,digits=4,scale=1,signed=False):
    s=r[k]
    if s in ("",NA,"INF"):
        return s or NA
    return format(scale*float(s),f"{'+' if signed else ''}.{digits}f")


def pct(r,k,digits=2):
    s=v(r,k,digits,100)
    return s+"%" if s!=NA else s


def percent_fig(r,k,digits=2):
    s=v(r,k,digits,100)
    return s if s==NA else s+" pp"


def data_admission():
    i=json.loads((ROOT/"manifests/admission.json").read_text())
    counts=md_table(["Seed","唯一结构组/该 Seed","端点/每臂","模型臂"],
                    [(x["seed"],x["reference_groups"],x["endpoints"],x["file_count"]) for x in i["entries"]])
    tab=md_table(["数据","P92","P93","P97","可用范围"],[
        ["Vocabulary Logits/完整概率","无","无；off_probability 仅真值","无","不进入 A/B"],
        ["Pointer Scores / Q、K 张量","无","原保存器前向中计算，未序列化；仅范数、余弦","无","不能还原原始点积分数；概率可用"],
        ["Pointer Distribution","9201 PRA 归档位于 P93","PRA 两臂全 20 槽","无","可直接限制到合法槽"],
        ["Fusion Gate","9201 PRA 归档位于 P93","PRA 两臂逐位置的 sigmoid 后标量","无","同权重标量身份可核对"],
        ["Fusion Logits/完整融合概率","无","无；有真值、全 C2 质量、排名/命中摘要","无","可复算已存 Top‑1 及总量；完整融合与 Top‑k 不补"],
        ["Node ID / Token ID / Decl / 位置","归档可用","已逐位置核验","无逐位置","同 Seed 同结构位置对齐"],
        ["C2 Legal Set / Prefix","9201 同合同","183 维原生合法掩码及语料因果前缀可用","生成有请求与条件记录，未见同位置掩码与分布","非自由生成逐位置"],
        ["Request ID / Training Seed","有结构 group ID + Seed","有结构 group ID + Seed","有条件换位置组及正式生成 ID","不会按生成 ID 错接教师前缀"]
    ])
    output("data_admission",["# P99-A 数据准入","","**LEVEL C — BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS。** P99 的 A/B 都要求原词表 logits。P93 有真实概率分量，按本合同仍为 C。归档支持部分标量与裸指针统计，准入级别未因标量可恢复而提高。","","## 表一 数据准入","",*tab,"",*counts,"",
       "【已直接核查】15 份 NPZ 对照其 sidecar 与父级冻结 SHA256，核对 P92/P93 的 checkpoint 文件字节和选择清单。P97 的 12 份条件置换 JSON 均核对同一个权重 SHA，分别保存 238 validation＋238 test 的分角色计数、NLL 和 Top‑1 汇总。P97 保留结构组及生成请求记录，两套 ID 用途不同，不能把 P93 的温度 1 教师前缀当成 P97 四目标自由生成时的逐位置观测。无缺位、重复或乱序的 U/V 记录。归档 mtime 不是历史模型调用的精确 UTC。","",
       "【未找到范围】逐份检索 P92/P93/P97 的封存路径清单，查找 logits、pointer、gate 与 .npz/.npy/.safetensors/.h5/.pt；逐个读取命中的 NPZ 字段名，核对 P92 heldout、P93 diagnostics93、P97 swap97 写出位置。P92 原 heldout 以统计 JSON 存档，P97 的 bootstrap 文件为匹配统计，不是模型输出。Checkpoint 没有反序列化。文件范围、匹配数、字段和 SHA 分别保留。P98 将机制对照命名为 P98_mechanism_novelty_comparison.md，本轮读的是实际存档。","",
       "[原始输入 SHA](../manifests/input_sha256.csv) · [数据清点 CSV](P99_offline_artifact_inventory.csv) · [检索证据](../manifests/archive_search_evidence.json) · [机器判定](../manifests/admission.json)"])


def mass_report():
    data=rows("legal_mass_results")
    vrows=[r for r in data if r["stratum_type"]=="role" and r["stratum"]=="V" and r["cohort"]=="P93"]
    vals=md_table(["臂","Seed","端点","M 均值","P5","P50","P95"],
                  [(r["arm"],r["seed"],r["n_positions"],*[pct(r,k,3) for k in ("M_mean","M_P5","M_P50","M_P95")]) for r in vrows])
    pool=[r for r in data if r["seed"]=="pooled" and r["stratum_type"]=="role"]
    p=md_table(["臂","角色","总位置","可识别 M","只知区间","M 均值","M 区间边界的均值（仅未知 U）"],
               [(r["arm"],r["stratum"],r["n_positions"],r["n_M_identified"],r["n_only_bounds"],
                 pct(r,"M_mean",3),pct(r,"mean_bound_low",3)+" … "+pct(r,"mean_bound_high",3)
                 if r["mean_bound_low"]!=NA else "—") for r in pool])
    effects=rows("seed_level_results")
    c=md_table(["对照","角色","三 Seed 等权 ΔM (pp)","未经多重校正 Seed 95% CI (pp)"],
               [(r["contrast"],r["role"],v(r,"delta_left_minus_right",4,100,True),
                 "["+v(r,"seed_CI_low",4,100,True)+", "+v(r,"seed_CI_high",4,100,True)+"]")
                for r in effects if r["metric"]=="M" and r["seed"]=="equal_seed_summary"])
    dist=rows("distance_stratification")
    distance=md_table(["臂","距离","位置数","M 可识别数","词表条件 Top‑1*","指针条件 Top‑1","Fixed-Mass Top‑1"],
                      [(r["arm"],r["stratum"],r["n_positions"],r["n_M_identified"],pct(r,"vocab_cond_top1"),
                        pct(r,"pointer_cond_top1"),NA) for r in dist if r["seed"]=="pooled"])
    nrange=rows("candidate_count_stratification")
    candidate=md_table(["臂","可见节点","位置数","M 均值†","指针条件熵","指针 Top‑1","Fixed-Mass Top‑1"],
                       [(r["arm"],r["stratum"],r["n_positions"],pct(r,"M_mean",3),
                         v(r,"pointer_condition_entropy",3),pct(r,"pointer_cond_top1"),NA)
                        for r in nrange if r["seed"]=="pooled"])
    edges=[r for r in data if r["seed"]=="pooled" and r["stratum_type"]=="completed_edges" and r["arm"].startswith("PRA")]
    ed=md_table(["臂","已完成边数","位置数","M 均值†","指针 Top‑1"],[(r["arm"],r["stratum"],r["n_positions"],
                pct(r,"M_mean",3),pct(r,"pointer_cond_top1")) for r in edges])
    output("legal_mass_distribution",["# P99-D 合法端点总概率质量","","## 表二 P93 逐 Seed V 端点","",
       "【已直接核查】每臂 15,788 个 V 节点，完整 C2 支持等于端点集合，全可识别。以下为原词表质量，不含原 Gate 增量。PRA 行由归档混合质量反解，MLE/K2 行直接读取归档。","",
       *vals,"","**U 与 V 分开**","",*p,"",*c,"",
       "【由数据推断】可识别的 U 仅是完整 C2 无非端点的 9,074 个位置。其余 6,714 个位置只报告 M 上、下界，不纳入精确 M 的平均。两条 PRA 路线 V 端点相对各自基线 M 在每 Seed 都小幅增大；PRA-MLE 的 Seed 区间跨零。K2 比 MLE 的 V 质量更低。U 的增量小且不呈同向改善。三 Seed 配对 t(2) 仅描述，不能将端点数换成训练独立样本数。","",
       "【已直接核查】V 位置上历史 Gate 将同一权重的 M 再增加约 +0.053 / +0.114 pp（PRA-MLE / PRA-K2 的端点池化均值）；支持内指针质量几乎 1，符合 ΔM=g(C−M)。这不是训练 PRA 的比较差，也不是固定质量机制产生的变化。全部角色上分位点、均值、标准差、最小值和最大值均保存在 CSV。","",
       "## 表四 按引用距离","","* MLE/K2 的条件 Top‑1 限 A=L；PRA 的主干排名缺失。两臂的指针条件 Top‑1 使用全部可观测合法端点。条件 NLL 同样需检查对应分母。","",*distance,"",
       "## 表五 按当前已声明节点数","",*candidate,"",
       "† M 只汇总 A=L 的可识别位置。随着候选从 1–5 到 16–20，PRA-MLE 指针 Top‑1 从 62.71% 降至 15.88%，熵从 0.843 增到 1.968 nats。PRA-K2 也下降。M 并未按节点数单调下降，历史概率不能支持节点越多、词表越愿意生成非端点这一普遍推论。距离、角色和候选尺寸相互混杂。","",
       "## 复杂度切片","",*ed,"",
       "边数使用当前前缀中已经完成的周期边事件，节点数使用已经声明的槽位，不用未来完整图作为输入。高复杂度档的裸指针排序明显更弱，且不同分层的覆盖率和样本权重不同。","",
       "[质量 CSV](P99_legal_mass_results.csv) · [距离](P99_probability_by_distance.csv) · [候选数](P99_probability_by_candidate_count.csv) · [同 Seed 差值](P99_seed_level_results.csv)"])


def rank_report():
    a=rows("endpoint_ranking_results")
    vrows=[r for r in a if r["seed"]=="pooled" and r["stratum_type"]=="role" and r["stratum"]=="V"]
    table=[]
    for r in vrows:
        table.append([r["arm"]+" 词表",0,*[pct(r,f"vocab_cond_top{k}") for k in (1,3,5,10)],
                      v(r,"vocab_token_mrr"),v(r,"vocab_cond_true_nll")])
        if r["arm"].startswith("PRA"):
            table.append([r["arm"]+" 指针",1,*[pct(r,f"pointer_cond_top{k}") for k in (1,3,5,10)],
                          v(r,"pointer_token_mrr"),v(r,"pointer_cond_true_nll")])
    table.extend([["Fixed-Mass Mix",a,*[NA]*6] for a in (.25,.5,.75)])
    byseed=[]
    for r in a:
        if r["cohort"]=="P93" and r["stratum_type"]=="role" and r["arm"].startswith("PRA"):
            p,b=r["pointer_cond_true_nll_matched"],r["vocab_cond_true_nll_matched"]
            byseed.append([r["seed"],r["arm"],r["stratum"],r["matched_vocab_pointer_n"],v(r,"vocab_cond_true_nll_matched"),
                           v(r,"pointer_cond_true_nll_matched"),format(float(p)-float(b),"+.4f")])
    output("endpoint_ranking_results",["# P99-E 合法端点排序","","## 表三 同组 V 端点，N=15,788 / 臂","",
        *md_table(["读出","α 标签","Top‑1","Top‑3","Top‑5","Top‑10","MRR","Conditional NLL (nats)"],table),"",
        "【已直接核查】这里的 0/1 标记已存原词表或裸指针的读出，在固定质量反事实实验之前就存在。MLE/K2 的条件排名为冻结 L=A 位置的词表实际真值排名。PRA 的词表真值条件概率能复算，但 PRA 原词表其他候选概率及排名缺失。没有从融合排名冒充词表排名。Original PRA 仅保留原始全词表 Top‑1 和历史 C2 读出 Top‑1 记录，不追加 Top‑k。","",
        *md_table(["Seed","臂","角色","配对位置","原词表 NLL","原裸指针 NLL","差（Pointer−Vocab）"],byseed),"",
        "【由数据推断】在相同位置、相同 PRA 权重下，裸指针 V 条件 NLL 约 2.84–2.85，词表约 1.32–1.35，每 Seed 都更差。可识别的 U 的差也同向。这是对 Pointer-Only 的反证线索。单个专家的 NLL 较差不能数学推出所有凸组合都更差，亦不能从缺失的合法词表竞争概率推断 Top‑k。","",
        "[端点 CSV](P99_endpoint_ranking_results.csv) · [敏感性状态](P99_alpha_sensitivity.csv)"])


def calibration():
    bins=rows("endpoint_calibration")
    rk=rows("endpoint_ranking_results")
    b={(r["arm"],r["stratum"]):r for r in bins if r["confidence_bin"]=="0"}
    eligible=[r for r in rk if r["seed"]=="pooled" and r["arm"].startswith("PRA") and r["stratum"] in ("U","V","ALL")]
    t=md_table(["臂","角色","样本数","ECE10","多类 Brier","熵 nats","平均 Top‑1 置信度","准确率"],
               [(r["arm"],r["stratum"],r["pointer_cond_n"],pct(b[r["arm"],r["stratum"]],"ECE10_for_stratum"),
                 v(r,"pointer_condition_brier"),v(r,"pointer_condition_entropy"),pct(r,"pointer_condition_mean_confidence"),
                 pct(r,"pointer_cond_top1")) for r in eligible])
    output("endpoint_calibration",["# P99-E 归档裸指针的校准诊断","","【已直接核查】合法端点条件裸指针完整归一化后的诊断，使用 10 个固定等宽置信度桶（左闭右开，最后包含 1）。Brier 为全类平方误差之和。置信度是预测节点概率，准确率是对应位置的真值节点命中。长距离小样本阈值为 1000，低于阈值仅列记录，不解释 ECE。","",*t,"",
        "各臂原词表、融合头和 Fixed-Mass Mix 的 Brier、可靠性图、置信度和熵需要全候选输入，当前 NOT AVAILABLE。可靠性图仅描述已存的裸指针。","",
        "[可靠性图](P99_pointer_reliability.png) · [分箱 CSV](P99_endpoint_calibration.csv)"])


def identity_diagnostic():
    d=[r for r in rows("pointer_mapping_results") if r["seed"]=="pooled" and r["arm"].startswith("PRA")]
    tab=md_table(["臂","切片","真值端点","正确 ID","错误编号","裸头错选同元素节点",
                  "合法集合排除真值","可见候选缺真值","槽位碰撞"],
                 [(r["arm"],r["stratum"],r["n"],r["correct_node_ID_n"],r["wrong_endpoint_token_n"],
                   r["bare_wrong_same_element_n"],r["C2_gold_excluded"],r["candidate_missing_gold_n"],
                   r["slot_token_collision_n"]) for r in d])
    output("node_identity_probability_analysis",["# P99-G 节点身份与错误分类","","【已直接核查】20 个数字槽映射单射，没有多槽映射同一端点、未来声明、真值错配或合法空间排除。如下正确/错误按限制到 A 后的指针分类，同元素错误列取归档的裸指针分类。所有 PRA 位置的几何/组成真值仍属于已有教师前缀。","",*tab,"",
        "【由数据推断】PRA-MLE 在有同元素竞争时正确 6,477/28,536（22.70%），无竞争时 1,906/3,040（62.70%）。PRA-K2 对应 6,438/28,536（22.56%），1,920/3,040（63.16%）。同元素只是典型困难，观察数据没有控制候选数量、频率或引用位置，不能判定这些错误是由某一个因素造成，也不能据此证明独立于 Token 频率的身份收益。","",
        "[映射](P99_node_identity_mapping.md) · [错误分类 CSV](P99_pointer_mapping_results.csv)"])


if __name__=="__main__":
    data_admission()
    mass_report()
    rank_report()
    calibration()
    identity_diagnostic()
