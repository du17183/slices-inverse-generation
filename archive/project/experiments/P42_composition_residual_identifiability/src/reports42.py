"""Build P42's numeric reports from the CPU receipts."""
from common42 import *

reports=HERE/"reports"
audit=read(DATA/"audit.json")
model=read(DATA/"model_results.json")
probe=read(DATA/"probe.json")
desc=read(DATA/"descriptive_uncertainty.json")
A=model["results"]["OOF_A"]
B=model["results"]["OOF_B"]
VA=model["results"]["LOCKED_VAL_A"]
VB=model["results"]["LOCKED_VAL_B"]
group=audit["descriptive"]["train"]


def report(name,s):
    (reports/f"P42_{name}.md").write_text(s.strip()+"\n")


def number(x,n=4):
    return "无法核查" if x is None else f"{x:.{n}f}"


def ci(a,n=4):
    return "无法估计" if a is None else f"[{a[0]:+.{n}f}, {a[1]:+.{n}f}]"


def metric(x,n=4):
    return f'{number(x["point"],n)} {ci(x["ci"],n)}'


bins="\n".join(f'| {r["label"]} | {r["count"]} | {100*r["fraction"]:.1f}% | {ci([100*v for v in r["ci"]],1)} pp |' for r in desc["train_pair_gap_bins"])
train=group
all_=audit["descriptive"]
sample="\n".join(f'| {name} | {a["structures"]} | {a["compositions"]} | {a["groups_ge2"]} | {a["groups_ge3"]} | {a["structures_in_repeats"]} | {a["labels_repeat_traced"]} | {a["groups_same_source"]} | {a["groups_verified_same_protocol"]} |'
                  for name,a in all_.items())
report("same_composition_statistics",f"""
# P42 同组成多结构的数据规模

【已直接核查】Train 1,847 条，经 P26 双向 StructureMatcher 核对后保留 1,847 个独立晶体，组成 1,819 种。重复组成只占 **27/1,819 = 1.48%**，按组成重抽 95% 区间 **[0.93%, 2.03%]**。1,792 种只含一个晶体，26 种各两个，唯一的三成员组为 Cu₃OF₅。Train 日期、核查范围与新 ID 都来自冻结快照的可复验台账。

| 范围 | 独立结构 | 组成 | ≥2 独立结构组 | ≥3 独立结构组 | 重复组成结构数 | 多结构且标签可追溯组 | 多结构同源组 | 多结构同协议已核实组 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{sample}

Train 与原 Validation 交集只有 2 种组成，各由 1 条独立 Validation 记录构成。Validation 自身每个组成仅一例，无法给同组 paired ordering。Train+Validation 合计 31 个候选同组成对均双向不匹配，未发现等价重复、源数值冲突或同结构形成能冲突。当前 31 对在冻结 StructureMatcher 容差下区分，结论不扩大到容差外的化学同质性。

| 训练组成的独立结构及标签记录 | 1 | 2 | 3 | ≥4 |
|---|---:|---:|---:|---:|
| 独立晶体数的组频 | 1792 | 26 | 1 | 0 |
| 快照标签记录数的组频 | 1792 | 26 | 1 | 0 |

图中并排给出两种完整分布，另一面板是 27 个重复组的组内形成能极差经验分布。 [分布图 PDF](../figures/composition_energy.pdf) · [图表数据](../figures/composition_distribution_source.csv) · [极差图数据](../figures/energy_range_distribution_source.csv) · [逐组成清单](../data/composition_group_manifest.csv) · [多结构清单](../data/multi_structure_compositions.csv)
""")

repeat=[r for r in csvrows(DATA/"multi_structure_compositions.csv") if r["scope"]=="train"]
highest=sorted(repeat,key=lambda r:float(r["span"]),reverse=True)[:5]
largest="\n".join(f'| {r["formula"]} | {r["groups"]} | {float(r["span"]):.5f} | {r["energy_order"]} |'.replace(r["groups"],r["groups"].replace("|"," / ")).replace(r["energy_order"],r["energy_order"].replace("|"," / "))
                  for r in highest)
er=[]
for key,x in train["energy"].items():
    u="(eV/atom)²" if key=="variance" else "eV/atom"
    digits=6 if key=="variance" else 4
    er.append(f'| {key} | {u} | {x["n"]} | {x["mean"]:.{digits}f} {ci(x["mean_ci"],digits)} | {x["median"]:.{digits}f} {ci(x["median_ci"],digits)} |')
gap=train["mean_abs_pair_gap_equal_formula_weight"]
report("within_composition_energy_analysis",f"""
# P42 同组成内形成能差异

【已直接核查】共有 27 个重复训练组成、55 个晶体、29 个不同结构对。以下是在快照上计算的组内均值、方差、极差、MAD 与独立结构差。方差分母为组大小 n。表中的区间按组成重抽 10,000 次，各组等权。

| 组描述量 | 单位 | 组数 | 组均值与 95% CI | 组中位数与 95% CI |
|---|---|---:|---|---|
{chr(10).join(er)}

每个组成内先平均成对绝对差，再对 27 个组等权。平均差 **{gap["mean"]:.4f} eV/atom**，95% CI {ci(gap["mean_ci"])}。分箱对保留全部 29 对；每个 bootstrap 回合按组成重抽，再用回合结构对数作分母。

| 绝对形成能差 eV/atom | 对数 | 比例 | 95% CI |
|---|---:|---:|---|
{bins}

最大的五个组跨度如下，列出用于逐条回查。没有按跨度改变录入、分桶或放行条件。

| 组 | 晶体组 | 极差 eV/atom | 快照排序 |
|---|---|---:|---|
{largest}

**可比性。** 27 个 Train 多结构组均同一 MP-20 快照、方法未核实。相同计算口径已核实、多源可复核、来源不明分别为 0、0、0 组。29 对中 12 对同晶系；它只控制空间群类别的部分因素。无同一晶体独立重复任务，不能估计标签重复噪声，不能确认组内排序的跨计算口径稳定性。最大极差 {train["energy"]["span"]["maximum"]:.5f} eV/atom，小差异可能与弛豫、数值收敛、参考及修正有关，当前数据无法拆解。一次快照对账排除了抄录冲突，不能给 0.01/0.05/0.10 赋予 DFT 显著性。 [逐组成排序](../data/composition_group_manifest.csv) · [结构对与同晶系](../data/within_composition_pairs.csv) · [来源](P42_data_provenance_audit.md)
""")

ids=("B0","C","C_ridge","C_RF","B1","B2","B3","B_peer")
def baseline(rows):
    tab=[]
    for code,q in rows:
        for spec in ids:
            if spec in q["models"]:
                m=q["models"][spec]
                tab.append(f'| {code} | {spec} | {m["rows"]}/{m["groups"]} | '+ " | ".join(metric(m[x],3) for x in ("mae","rmse","r2","spearman","pearson"))+" |")
    return "\n".join(tab)
report("composition_baseline",f"""
# P42 Composition baseline 与两套留出

| 数据与协议 | 模型 | 结构/组成 | MAE eV/atom | RMSE eV/atom | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|---|
{baseline((("Train OOF-A",A),("Train OOF-B",B),("锁定验证 A",VA),("锁定验证 B",VB)))}

主模型固定 ExtraTrees 128 树、min leaf=3、max features=.85；Ridge α=10、Random Forest 同树数和叶大小作组成预测敏感性，不在验证择优。B0 是训练折均值。C 只用元素比例、元素统计与种数。B1 额外用 CIF 原子数。B2 再加原晶系。B3 再加 SLICES 节点与序列长度，等价结构控制基线 K0。B_peer 取外训练折同组成已标注晶体的均值，作为 B 的强同类参考。它的标签在同一测试晶体拟合中不可见。

A 的整个组成按 GroupKFold 分成 5 折，1847 条每条均以未见组成预测。B 只评 55 个重复组晶体，按每个等价晶体组独立均衡分到 5 折，每条外验证结构有独立同组成邻居在训练。单例只支撑 B 的训练背景。不依据任何 Test 行训练。锁定 Validation 236 条为未见组成，2 条为已见组成，后者区间只反映两组离散重抽，不能确认。原始测试集继续封存。

**能解释多少变化。** 严格组成 C 的 OOF-A R² 为 {metric(A["models"]["C"]["r2"])}，MAE {metric(A["models"]["C"]["mae"])} eV/atom。锁定 A 验证结果方向一致。B 的高 R² 涉及不同配方之间的尺度，不能当成同配方 polymorph 区分力。均值 B_peer 的组内标签误差更接近数据实际间距。配对组 bootstrap 为 10,000 次，Spearman 每次按重抽权重计算中秩，恒定模型相关性缺失就报无法核查。区间不包含重新选择折或模型族的不确定性。 [模型全指标](../data/model_results.json) · [逐折身份](../data/cross_validation_splits.json) · [原验证读出](../data/locked_validation_predictions.csv)
""")

dev=[("C","严格组成"),("B3","组成+晶系+尺寸+长度"),("F5_K1","追加拓扑、几何与晶格"),
     ("R_controls","C + 残差头，在等结构控制"),("R_all","C + 残差头，在完整结构"),("R_all_ridge","C + Ridge 结构残差"),
     ("R_geometry_only","C + 纯几何残差头"),("B_peer","已知同组成训练均值")]
rr=[]
for label,d in dev:
    def q(x):
        return metric(x["models"][label]["mae"]) if label in x["models"] else "不适用"
    rr.append(f'| {label} | {d} | {q(A)} | {q(B)} | {q(VA)} | {q(VB)} |')
deltas=[]
keys=("F5_K1_minus_B3","R_all_minus_B3","R_all_minus_R_controls","R_all_minus_B_peer","R_all_ridge_minus_B3")
for ix,k in enumerate(keys):
    deltas.append(f'| {k} | '+" | ".join(metric(x["paired_comp_bootstrap"][k]) if k in x["paired_comp_bootstrap"] else "不适用" for x in (A,B,VA,VB))+" |")
res=[]
for title,ss in (("OOF-A",A),("OOF-B",B),("锁定 A",VA),("锁定 B",VB)):
    e=ss["residual"]
    res.append(f'| {title} | {ss["n"]}/{ss["compositions"]} | {metric(e["mean"])} | {e["sd"]:.4f} | {e["min"]:+.4f} 至 {e["max"]:+.4f} | {metric(e["seed_abs_shift"])} |')
report("residual_identifiability",f"""
# P42 样本外残差与结构特征的独立贡献

【已直接核查】残差用 rᵢ = Eᵢ−f_C^(−fold)(Cᵢ)。每个外训练集再做 5 折内部 OOF，用这些内层样本外残差拟合校正器。外验证的 y 从未进入基线拟合、残差标签生成或二阶段拟合。B 内折的单例可形成不含自身的训练残差，外评分仍限定重复组成。严格 A 内外均按组成隔离。保留模型种子两次扰动只评估 C 残差数值对 ExtraTrees 随机性的敏感性，取两次与主种子绝对差的较大值。

| 口径 | 结构/组成 | C 残差均值与 95% CI | SD | 范围 | C 随机种子变动 eV/atom |
|---|---|---|---:|---|---|
{chr(10).join(res)}

| 模型 | 预测 | OOF-A MAE | OOF-B MAE | 锁定 A MAE | 锁定 B MAE |
|---|---|---|---|---|---|
{chr(10).join(rr)}

| 左减右的 MAE 差，负值有利 | OOF-A | OOF-B | 锁定 A | 锁定 B |
|---|---|---|---|---|
{chr(10).join(deltas)}

【由数据推断】完整结构直回归在 A 的 MAE 比长度等已控基线更高；在 B 也未可靠改善。两段式 R_all 相对单段 B3 的 A 改善存在，加入拓扑/几何后的 R_all 却比同两段结构的 R_controls 误差增加 **.0059 eV/atom**，区间下界大于零。因此不能把校正增益归于新增结构描述。B 的同类训练平均误差 .0179，而 R_all 为 .1030，配对差 **+.0851 [+.0499,+.1299]**。已知组成场景下当前两段残差方案没有稳定超过这个参考。

仅一快照，跨来源控制或多源鲁棒性无法核查。R_all 对所估计 OOF 残差的 R²、相关和分布细节留在机器数据。即便某个 R² 正，也不能把估计残差等同于真正结构能量分量。验证是预测任务；生成学到组内调节仍需另外的干预实验。 [两层分割](../data/nested_residual_splits.json) · [估计残差和折号](../data/residual_dataset.csv) · [全部 OOF 预测](../data/oof_predictions.csv) · [逐模型效果](../data/model_results.json)
""")

rank=[]
for key in ("A","B"):
    for g,ds in probe["ranking"][key].items():
        for k in ("random","C","F1","F2","F3","F4","F5_K1","R_all"):
            o=ds["models"][k]
            rank.append(f'| {key} | {float(g):.2f} | {k} | {ds["groups"]}/{ds["pairs"]} | {metric(o["direction_accuracy"],3)} | {metric(o["signed_gap_spearman"],3)} |')
feat=[]
for k,name in (("C","组份比 F0"),("F1","F0 加晶系"),("F2","F0 加节点数"),("F3","F0 加周期及图统计"),
               ("F4","F0 加不含元素向量几何"),("F5_K1","F0 加全部可靠结构"),("R_all","嵌套残差组合")):
    feat.append(f'| {k} | {name} | {metric(A["models"][k]["mae"])} | {metric(B["models"][k]["mae"])} |')
s=probe["shortcuts"]
report("structure_residual_probe",f"""
# P42 结构特征消融、组内检索与组成捷径

| 模型 | 输入 | A MAE eV/atom | B MAE eV/atom |
|---|---|---|---|
{chr(10).join(feat)}

图描述采用 P41 已验证的边记录比例、非零周期边、平行边和自环。CIF 结构用不含元素的 P30/P38 径向及角直方、体积与尺度标准化晶格。已锁的 Train P38 指纹复用 1,847 条，22 条独立复算精确相符，Validation 238 条使用同函数。两种固定 symprec 与历史晶系列一致才使用空间群，共 2,053/2,085 个，32 个设缺失类别。N 与 CIF 原子数在本冻结数据中的形成能秩相关一致到显示精度，长度是 SLICES 转写的结构统计，均可成为规模捷径。一个数据源下，晶系与来源关联无法估计。 [逐结构特征](../data/crystal_group_manifest.csv) · [P41 标签](../../P41_coarse_to_fine_generation/reports/P41_coarse_label_audit.md)

【已直接核查】Train OOF-A，去掉元素计数后，几何指纹仍可识别是否含氧。AUROC **{s["oxygen_auc"]:.4f} {ci(s["oxygen_auc_ci"])}**，459/1,847 含氧，1,819 组成，2,000 次组重抽。仅看完全不同组成的预测准确度会混入这一信号。组内几何距离与 |ΔE| 的 Spearman 为 **{metric(s["same_composition_distance_abs_gap"]["spearman"])}**，27 组、29 对。它主要支持有些几何差较大者也有较大快照数值差，不能确定哪一结构能量更低，也不能区分同计算方法内的排序和方法噪声。

组内排序报告每组等权方向正确率，平预测计 0.5。A 两结构都属于同一组成外折，以同模型比较。B 专门把一组里的两结构同时留出，仍有相同组成训练样本，资格仅一个三成员组。0.01 是预定的去小差敏感性，不是筛选标签。B 单组的跨组 95% CI 无法估计，不输出人为窄区间。

| 协议 | 差值下限 eV/atom | 评分 | 组数/对数 | 方向正确率与 95% CI | 有符号差 Spearman 与 95% CI |
|---|---:|---|---|---|---|
{chr(10).join(rank)}

F5 对 A 的 ≥.01 子集有正向信号，完整 27 组区间跨 .5，配对 B 无法独立复核。已知组成内的组排序和组成留出的机制门均不足。这些结果不支持启动生成算法训练。 [配对与重复折预测](../data/within_composition_ranking_predictions.csv) · [重抽及捷径诊断](../data/probe.json)
""")
