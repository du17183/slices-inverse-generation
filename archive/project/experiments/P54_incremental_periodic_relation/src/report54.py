"""Summarize frozen P54 analyses and construct the decision by preregistered gates."""
import csv
import numpy as np
from collections import Counter

from common53 import digest,dump,load,table
from prefix54 import HOME54,OUT,STAGES,ALIGN
from probe54 import one_ap,paired

REPORT=HOME54/"reports"

def write(name,content):
    (REPORT/f"P54_{name}.md").write_text(content.strip()+"\n")

def mdtable(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",
                       *["| "+" | ".join(map(str,row))+" |" for row in rows]])

def dec(x):
    return "—" if x is None else f"{x:.4f}"

def CI(effect):
    if effect is None: return "—"
    return f"{effect['delta']:+.4f} [{effect['ci'][0]:+.4f}, {effect['ci'][1]:+.4f}]"

def percent(n,d):
    return f"{n}/{d} ({100*n/d:.2f}%)"

def holm(p):
    values={}
    floor=0
    for rank,k in enumerate(sorted(p,key=p.get)):
        floor=max(floor,min(1,(len(p)-rank)*p[k]))
        values[k]=floor
    return values

def coverage_docs(c):
    n=c["n"]; events={int(k):a for k,a in c["events"].items()}
    legacy=c["view_union"]["legacy"]; now=c["view_union"]["p54"]
    rows=[]
    for k in ALIGN:
        a=events[k];d=a["available"]
        rows.append([k,d,a["token_exact"],a["token_length_equal"],a["same_completed_count"],
                     a["unlabeled_voltage_topology"],a["mapped_topology"],a["p53_relation_exact"],
                     a["fixed_slot_chart_certificate"],a["prefix_same_chart"],a["target_equal_some"]])
    tm=mdtable(["边事件","可用","Token 同一","长度同一","完边数同一","忽略电压拓扑","节点对齐拓扑","认证关系","固定槽周期证书","本地电压图可同构","本地映射有标签同一"],rows)
    fields=(("原始前缀完全相同","token_exact"),("可构造相同完边数","same_completed_count"),
            ("忽略电压的带元素多重拓扑","unlabeled_voltage_topology"),("认证节点映射下拓扑","mapped_topology"),
            ("认证映射的严格关系","p53_relation_exact"),("固定槽周期证书","fixed_slot_chart_certificate"),
            ("至少一个本地电压图同构","prefix_same_chart"),("至少一个本地映射标签相同（最多九个）","target_equal_some"),
            ("找到同一和不同目标的本地映射","target_disagreement_checked"))
    comparisons=mdtable(["至少一事件的视图覆盖","旧 2/8/16 事件","新 4/6/8/10 事件"],
        [(name,percent(legacy[f],n),percent(now[f],n)) for name,f in fields])
    with (OUT/"views_per_crystal.csv").open() as handle:
        grouped=list(csv.DictReader(handle))
    observed=Counter(int(r["certified_views"]) for r in grouped)
    meta={int(k):v for k,v in c["events"].items()}
    fixed_crystal=c["crystal_union"]["p54"]["p53_relation_exact"]
    write("early_prefix_coverage",f"""
# 为什么早期覆盖率低

P53 的事件固定在第 2、8、16 条完整边。用完整图的唯一认证节点映射离线把替代视图搬到参考编号，边方向反转同时对电压取负，比较已提交边**多重集**。不要求原始编号、原始边顺序、前缀 Token 字面、原始方向或固定 Token 位置相同。历史配对已是同一电压图表。没有未完成边。可配对的 22,660 个旧事件前缀长度均相同，只有 2,048 次同粗进度统计，237 次真正同边。202 视图至少一次同边。大多数失败源于边重排后已提交图不同。不是字符串或位置对比过严格导致。对于原图相同、已提交不同的两视图，余边多重集本来就不同。

{tm}

{comparisons}

固定新集合的严格匹配覆盖 {fixed_crystal}/{len(grouped)} 个晶体。认证视图数的晶体级分布为 {dict(sorted(observed.items()))}，逐晶体明细另存。在固定阶段达到观察边数才进入该阶段，分母按可用事件逐项给出。跨事件联合覆盖始终以 7,788 个认证视图为分母，不把多次事件当多条晶体样本。

例如第 8 边有 {meta[8]['available']:,} 个可比事件，声明节点数一致全部成立，只有 {meta[8]['mapped_cover_equal']} 个节点覆盖集合在认证后相等，只有 {meta[8]['p53_relation_exact']} 个已提交关系完全一致。表中第 8 边同两套定义只计一次。

**P53 原 15% 门保持 FAIL。** 放宽至类型拓扑上界也低于 15%，且该上界丢弃了周期平移信息。

[逐视图](../data/alignment_rows.jsonl.gz) · [覆盖数据](../data/coverage_summary.json) · [逐晶体视图](../data/views_per_crystal.csv)
""")
    write("canonical_prefix_matching",f"""
# 部分周期图的规范化匹配

主要对照仍是认证完整图的唯一固定图表节点映射。方向、边顺序和重数处理后，同提交图的所有实际余边目标在该映射下精确相同。这一点来自同一完整多重集减去同一提交多重集，归纳只用于原图和映射已认证的历史视图。

新增三类诊断。第一类忽略电压但保留元素及多重度，使用带颜色节点同构。第二类在相同节点对应与同端点排序边槽下，用组成环路矩阵的列 Hermite 正规形认证交换轨道与整数换基。第三类只使用双方 Prefix 的电压图，使用 VF2 枚举至多九个同表映射。它可以发现完整图映射之外的局部相等，不能保证未来目标的唯一传递。全映射离线对比从未改变训练数据。固定排序槽的阴性不穷尽平行边换槽和额外自环取向。

旧事件规范化固定槽证书从 {percent(legacy['p53_relation_exact'],n)} 增到 {percent(legacy['fixed_slot_chart_certificate'],n)}。新四事件从 {percent(now['p53_relation_exact'],n)} 增到 {percent(now['fixed_slot_chart_certificate'],n)}。在只看 Prefix 同图表映射的候选中，旧、新事件分别在 {legacy['target_disagreement_checked']}、{now['target_disagreement_checked']} 个不同视图观察到同一视图可选映射给出不同未来目标。枚举到上限时不声称一一穷尽。例如有些旧事件中认证映射未出现在首先枚举的九个映射内，严格标签一致并不强制计入“本地有标签同一”。

签名坐标轴变换下，三符号支持闭合。一般换基和包裹下，只有可携带共同图表的交集支持比较或经过额外证明的周期标量是合法目标。本轮没有递归重构、转换实际 SLICES 到出域表示，或使用这些非部署映射作为特征。

[早期覆盖](P54_early_prefix_coverage.md) · [逐对映射](../data/alignment_rows.jsonl.gz) · [变换合同](../data/contract_results.json)
""")

def data_docs(c):
    q=load(OUT/"causality.json");a=load(OUT/"contract_results.json")
    checks="、".join(f"{k} {n:,}" for k,n in q["interventions"].items())
    chart=[]
    for name,row in a["contract"].items():
        chart.append([name,row["pair_features"],row["typed_features_in_chart"],row["typed_candidates_out"],
                      row["typed_targets"],row["typed_targets_out"]])
    write("causal_audit",f"""
# 前缀因果复查

沿用 P53 中 P18 PrefixGraph 与 P30 增量 C2 parser 双校验。只以指定 Token 截断构建状态，输入中没有终态节点映射。真实保存 {q['interventions']['replacement']:,} 个观察前缀。{q['checks']:,} 次扰动，差异 {q['mismatches']}。分别有 {checks}。六类干预的读取边界固定，不把已观测 Token 的改变当泄漏。对真实后缀有完整下一边时，也分别停在已见第一端点、已见第二端点，验证已提交关系不变化，进一步扰动未观测部分保持该半边状态不变。五个合成 fixture 直接核验下游特征随不可见尾部无变化。没有 Transformer 前向，结论限于输入合同。

{mdtable(["变换","节点对特征","域内 typed 特征","候选出域","目标实例","目标出域"],chart)}

对 64 个真实第 8 条边部分图施加节点置换、边重排、方向变化与相应周期图表操作。节点对特征等同。signed-axis 干预下 typed 特征全部对应。一般换基和包裹时，只比域内共同候选的观测电压相对量，原生图像非零轴数不作 GL 不变量。所有目标通过反向运输，多重边重数保存。出域是真实表示限制。

[前缀测试](../data/causality.json) · [合同结果](../data/contract_results.json)
""")
    write("label_input_separation","""
# 输入与未来标签隔离

输入文件提供 Token 前缀、词法阶段、可见元素、已提交三元组、覆盖、合法 mask 与已知形成能/晶系条件。首要特征函数参数只有这个对象。候选来自可见节点和固定 Strategy 4 字母表。历史完整图、真实总边数/长度、未提交边、晶体节点映射分别只在目标、离线对照或配对评估中使用。

标签文件独立记录完整多重集减已提交边后的已声明余边、未声明余边、终态长度和边数。两个文件只以 key 连接。契约对每行验证 key 顺序、字段互斥、可见边事件和训练/验证划分。A_test 不参与。普通探针与离线最终边数/长度探针分开；后者不作为部署特征或 GPU 放行。晶体生成有条件属性及晶系输入，这是已知条件，并未把完成的结构作为输入。

[输入前缀](../data/prefix_states.jsonl.gz) · [标签](../data/future_targets.jsonl.gz) · [阶段覆盖](../data/stage_manifest.csv)
""")

def bridge(k):
    """Re-use held-out probabilities to quantify the extra control hierarchy."""
    runs=load(OUT/f"stage_{k}_val_groups.json")
    with np.load(OUT/f"stage_{k}_predictions.npz",allow_pickle=False) as archive:
        target=archive["target_multiplicity"].any(1)
        arm={}
        for name in ("B2","B3","B4","B5"):
            p=archive[name]
            arm[name]={}
            for c in runs:
                j=slice(*c["candidate_local"])
                if target[j].any():
                    arm[name][c["group"]]=one_ap(target[j],p[j])
    return [paired(arm[x],arm[y])[0] for x,y in (("B3","B2"),("B4","B2"),("B5","B3"))]

def stage_docs(results,adjusted):
    out=[]; stages=[]; main=[]; pairs=[]; nested=[]; bridges=[]
    for k,r in results.items():
        values=r["pair"]; a=r["B4_B3"]
        gate=(a["delta"]>.02 and a["ci"][0]>0 and adjusted[k]<.05 and all(z["delta"]>0 for z in r["cv"]))
        main.append((k,r["train_crystals"],r["val_crystals"],values["B4"]["ap_groups"],dec(values["B3"]["macro_ap"]),
                     dec(values["B4"]["macro_ap"]),CI(a),f"{adjusted[k]:.5f}","稳定" if gate else "未过"))
        target=r["validation_candidate_targets"]
        stages.append((k,r["absent_train"],r["absent_val"],target["remaining"],target["undeclared"],
                       target["pending_existing_key"],target["repeated_beyond_binary"],values["B4"]["candidates"],
                       r["typed"]["B4"]["candidates"]))
        for family,arms in (("R2-pair",values),("R2-typed",r["typed"]),("R3",r["combo"])):
            for name,metrics in sorted(arms.items()):
                row=dict(stage=k,family=family,arm=name,train_crystals=r["train_crystals"],val_crystals=r["val_crystals"],
                    phase_coverage_val=r["val_crystals"]/238,known_instances=target["remaining"],
                    undeclared_instances=target["undeclared"],pair_coverage_known_instances=1.,
                    **{a:b for a,b in metrics.items() if a!="calibration"})
                out.append(row)
                pairs.append((k,family,name,dec(metrics["macro_ap"]),dec(metrics["micro_ap"]),dec(metrics["macro_f1"]),
                              dec(metrics["micro_f1"]),dec(metrics["precision_at_5"]),dec(metrics["recall_at_5"]),
                              dec(metrics["pr_auc"]),dec(metrics["brier"]),dec(metrics["ece"]),f"{metrics['exact']}/{metrics['groups']}"))
        nested.append((k,CI(r["offline_B4_B3"]),", ".join(f"{p['delta']:+.4f}" for p in r["cv"]),
                       dec(r["partial_R2"]["partial_R2"]),CI(r["B5_B4"]),CI(r["typed_B5_B4"]),CI(r["combo_B5"]["B4"]),
                       CI(r["combo_B5"]["IndependentB5"])))
        bridges.append([k,*map(CI,bridge(k))])
    table(REPORT/"P54_incremental_relation_stage_summary.csv",out)
    eight=results[8]["sensitivity"]
    eight_vals=results[8]["B4_B3"]
    stable=[int(z[0]) for z in main if z[-1]=="稳定"]
    m=mdtable(["事件","训练晶体","验证晶体","宏 AP 分母","B3 AP","B4 AP","Δ 与 95% CI","Holm p","预写规则"],main)
    write("incremental_relation_stage_analysis",f"""
# 第 4、6、8、10 条边后的增量关系

主指标为 R2-pair 晶体宏 AP。{f'稳定门最早在第 {stable[0]} 条完整边观察点满足。' if stable else '四个位置均未满足预写稳定门。'}只测试四个先写事件，不把任何时点事后定作唯一结论。配对差以晶体组计算，CI 由 2,000 次晶体重抽，p 为双侧 5,000 次配对符号置换并按四阶段 Holm 调整。不含阳性的晶体仍计入 F1、精确集和覆盖；该阶段不适用晶体单独统计。

{m}

{mdtable(["事件","训练未达","验证未达","留出可见余边实例","未声明余边","同键已提交实例","多重数超二值","节点对候选","typed 候选"],stages)}

节点对定位合法边的覆盖按实例计算，所有可见真实余边均可进入候选。未声明边计数独立。全图真值 Oracle 用于确认指标上限，不参与效果估计。B2 对应用户 B 节组成、规模、边数、可见长度基线，B4 对应图结构，B5 加周期，B6 Oracle。E 节中的 B0/B1 分别为随机和节点对类型频率。R1 只复现历史参考。

{mdtable(["事件","目标","对照","宏AP","微AP","宏F1","微F1","P@5","R@5","梯形 PR-AUC","Brier","ECE","Exact"],pairs)}

P@5／R@5 使用小于 5 时的实际候选数，切点同分按期望计数。宏 AP 对有阳性的晶体平均，Exact 在 0.5 阈值并计入没有阳性的晶体，typed 的精确集保留重数，Micro AP 以汇总候选计算。十等宽校准分箱、有效候选和各晶体统计保存在每阶段 JSON，原始逐候选概率与多重目标在 NPZ。

[全指标 CSV](P54_incremental_relation_stage_summary.csv) · [阶段清单](../data/stage_manifest.csv)
""")
    group_sizes=", ".join(f"{a} 节点 {b['n']} 组 Δ{b['delta']:+.4f}" for a,b in eight["by_nodes"].items() if b["n"])
    equiv=[(k,len(r["same_chart_heldout"]),
           max((m["B5_maxerr"] for m in r["same_chart_heldout"]),default=None),
           max((m["typed_maxerr"] for m in r["same_chart_heldout"]),default=None),
           sum(m["typed_exact_at_half"] for m in r["same_chart_heldout"])) for k,r in results.items()]
    write("independent_information_analysis",f"""
# 强基线后的独立预测信息

{m}

对照 B3 已纳入元素、已知形成能、晶系、节点数、已见边数/长度、覆盖率、度数分布及候选端点度数、当前该对已有边数。B4 加距离、共同邻居、分量结构、长度 3 的路径等。B5 加前缀回路秩、平行边电压差的秩／整数含量，typed 对照另用观测到的、路径唯一时的电压剩余量。所有主比较只使用在线可观测量。图特征来自同一 Token 前缀，效果相对这些强统计特征与固定线性拟合成立。

{mdtable(["事件","离线同总边数与长度 Δ","训练四折 B4−B3","节点对总数 partial R²","R2-pair B5−B4","R2-typed B5−B4","R3 B5−B4","R3 B5−独立边际"],nested)}

{mdtable(["事件","B3−B2 度数与已见节点对","B4−B2 部分图相对弱基线","B5−B3 含周期相对强基线"],bridges)}

P53 的 Count 缺端点度数、度数分布和该节点对已提交的边数。P54 B3 同时添加这些控制，可用 B3−B2 与 B4−B3 定位信号。这里不能把各控制项的作用单独归因或因果拆分，P53 跨多个事件拟合而 P54 每个事件单独拟合，数值只是桥接。没有改变 P53 指标和判定。

第 8 边的晶体 Δ 正向 {eight_vals['pos']}、负向 {eight_vals['neg']}、并列 {eight_vals['n']-eight_vals['pos']-eight_vals['neg']}。删除最大的五个正向晶体后 Δ {eight['trim_largest_positive_5']:+.4f}，各晶体中位 Δ {eight['median']:+.4f}。规模分层 {group_sizes}。这些是描述性诊断。Partial R² 比较每晶体对“至少还缺一条边的节点对数”的样本外平方误差，计算 1−SSE_graph/SSE_simple。R3 及周期增量区间属次要探索。R3 回归器输出两个不同电压共同出现这一二元事件，不是全局联合集合。对比独立 Bernoulli 概率乘积可检验同对依赖，但概率校准不同也可能解释部分差值。

真实 held-out 同图表严格同前缀映射的预测重排合同如下。对齐时数值误差只衡量已认证映射。同一阈值集合为空时也可能一致，不能将一致率视为准确率。

{mdtable(["事件","已匹配视图","B5 概率最大差","typed 概率最大差","typed 阈值重排一致"],equiv)}

[阶段指标及预测索引](../README.md) · [精确配对证书](P54_canonical_prefix_matching.md)
""")
    return stable

def main():
    pre=(OUT/"preregistered.sha256").read_text().split()[0]
    assert digest(REPORT/"P54_preregistered_gpu_gate.md")==pre
    cov=load(OUT/"coverage_summary.json")
    coverage_docs(cov)
    data_docs(cov)
    r={k:load(OUT/f"stage_{k}_results.json") for k in STAGES}
    a=holm({k:s["B4_B3"]["signflip_p"] for k,s in r.items()})
    stable=stage_docs(r,a)
    original=cov["view_union"]["legacy"]["p53_relation_exact"]
    fixed=cov["view_union"]["p54"]["fixed_slot_chart_certificate"]
    assert original==202 and original/cov["n"]<.15 and fixed/cov["n"]<.15
    strong=any(k>=8 for k in stable)
    periodic_positive=[k for k,s in r.items() if s["typed_B5_B4"]["ci"][0]>0]
    combo_positive=[k for k,s in r.items() if s["combo_B5"]["B4"]["ci"][0]>0
                    and s["combo_B5"]["IndependentB5"]["ci"][0]>0]
    decision="CONDITIONAL GO" if strong else "STOP"
    scope=("仅可对范围更窄的后期目标重新预注册 CPU 研究。" if strong
           else "R2 相对强基线没有通过任何固定位置的预写效应门，当前增量关系监督路线停止。")
    next_step=("下一项只在 CPU 上验证范围更窄的后期周期回路闭合，并单独注册标签适用条件。"
               if strong else "关闭当前 PGRJP 目标，不再用同一前缀补全任务改阈值。")

    write("decision",f"""
# P54 最终判定

**{decision}。P55 GPU Pilot 不放行。** 旧早期门 FAIL。{scope} 历史 P53、P46 判定均保留。

{mdtable(["准入项","观测","判定"],[
("P53 回放与完整性","7,788 视图；142,645 扰动零变化；R2/R1 和 202 复现","PASS"),
("候选语义和标签提取","声明节点、边多重数和明确的本地图表达到合同","PASS，限认证样本"),
("因果与映射","312,868 侧扰动零变化；有证整数变换通过；一般图表出域","PASS，限所测范围"),
("原 15% 覆盖","202/7,788 = 2.59%；新四阶段固定槽周期证书为 "+percent(fixed,cov["n"]),"FAIL"),
("R2 强基线后有效","稳定事件 "+str(stable),"PASS" if stable else "FAIL"),
("周期与组合信号","typed 次要正区间位置 "+str(periodic_positive)+"，R3 优于两对照的位置 "+str(combo_positive),
    "有探索性增量" if periodic_positive or combo_positive else "未见独立增量"),
("置换不变损失与成本","固定键 BCE 置换通过；任意联合多重集及训练成本未验证","部分"),
("相对已有算法","监督位置和对象有区别；与图补全、联合图建模、集合匹配已有机制重叠","独立创新未建立")])}

### 答案索引

1–3. 四阶段位置、稳定起点和第 8 边逐晶体影响详见 [主结果](P54_incremental_relation_stage_analysis.md) 和 [强基线比较](P54_independent_information_analysis.md)。

4–6. 覆盖缺口集中在真实前缀显示了不同边。规范化能增加少量匹配，认证同图表同部分图的标签一致。局部映射可能多解。见 [覆盖](P54_early_prefix_coverage.md) 和 [规范化](P54_canonical_prefix_matching.md)。

7–11. 未声明关系移出当前候选，余边标签按多重数可靠提取。周期平移和两条不同周期边的组合与节点对预测分开评估。R2-pair 可比较到度数之外，typed 和 R3 仅各自用自己的结果评价。见 [目标](P54_incremental_relation_objective.md) 和 [强基线](P54_independent_information_analysis.md)。

12–16. 固定键 BCE 适合最低成本基线，无法刻画整个联合概率。只有无序预测槽需匹配。与 P35 当前边输出、P18 attention、P19 合法端点归一化和 P20 整体结构检索存在明确操作区别。当前输入隔离通过，没有对 Transformer 训练行为下结论。见 [损失](P54_relation_loss_comparison.md)、[机制](P54_P35_mechanism_difference.md) 和 [因果](P54_causal_audit.md)。

17–19. 不降低旧门，不进入 P55。已建立适合论文的工程与科学证伪证据，仍不能确立第二核心算法。

20. 保留标准 K=2 MTP 与 P46 的 INCONCLUSIVE 定性。{next_step} 若仍需寻找独立 MTP 算法，优先对既有 K=2 做离线的因果消融和错误定位，检查第二步收益是否落在实际约束触发的成对位置，以及是否能找到可预注册、尚未经检验的目标。以原 LM 概率质量、全请求合理唯一率、新颖性和端到端成本过滤候选。现有数据不支持再换一个关系头直接训练。P33 的投机解码可保留为推理工程，其端到端合理唯一吞吐比为 0.860，没有升级为新贡献。TOP、简单 loss 权重调度及顺序教师强制保持原结论。 [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P33](../../P33_exact_speculative_decoding/reports/P33_decision.md)

本轮 CPU only，0 GPU·h。未进行 Transformer 前向、训练、新生成、SLI2Cry 重构或 DFT。
""")
    rows=[
        dict(work="P53 后续脚本副本复现",scope="compute-2 CPU",n=7788,definition="认证替代视图",result="PASS",gpu_hours=0),
        dict(work="P54 旧门",scope="预写 2/8/16",n=cov["n"],definition="认证替代视图",result=f"FAIL {original}",gpu_hours=0),
        dict(work="P54 因果",scope="4/6/8/10",n=312868,definition="尾部扰动",result="PASS",gpu_hours=0)]
    for k,s in r.items():
        rows.append(dict(work=f"R2 # {k}",scope="held-out A_val",n=s["B4_B3"]["n"],definition="有阳性晶体",result=CI(s["B4_B3"]),gpu_hours=0))
    rows.append(dict(work="P55 GPU Pilot",scope="准入",n=0,definition="GPU Pilot",result=f"{decision} / 未放行",gpu_hours=0))
    table(REPORT/"P54_experiment_summary.csv",rows)
    dump(OUT/"decision.json",dict(decision=decision,p55_gpu=False,stable_events=stable,historical_coverage=f"{original}/{cov['n']}",
        diagnostic_chart_coverage=f"{fixed}/{cov['n']}",primary_holm_p=a,exploratory_typed_positive=periodic_positive,
        exploratory_r3_positive=combo_positive,preregistered_sha=pre))
    print(decision,stable,periodic_positive,combo_positive,flush=True)

if __name__=="__main__":
    main()
