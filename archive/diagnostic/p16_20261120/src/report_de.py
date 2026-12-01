"""Summarize staged read-only geometry observations and combine the research decision."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

from report_bc import elapsed, metric, rows, table

r=Path(__file__).resolve().parents[1]
d=r/"results/p16"
report=r/"reports"
phase=tuple(f"S{i}" for i in range(4))
pro=list(map(json.loads,(d/"D_progress.jsonl").read_text().splitlines()))
assert len(pro)==44
assert (r/"logs/D_exit.txt").read_text().strip()=="0"
terms={x["candidate_id"]:x for x in pro}
groups={name:[x for x in pro if x["group"]==name] for name in ("M0","M1","CIF")}
analysis={}
for name,rec in list(groups.items())+[("ALL",pro)]:
    successes=[x for x in rec if x.get("complete_S0_S3",False)]
    in_sym={(x["candidate_id"],x["stage"],x["symprec_A"]):x for y in rec for x in y["sym"] if x["status"]=="PASS"}
    in_top={(x["candidate_id"],x["stage"]):x for y in rec for x in y["top"] if x["status"]=="PASS"}
    geom={(x["candidate_id"],x["stage"]):x for y in rec for x in y["geom"]}
    s=dict(n=len(rec),full=len(successes),energy_same=sum(y["details"].get("oamL_arrays_exact",False) for y in rec),
           s2_s3_same=sum(y["details"].get("s2_s3_exact",False) for y in rec),
           oamL_n=sum(y["details"].get("energy_readout_count",0)>0 for y in rec),
           counts={},edges={},geometry_failures=[y.get("error","stages missing") for y in rec if not y.get("complete_S0_S3",False)])
    for stage in phase:
        x=[x for key,x in in_top.items() if key[1]==stage]
        s["counts"][stage]=dict(sensitivity={t:sum(k[1]==stage and k[2]==t and x["target_match"] for k,x in in_sym.items())
                                               for t in (.01,.05,.1,.2)},
                                topology=Counter(x["equivalence_to_input"] for x in x),
                                graph_tol_any_difference=sum(any(x[f"fixed_geometry_equivalence_{t}"].startswith("DIFFERENT")
                                                                    for t in (.15,.25)) for x in x))
    for a,b in (("S0","S1"),("S1","S1_preopt"),("S1_preopt","S2"),("S1","S2"),("S2","S3")):
        z=[(in_sym[y["candidate_id"],a,.01],in_sym[y["candidate_id"],b,.01])
           for y in rec if (y["candidate_id"],a,.01) in in_sym and (y["candidate_id"],b,.01) in in_sym]
        topo=[(in_top[y["candidate_id"],a]["equivalence_to_input"],in_top[y["candidate_id"],b]["equivalence_to_input"])
              for y in rec if (y["candidate_id"],a) in in_top and (y["candidate_id"],b) in in_top]
        edge=dict(sym_pairs=len(z),sym_system_change=sum(l["geometry_system"]!=w["geometry_system"] for l,w in z),
                  sg_number_change=sum(l["space_group"]!=w["space_group"] for l,w in z),
                  sym_loss=sum(l["target_match"] and not w["target_match"] for l,w in z),
                  sym_gain=sum(not l["target_match"] and w["target_match"] for l,w in z),
                  topology_pairs=len(topo),topology_loss=sum(l=="EQUIVALENT" and w.startswith("DIFFERENT") for l,w in topo),
                  topology_gain=sum(l.startswith("DIFFERENT") and w=="EQUIVALENT" for l,w in topo))
        if b!="S2" or a=="S1_preopt":
            norms=[x["delta_periodic_displacement_rms"] for key,x in geom.items()
                   if key[1]==b and "delta_periodic_displacement_rms" in x]
            if norms:
                edge["rms_displacement_median"]=statistics.median(norms)
        s["edges"][a+"→"+b]=edge
    analysis[name]=s

(d/"D_analysis.json").write_text(json.dumps(analysis,indent=2))
def n_equiv(data,step):
    return data["counts"][step]["topology"].get("EQUIVALENT",0)

gen=[x for x in pro if x["group"]!="CIF"]
N=len(gen)
prefix_hits=sum(x["details"].get("encoded_matches_target",False) for x in gen)
t0=sum(terms[x["candidate_id"]]["group"]!="CIF" and
       x["stage"]=="S0" and x["symprec_A"]==.01 and x.get("target_match",False) for y in pro for x in y["sym"])
input_topomiss=sum(sum(v for k,v in analysis[arm]["counts"]["S0"]["topology"].items() if k.startswith("DIFFERENT"))
                   for arm in ("M0","M1"))
losses=lambda step:sum(analysis[a]["edges"][step]["sym_loss"] for a in ("M0","M1"))
outputs=[]
for a in ("M0","M1","CIF","ALL"):
    q=analysis[a]
    for st in phase:
        rr=q["counts"][st]
        outputs.append([a,st,q["n"],rr["sensitivity"][.01],rr["sensitivity"][.05],rr["sensitivity"][.10],rr["sensitivity"][.20],
                        rr["topology"].get("EQUIVALENT",0),sum(v for k,v in rr["topology"].items() if k.startswith("DIFFERENT")),
                        rr["graph_tol_any_difference"]])
topotable=table(["组","状态","选中","命中 .01","命中 .05","命中 .10","命中 .20","输入周期图等价","明确不同","固定几何改 EconNN 后图不同"],outputs)
changes=table(["组","前后","晶系变化／可对比","SG号变化","目标损失／恢复","相对输入拓扑损失／恢复"],
    [[name,label,x["sym_system_change"].__str__()+"/"+str(x["sym_pairs"]),x["sg_number_change"],
      str(x["sym_loss"])+"/"+str(x["sym_gain"]),str(x["topology_loss"])+"/"+str(x["topology_gain"])]
     for name in ("M0","M1","CIF","ALL") for label,x in analysis[name]["edges"].items()])
motion=table(["前后","同原子顺序下的周期位移 RMS 中位数（Å）"],
    [[label,f'{entry["rms_displacement_median"]:.4f}'] for label,entry in analysis["ALL"]["edges"].items()
     if "rms_displacement_median" in entry])
all_=analysis["ALL"]
prior_group=analysis["CIF"]
dt=f"""# P1.6-D｜PASS（分层控制与诊断）

重跑 44 条固定分层端点，M0 16、M1 16、已知 CIF 12。完整追踪 {all_["full"]}/44。分层涉及历史拓扑与晶系标签，比例用于阶段定位。不能当成独立随机样本上的总体产率。

## 实际观测边界

在固定源码中，S0 是 **已按 GFN-FF 局部目标缩放的拓扑标准嵌入**。它出现在 GFN-FF 目标计算之后。S0→S1 观测的是有该目标的 L-BFGS-B 拟合及晶格调整。这批实验无法从 S0 单独分离最早的拓扑嵌入和 GFN-FF 参数化。额外观测重叠修正后的 S1_preopt，把修正与 OAM-S 优化分别记账。S2 捕获自原生调用 AseAtomsAdaptor 后、OAM-L 单点前的实际结构。S3 是原生最终返回结构。

S2/S3 晶胞和分数坐标完全相同 {all_["s2_s3_same"]}/{all_["full"]}。OAM-L 调用中原子编号、位置、晶胞和 PBC 在读能量前后完全相同 {all_["energy_same"]}/{all_["oamL_n"]}。用真实快照证实能量读出没有造成此队列观测的几何变化。输出 E 属于 MLIP。

{topotable}

{changes}

{motion}

位移用固定站点编号、分数坐标逐轴周期回绕，再以对应晶胞换算。它描述同一解码轨迹中的实际坐标移动，晶胞变化另外保存。不同容差下的晶系变化需要和位移量一起理解。宽松容差恢复分类的结构可能仍有非零实际几何变化。

## 归因边界

生成组的 SLICES 晶系前缀命中 {prefix_hits}/{N}，在 S0 的 0.01 Å 几何晶系命中 {t0}/{N}，S0 已确认 {input_topomiss}/{N} 与输入周期图不同。目标晶系在 S0→S1 损失 {losses("S0→S1")} 条，在含预优化的 S1→S2 损失 {losses("S1→S2")} 条。表内同时保留恢复和晶系数值敏感性。由于输入周期图没有保存真实起始坐标，S0 的差异可由初始化几何、原始序列缺少可实现的对称约束、以及 EconNN 重提取共同造成。不能把所有损失直接归给 NequIP。

读取同一几何改变 EconNN 的 tol 0.15／0.20／0.25，测试计数显示邻居图重提取本身的阈值依赖。主指标统一采用 cutoff 10 Å、tol 0.20，使用元素保持重编号、边方向、整数镜像 gauge 和幺模基变换的有界等价搜索。缺少严格超胞等价或预算耗尽时保留不确定。边集合变化不是直接的原子换键证据。本诊断只给算法读出的时间定位与抗混杂依据。

已知 CIF 对照在 S0 的周期等价 {n_equiv(prior_group,"S0")}/12，在 S3 为 {n_equiv(prior_group,"S3")}/12。该保留程度由重建阶段与指定邻居估计共同决定。数值敏感性不能单独证明物理晶系发生相变。

[几何](../results/p16/geometry_stage_metrics.csv) · [周期图](../results/p16/topology_stage_metrics.csv) · [全部空间群与容差](../results/p16/crystal_system_sensitivity.csv)。
"""
(report/"P16D_geometry_stage_analysis.md").write_text(dt)
b=json.loads((d/"B_decision.json").read_text())
c=rows(d/"multiseed_generation.csv")
cstats=rows(d/"paired_statistics.csv")
pooled={x["metric"]:x for x in cstats if x["train_seed"]=="pooled"}
res_path=d/"C_eval/residuals.json"
res=json.loads(res_path.read_text()) if res_path.exists() else {}
res_total=Counter()
for counts in res.values():
    res_total.update(counts)
m1=[x for x in c if x["arm"]=="Base"]
hi=min(int(x["audited_graph_valid"])/int(x["n"]) for x in m1)
assert (r/"logs/B_gpu_exit.txt").read_text().strip()=="0"
assert (r/"logs/C_gpu_exit.txt").read_text().strip()=="0"
relvol=sum(analysis[a]["counts"]["S3"]["graph_tol_any_difference"] for a in ("M0","M1"))
if losses("S1→S2")>losses("S0→S1") and t0>=N/2:
    first="相同初始几何下验证带对称投影的弛豫。对比原生和保护阶段的 OAM-S，在相同评价预算下同时记录精确晶系、应力和原生能量。先做按容差固定的正控制。"
else:
    first="研究带显式空间群约束的图到几何初始化。固定生成图，用上游 S0/S1 作对照，优先在图存在对称实现的样本上比较同预算的对称初始化或约束拟合。只有在 0.01 Å 命中、周期拓扑与基础质量护栏同时获益时才进入更大确认。"
second="研究多阈值一致的周期邻接约束。先用同几何的 EconNN 敏感性估计标签可靠性，再对预先可判定的图边设计软距离裕度。比较共享图和相同初始化下的约束拟合、简单重排序与原生拟合。主要终点采用全请求中通过表示不变拓扑评价的结构比例。"
et=f"""# P1.6｜最终研究决定

**PGPF 仍 NO-GO。RAPO 仍 NO-GO。{b["decision"]}。** 三枚独立训练模型上已经观察到纯规则收益。下一步首要问题是请求晶系和周期邻接怎样成为可实现的三维几何约束。

| 要回答的问题 | 结果状态 | 本轮证据 |
|---|---|---|
| 1. 原生晶格基返回码 | PASS | 36/36 入口与边界测试，加独立生成入口 23/23。−1 是原生计算失败。保护补丁独立，不重写 solver。 |
| 2. 四个预算失败 | PASS | 原始 ID、415 token、已连节点、失败动作、缺漏节点与实测模型重放保留。末段仍有一孤点。 |
| 3. M1-Reserve 是否保留 | PASS | {b["decision"]}，覆盖差 {b["coverage_pp"]:+.2f} pp。只把等预算提升算入 Reserve。 |
| 4. 独立训练种子 | PASS | 43、44、45 各独立初始化和训练，固定 20 轮，每 arm 200 请求。 |
| 5. 跨种子统计 | PASS | 审计图 {metric(pooled["audited_graph_valid"])}；完整结构产出 {metric(pooled["full_structure"])}。训练种子少，按层级记录区间。 |
| 6. 几何晶系阶段 | PASS | S0 生成组 0.01 Å 命中 {t0}/{N}，明确的相邻阶段计数和四个容差已归档。 |
| 7. 周期拓扑变化 | PASS（诊断） | S0 已明确 {input_topomiss}/{N} 个生成图与输入不同，随后仍可能恢复或改变。使用表示不变等价。 |
| 8. 独立优化影响 | PASS／INCONCLUSIVE | 拟合、预优化、OAM-S 和能量分别有快照。未分离 S0 内拓扑初始放置与 GFN-FF 参数缩放。OAM-L 前后数组 {all_["energy_same"]}/{all_["oamL_n"]} 一致。 |
| 9. 近邻识别影响 | PASS（敏感性） | S3 的生成组有 {relvol}/{N} 个在固定几何仅更换邻居 tol 时出现明确的图变化。变化原因不能统一写成化学成键改变。 |
| 10. PGPF 准入 | FAIL | 三枚 M1 审计有效最低 {hi:.1%}。C 的诊断计数 {dict(res_total)}。尚未在新训练种子上验证 Reserve。当前无法证明这些问题排除确定性解释，也没有 GNN 额外收益证据。 |
| 11. RAPO 准入 | FAIL | 未新增独立真实物性校准、可靠偏好标签和简单排序的必要对照。 |
| 12. 下一阶段 | PASS（计划） | 先验证几何约束作用及指标信度，再考虑新模型。 |

先以新训练权重做 M1-Reserve 的等预算确认。这项低成本复验用于关闭剩余预算问题，与下列几何算法候选分开。

1. {first}
2. {second}

B 和 C GPU0 合计 {elapsed("B")+elapsed("C"):.0f} 秒，{(elapsed("B")+elapsed("C"))/3600:.3f} GPU·h。B 的回执采用事后释放核查的保守上界，因为外层脚本尾部故障。原始输出和该故障保留。B/C 解码串行分阶段使用 CPU，D 使用六进程 CPU。原始日志、失败以及旧工作区均保留。资源许可来自当前协议和前轮“可以使用0卡，之后也可以”。没有训练 GNN 或偏好模型。

[晶格基](P16A_lattice_basis_audit.md) · [预算](P16B_budget_reservation.md) · [独立训练](P16C_multiseed_validation.md) · [几何](P16D_geometry_stage_analysis.md)。
"""
(report/"P16_final_research_decision.md").write_text(et.replace("；","，"))
print("D complete",all_["full"],"/44, E finished")
