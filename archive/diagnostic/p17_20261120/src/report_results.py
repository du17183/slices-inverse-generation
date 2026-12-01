"""Build scientific stage reports and apply the pre-specified admission rules."""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/p17"
REPORTS=ROOT/"reports"


def csv_rows(name):
    with (OUT/(name+".csv")).open() as file:
        return list(csv.DictReader(file))


def save(name,content):
    with (REPORTS/(name+".md")).open("x") as file:
        file.write("\n".join(content).rstrip()+"\n")


def record(name,contents):
    with (OUT/(name+".json")).open("x") as file:
        json.dump(contents,file,indent=2,allow_nan=False)


def mean(values):
    values=list(values)
    return float(np.mean(values)) if values else None


def fmt(x,n=2):
    return f"{float(x):.{n}f}" if x is not None and x!="" else "未核查"


def table(*values):
    return "| "+" | ".join(map(str,values))+" |"


def interval(r):
    return f"[{fmt(r['lo_pp'])}, {fmt(r['hi_pp'])}]"


def reserve():
    rows=csv_rows("reserve_multiseed")
    intervals=csv_rows("reserve_paired_statistics")
    chosen={r["train_seed"]:r for r in intervals if r["metric"]=="full_structure"}
    audited={r["train_seed"]:r for r in intervals if r["metric"]=="audited_graph_valid"}
    assert set(chosen)=={"43","44","45","pooled"}
    stable=all(float(chosen[str(s)]["effect_pp"])>0 and float(audited[str(s)]["effect_pp"])>=0 for s in (43,44,45))
    stable=stable and float(chosen["pooled"]["lo_pp"])>0
    lines=["# P1.7-A｜三检查点 Reserve 配对比较","",f"**{'PASS，固定 Reserve' if stable else 'FAIL，保留 Base'}**。","",
           "三个独立训练检查点沿用同一结构和训练划分。条件、批随机流、Temperature 0.9、top-k 50、top-p 0.9 与 415 token 上限在配对内相同。每行分母 500。生成时间是批墙钟除以 50。唯一与新颖采用 P1.6 的匹配器，新颖相对去重训练结构库。失败保留在分母。","",
           table("训练种子","策略","生成完成","审计图","节点覆盖","完整结构","唯一","新颖","不同组成","组成 Shannon bit","token","秒/请求","模型前向"),
           table("---","---",*["---:"]*11)]
    for r in rows:
        columns=("train_seed","arm","completed_generation","audited_graph_valid","node_coverage_valid",
                 "full_structure","unique_structure","novel_to_train","unique_compositions")
        lines.append(table(*(r[k] for k in columns),fmt(r["shannon_composition_bits"]),
                           fmt(r["mean_tokens"]),fmt(r["mean_gen_seconds"],4),r["physical_forward_calls"]))
    lines.extend(["",table("训练种子","完整结构 Δ百分点","95% 区间","审计图 Δ百分点","95% 区间"),
                  table("---","---:","---:","---:","---:")])
    for s in ("43","44","45","pooled"):
        lines.append(table(s,fmt(chosen[s]["effect_pp"]),interval(chosen[s]),fmt(audited[s]["effect_pp"]),interval(audited[s])))
    n_reuse=sum(1 for _ in (OUT/"A_eval/matched_frozen_decoder_receipts.jsonl").open())
    start=datetime.fromisoformat((ROOT/"logs/A_gpu_start.txt").read_text().strip())
    end=datetime.fromisoformat((ROOT/"logs/A_gpu_end.txt").read_text().strip())
    cost=(end-start).total_seconds()
    lines += ["",f"重用 {n_reuse} 个同文本、同解码合同且 SHA 一致的旧端点。配对自助法以同条件批为单位，合并区间同时重抽训练种子，共 20,000 次。训练种子仅三个。",
              "",f"GPU0 持卡窗 {cost:.0f} 秒，单卡 {cost/3600:.4f} GPU·h，包括三个原生与缓存资格对照。解码用 CPU。","",
              "[逐臂结果](../results/p17/reserve_multiseed.csv) · [配对统计](../results/p17/reserve_paired_statistics.csv) · [全部请求](../results/p17/A_eval/request_outcomes.csv)"]
    save("P17A_reserve_multiseed",lines)
    record("reserve_decision",dict(stable=stable,baseline="M1-Reserve" if stable else "M1-Base",yield_effect=chosen,
                                  audited_effect=audited,elapsed_gpu_seconds=cost,reused_decoder_receipts=n_reuse))


def audit():
    transitions=csv_rows("symmetry_transition")
    swaps=csv_rows("symmetry_swaps")
    metrics=csv_rows("geometry_stage_observations")
    forces=csv_rows("geometry_stage_singlepoints")
    generated=lambda r:r["group"]!="CIF"
    hits={}
    lines=[(ROOT/"configs/native_objective.md").read_text(),"## 实测 44 个固定样本","",
           table("组","symprec Å","S0/S1/S2/S3 目标命中","00 未命中","10 丢失","01 恢复","11 保留","无法比较"),
           table("---",*["---:"]*7)]
    for name,is_generated in (("生成",True),("CIF",False)):
        for t in ("0.01","0.05","0.1","0.2"):
            subset=[r for r in transitions if generated(r)==is_generated and r["tolerance_A"]==t]
            four=[sum(r["comparison"]==s and r["hit"]=="True" for r in subset) for s in ("S0","S1","S2","S3")]
            counts=Counter((r["before_hit"],r["after_hit"]) for r in swaps if generated(r)==is_generated and r["tolerance_A"]==t)
            values=[counts[k] for k in (("False","False"),("True","False"),("False","True"),("True","True"))]
            lines.append(table(name,t," → ".join(map(str,four)),*values,sum(counts.values())-sum(values)))
            if is_generated:
                hits[t]=four
    loss=[r for r in swaps if generated(r) and r["tolerance_A"]=="0.01" and (r["before_hit"],r["after_hit"])==("True","False")]
    loss_cause=Counter(r["counterfactual_attribution"] for r in loss)
    lines += ["",table("0.01 Å 丢失 ID","目标","仅换晶格","仅换分数坐标","归因","较宽容差 S1 命中"),table(*["---"]*6)]
    for r in loss:
        cid=r["candidate_id"]
        wide=[z["tolerance_A"] for z in transitions if z["candidate_id"]==cid and z["comparison"]=="S1" and z["tolerance_A"]!="0.01" and z["hit"]=="True"]
        lines.append(table(cid,r["target"],r["lattice_only_system"],r["site_only_system"],r["counterfactual_attribution"],",".join(wide) or "无"))
    s0_miss={r["candidate_id"] for r in transitions if generated(r) and r["comparison"]=="S0" and r["tolerance_A"]=="0.01" and r["hit"]=="False"}
    near=[r["candidate_id"] for r in metrics if r["stage"]=="S0" and r["candidate_id"] in s0_miss
          and float(r["examined_metric_relative_residual"])<1e-5]
    misses=[float(r["examined_metric_relative_residual"]) for r in metrics if r["stage"]=="S0" and r["candidate_id"] in s0_miss]
    hits0=hits["0.01"][0]
    unavailable=32-hits0-len(misses)
    initial_note=(f"在 32 个生成 S0 中，0.01 Å 下 {hits0} 个命中、{len(misses)} 个明确失配、{unavailable} 个检测失败。"
        f"明确失配在有限设置搜索中的相对残差为 {min(misses):.4f}–{max(misses):.4f}，中位 {np.median(misses):.4f}。"
        "该分离说明这批 S0 的晶格度量偏差值得优先排查。目标类别和有限晶格基都会影响残差，不能据此单独裁定 S0 失配的因果来源。")
    steps={stage:sum(r["stage"]==stage and bool(r["steps"]) for r in metrics) for stage in ("S1","S2","S3")}
    notes=Counter(r["physical_status"] for r in forces)
    lines += ["",f"生成 S0 中有 {len(near)} 个晶格度量相对残差小于 1e−5，实际原子装饰下晶系仍然不命中。度量检验只在列明的常用设置内进行。交叉替换固定同一站点顺序和周期坐标表示，判断哪一种变化足以使分类改变。",
              "",initial_note,
              "",f"阶段几何记录 {len(metrics)} 条。与旧同身份同数组运行对齐的 S1 迭代记录 {steps['S1']}/44、S2/S3 记录 {steps['S2']}/44 和 {steps['S3']}/44。缺失的历史迭代与收敛留空。CPU 单点补充 OAM-S 能量和最大力以及 OAM-L 能量，状态 {dict(notes)}。44 条 S3 对等数组 S2 复用单点并列出封存能量。","",
              "[阶段数据](../results/p17/geometry_stage_observations.csv) · [全部容差](../results/p17/symmetry_transition.csv) · [交叉替换](../results/p17/symmetry_swaps.csv) · [单点](../results/p17/geometry_stage_singlepoints.csv)"]
    save("P17B_gfnff_symmetry_audit",lines)
    record("symmetry_audit_summary",dict(hits=hits,losses=loss,loss_cause=loss_cause,
                                       initial_metric_fit_miss=near,physical=notes,verified_steps=steps))


def paired(rows,base,arm,group=None):
    lhs={r["candidate_id"]:r for r in rows if r["arm"]==base and (group is None or (r["group"]!="CIF")==group)}
    rhs={r["candidate_id"]:r for r in rows if r["arm"]==arm and (group is None or (r["group"]!="CIF")==group)}
    assert lhs.keys()==rhs.keys()
    flag=lambda r,k:r.get(k)=="True"
    common=[(lhs[k],rhs[k]) for k in lhs if lhs[k]["status"]==rhs[k]["status"]=="PASS"]
    qp=[(a,b) for a,b in common if a.get("physical_status")==b.get("physical_status")=="PASS"]
    df=[float(b["OAMS_MaxF_eV_A"])-float(a["OAMS_MaxF_eV_A"]) for a,b in qp]
    de=[float(b["OAMS_energy_eV_atom"])-float(a["OAMS_energy_eV_atom"]) for a,b in qp]
    changed=[(a,b) for a,b in common if flag(a,"severe_geometry")!=flag(b,"severe_geometry")]
    topo=[(json.loads(a["equivalence_by_tol"]),json.loads(b["equivalence_by_tol"])) for a,b in common]
    counts={k:sum((b[k]=="EQUIVALENT")-(a[k]=="EQUIVALENT") for a,b in topo) for k in ("0.1","0.15","0.2","0.25","0.3")}
    return dict(n_assigned=len(lhs),n_common=len(common),n_ml_paired=len(qp),
        hits_before=sum(flag(a,"system_match") for a,b in common),hits_after=sum(flag(b,"system_match") for a,b in common),
        hits_lost=sum(flag(a,"system_match") and not flag(b,"system_match") for a,b in common),
        converged_before=sum(flag(a,"convergence") for a,b in common),
        converged_after=sum(flag(b,"convergence") for a,b in common),
        group_before=sum(flag(a,"encoded_group_match") for a,b in common),group_after=sum(flag(b,"encoded_group_match") for a,b in common),
        diff_topology=mean(float(b["exact_fraction"])-float(a["exact_fraction"]) for a,b in common),
        topology_by_tolerance=counts,lost_all_exact=sum(flag(a,"exact070_topology") and not flag(b,"exact070_topology") for a,b in common),
        added_severe=sum(flag(b,"severe_geometry") for a,b in changed),cleared_severe=sum(flag(a,"severe_geometry") for a,b in changed),
        force_exceeds_guard=sum(d>max(.5,.20*float(a["OAMS_MaxF_eV_A"])) for d,(a,b) in zip(df,qp,strict=True)),
        energy_exceeds_guard=sum(d>.05 for d in de),mean_force_difference=mean(df),mean_energy_difference=mean(de))


def pilot(stage):
    topology=stage=="E"
    arms=("T0","T1","T2","T3") if topology else ("G0","G1","G2","G3")
    path="topology_refinement_ablation" if topology else "symmetry_fitting_ablation"
    rows=csv_rows(path)
    comparisons={arm:paired(rows,arms[0],arm) for arm in arms[1:]}
    groups={arm:paired(rows,arms[0],arm,True) for arm in arms[1:]}
    guards=lambda x: x["n_common"]>0 and x["n_ml_paired"]==x["n_common"] and not any(
        x[k] for k in ("added_severe","force_exceeds_guard","energy_exceeds_guard","hits_lost","lost_all_exact"))
    admitted={a:(guards(x) and ((x["diff_topology"]>=.10 and sum(y>0 for y in x["topology_by_tolerance"].values())>=2)
              if topology else x["hits_after"]>x["hits_before"])) for a,x in comparisons.items()}
    lines=[f"# P1.7-{stage}｜"+("周期邻接软约束" if topology else "对称性约束拟合"),"",
           f"**{'PASS' if any(admitted.values()) else 'FAIL／INCONCLUSIVE，候选未准入'}**。20 个分配中包含 12 个生成样本及 8 个 CIF 重建对照。用于诊断已知掉点与机制反例。所有分配记录均保留，包括不适用、失败和未收敛。","",
           table("方法","算出结构/20","收敛","晶系/20","精确 SG/20","跨阈值等价均值","OAM-S MaxF","OAM-S E/atom","最短距离 Å","迭代中位数","秒中位数"),
           table("---",*["---:"]*10)]
    for arm in arms:
        ok=[r for r in rows if r["arm"]==arm and r["status"]=="PASS"]
        numeric=lambda key:[float(r[key]) for r in ok if r.get(key)]
        med=lambda key:float(np.median(numeric(key))) if numeric(key) else None
        lines.append(table(arm,len(ok),sum(r["convergence"]=="True" for r in ok),
            sum(r["system_match"]=="True" for r in ok),sum(r["encoded_group_match"]=="True" for r in ok),
            fmt(mean(numeric("exact_fraction")),3),fmt(mean(numeric("OAMS_MaxF_eV_A")),3),
            fmt(mean(numeric("OAMS_energy_eV_atom")),3),fmt(min(numeric("min_periodic_distance_A"),default=None),3),
            fmt(med("iterations"),0),fmt(med("fit_seconds"),3)))
    lines += ["",table("相对原生","配对","物理配对","命中前→后","丢失","SG 前→后","跨阈值等价差","MaxF 差","E/atom 差","新增严重／力超限／能量超限","各阈值等价数净变化","判定"),
              table("---",*["---:"]*8,"---","---","---")]
    for arm,x in comparisons.items():
        lines.append(table(arm,x["n_common"],x["n_ml_paired"],f"{x['hits_before']}→{x['hits_after']}",x["hits_lost"],
                           f"{x['group_before']}→{x['group_after']}",fmt(x["diff_topology"],3),fmt(x["mean_force_difference"],3),
                           fmt(x["mean_energy_difference"],3),f"{x['added_severe']}／{x['force_exceeds_guard']}／{x['energy_exceeds_guard']}",
                           ", ".join(str(v) for v in x["topology_by_tolerance"].values()),"PASS" if admitted[arm] else "未准入"))
    factorial = None
    if topology:
        joined = {}
        for r in rows:
            if r["status"]=="PASS":
                joined.setdefault(r["candidate_id"],{})[r["arm"]]=r
        matched=[v for v in joined.values() if len(v)==4]
        usable=[v for v in matched if all(v[a].get("system_match") in ("True","False") for a in arms)]
        def contrast(v, field):
            a,b,c,d = (field(v[arm]) for arm in arms)
            return d-c-b+a
        factorial=dict(n_complete=len(matched), n_system_comparable=len(usable),
                       topology_interaction=mean(contrast(v,lambda r:float(r["exact_fraction"])) for v in matched),
                       crystal_system_interaction=mean(contrast(v,lambda r:int(r["system_match"]=="True")) for v in usable))
        lines += ["",f"四臂都有端点的 {len(matched)} 个样本中，跨阈值等价率的描述性交互差 T3−T2−T1+T0 为 {fmt(factorial['topology_interaction'],3)}。晶系可比较的 {len(usable)} 个样本中，对应交互差为 {fmt(factorial['crystal_system_interaction'],3)}。", 
                  "T0/T1 引用同一批 G0/G1 实验。T2/T3 在原生目标中增加基于 S0 冻结距离尺度、宽度和非边集合的可微项。评价统一使用原生 EconNN 及表示不变比较。跨阈值均值差 <0.10、只有单个阈值提高或护栏失败均不准入。"]
    else:
        lines += ["","G0 按事先容差对照档案 S1。G1 限制度量并保留原生目标。G2 需可核对的 S0 空间群操作与物种守恒的轨道映射。G3 投影初值后恢复原生求解，参考角度随启动度量改变。归一化变量与投影改变起点和允许方向，同一 pgtol 的数值不等于同一笛卡尔梯度。四臂在 S1 对应边界评价，未重新进行后续全轨迹弛豫。"]
    lines += ["",f"[逐样本记录](../results/p17/{path}.csv) · [事先规则](../configs/pilot_rules.md) · [样本](../results/p17/geometry_pilot_manifest.json)"]
    save("P17E_topology_robust_refinement" if topology else "P17C_symmetry_constrained_fitting",lines)
    record(path+"_decision",dict(admitted=admitted,comparisons=comparisons,generated_only=groups,factorial=factorial,
            statuses={a:dict(Counter(r["status"] for r in rows if r["arm"]==a)) for a in arms}))


def adjacency():
    rows=csv_rows("adjacency_sensitivity")
    edges=csv_rows("edge_persistence")
    controls=json.loads((OUT/"adjacency_calibration.json").read_text())
    summary=[]
    for group,func in (("生成",lambda r:r["group"]!="CIF"),("CIF",lambda r:r["group"]=="CIF")):
        for stage in ("S0","S1","S2","S3"):
            selected=[r for r in rows if func(r) and r["stage"]==stage]
            ok=[r for r in selected if r["status"]=="PASS"]
            def changed(row,old):
                values=json.loads(row["fixed_geometry_vs_020"])
                return any(x.startswith("DIFFERENT") for x in (values[1:4] if old else values))
            cc=Counter(r["state"] for r in edges if func(r) and r["stage"]==stage)
            summary.append(dict(group=group,stage=stage,n=len(selected),n_ok=len(ok),
                                changes_core=sum(changed(r,True) for r in ok),changes_full=sum(changed(r,False) for r in ok),
                                changes_previous=sum(r["preceding_stage_same_tol"].startswith("DIFFERENT") for r in ok),edge_counts=cc))
    lines=["# P1.7-D｜周期邻接阈值稳定性","",
           "实际提图器为 EconNN。默认 cutoff=10 Å、tol=0.20、cation_anion=False、use_fictive_radius=False。默认没有元素半径修正，迭代出每中心的局部距离尺度 MEFIR，方向边权 w=exp(1−(d/MEFIR)^6)。严格 w>tol 且 d<10 Å。无向周期边保留任一端合格的方向。每对的有效距离边界取两个中心 MEFIR 最大值乘 (1−ln tol)^(1/6)，再限制于 cutoff。symprec 是空间群检测的 Å 容差。","",
           f"原始 CIF 校准 {controls['N']} 条。公式边不一致 {controls['formula_mismatch_count']} 条，纯图表示变换通过 {controls['pure_representation_pass']}/20，等几何重新提图通过 {controls['recomputed_representation_pass']}/20。通用未知映射搜索无法判定 {controls['generic_graph_search_inconclusive']} 个图变换与 {controls['generic_geometry_search_inconclusive']} 个重提图；对应控制的已知见证另有记录。纯图测试包含重编号、反向边、站点镜像和幺模晶格基变换。","",
           table("组","阶段","成功/总","固定几何变化 .15/.20/.25","固定几何变化全网格","固定 .20 阶段变化","稳定出现边","稳定缺失边","敏感边"),
           table("---","---",*["---:"]*7)]
    for r in summary:
        c=r["edge_counts"]
        lines.append(table(r["group"],r["stage"],f"{r['n_ok']}/{r['n']}",r["changes_core"],r["changes_full"],
                           r["changes_previous"],c["stable_present"],c["stable_absent"],c["sensitive"]))
    lines += ["","同一几何的变化直接来自识别参数。固定参数的跨阶段变化可随位移、晶胞和局部距离尺度改变发生。两类结果均无法确定真实成键稳定性。稳定缺失边的分母只含输入边、已出现边及阈值附近候选。","",
              "[边级持久性](../results/p17/edge_persistence.csv) · [表示不变比较](../results/p17/adjacency_sensitivity.csv) · [CIF 控制](../results/p17/cif_control_calibration.csv)"]
    save("P17D_periodic_adjacency_robustness",lines)
    record("adjacency_summary",dict(controls=controls,rows=summary))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("A","B","C","D","E"))
    stage=ap.parse_args().stage
    if stage in ("C","E"):
        pilot(stage)
    else:
        {"A":reserve,"B":audit,"D":adjacency}[stage]()
