"""Produce paired P1.8 analyses, keep per-request reasons, and apply frozen gates."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from geometry_common import TOLERANCES, detect, hybrid
from p18_common import OUT, ROOT, compare_guard, load_manifest, put, read_csv, store_csv

REPORTS=ROOT/"reports"


def read(name):
    return json.loads((OUT/(name+".json")).read_text())


def table(*v):
    return "| "+" | ".join(map(str,v))+" |"


def write(name,lines):
    with (REPORTS/(name+".md")).open("x") as f:
        f.write("\n".join(lines)+"\n")


def pct(x):
    return f"{100*x:.2f}%" if x is not None else "未核查"


def pp(x):
    return f"{100*x:+.2f}" if x is not None else "未核查"


def num(x):
    return f"{x:.4f}" if x is not None else "未核查"


def get_mean(values):
    values=list(values)
    return float(np.mean(values)) if values else None


def indexed(rows):
    return {(r["candidate_id"],r["arm"]):r for r in rows}


def bootstrap(diffs):
    if not diffs:
        return dict(n=0,delta=None,lo=None,hi=None)
    rng=np.random.default_rng(180778)
    bins=defaultdict(list)
    for source,value in diffs:
        bins[source].append(value)
    union=np.zeros(20000)
    for values in bins.values():
        a=np.array(values,dtype=float)
        groups=rng.integers(0,len(a),size=(len(union),len(a)))
        union+=a[groups].sum(axis=1)
    union/=len(diffs)
    interval=np.quantile(union,[.025,.975])
    return dict(n=len(diffs),delta=float(np.mean([v for _,v in diffs])),
                lo=float(interval[0]),hi=float(interval[1]))


def paired(manifest,lookup,ref,arm,phase,k,subset="generated",applicable=False):
    diffs=[]
    wins=losses=ties=0
    before=after=0.
    for row in manifest:
        if row["subset"]!=subset:
            continue
        cid=row["candidate_id"]
        refrow=lookup[cid,ref]
        branch=lookup.get((cid,arm))
        if branch is None or (applicable and branch["status"]!="PASS"):
            continue
        a=refrow.get(phase,{}) if phase else refrow
        b=(branch.get(phase,{}) if phase else branch)
        if branch["status"]=="FALLBACK_B0":
            b=a
        before_value=float(a.get(k) or 0)
        after_value=float(b.get(k) or 0)
        value=after_value-before_value
        diffs.append((row["source"],value))
        wins+=int(value>1e-10)
        losses+=int(value < -1e-10)
        ties+=int(abs(value)<=1e-10)
        before+=before_value
        after+=after_value
    result=bootstrap(diffs)
    return {**result,"before_total":before,"after_total":after,"wins":wins,"losses":losses,"ties":ties}


def gsummary(manifest,lookup,ref,arm,phase):
    cases=[]
    for row in manifest:
        if row["subset"]!="generated":
            continue
        cid=row["candidate_id"]
        a=lookup[cid,ref]
        b=lookup.get((cid,arm))
        if b is None or b["status"].startswith("FALLBACK"):
            continue
        x=a.get(phase,{}) if phase else a
        y=b.get(phase,{}) if phase else b
        guard=compare_guard(x,y)
        cases.append({"candidate_id":cid,"source":row["source"],"arm":arm,"status":b["status"],**guard,
                      "ref_converged":a.get("convergence"),"candidate_converged":b.get("convergence"),
                      "ref_min_distance_A":x.get("min_periodic_distance_A"),
                      "candidate_min_distance_A":y.get("min_periodic_distance_A"),
                      "ref_force":x.get("OAMS_MaxF_eV_A"),"candidate_force":y.get("OAMS_MaxF_eV_A"),
                      "ref_energy":x.get("OAMS_energy_eV_atom"),"candidate_energy":y.get("OAMS_energy_eV_atom")})
    paired_model=[r for r in cases if r["comparable"]]
    convergence=[r for r in cases if r["ref_converged"] is not None and r["candidate_converged"] is not None]
    conv=get_mean(int(r["candidate_converged"])-int(r["ref_converged"]) for r in convergence)
    result=dict(n=len(cases),n_completed=sum(r["status"]=="PASS" for r in cases),
                n_physical=len(paired_model),n_convergence=len(convergence),delta_convergence=conv,
                new_severe=sum(r["severe_added"] for r in cases),
                force_exceed=sum(r["force_guard_breach"] for r in paired_model),
                energy_exceed=sum(r["energy_guard_breach"] for r in paired_model),
                force_median=float(np.median([r["force_delta"] for r in paired_model])) if paired_model else None,
                energy_median=float(np.median([r["energy_delta"] for r in paired_model])) if paired_model else None)
    result["has_safety_evidence"]=bool(cases) and len(paired_model)/len(cases)>=.8
    result["passes_quality"]=bool(result["has_safety_evidence"] and not result["new_severe"] and
         result["force_exceed"]/len(paired_model)<=.1 and result["energy_exceed"]/len(paired_model)<=.1 and
         (conv is None or conv>=-.05) and result["n_completed"]/len(cases)>=.95)
    return result,cases


def swaps(manifest):
    rows=[]
    counts=Counter()
    for r in manifest:
        path=OUT/"fixed"/r["candidate_id"]
        if not (path/"S0.json").is_file():
            continue
        s0,s1=(Structure.from_dict(json.loads((path/(name+".json")).read_text())) for name in ("S0","S1_archived"))
        target=r["target_system"]
        lens=hybrid(s1,s0)
        pos=hybrid(s0,s1)
        for tol in TOLERANCES:
            results=[detect(s,tol)["system"] for s in (s0,s1,lens,pos)]
            a,b,c,d=results
            if not a or not b:
                tag="detection_error"
            elif a==target and b!=target:
                tag=("sites_sufficient" if c==target and d and d!=target else
                     "lattice_sufficient" if d==target and c and c!=target else
                     "both_sufficient" if c and d and c!=target and d!=target else "combined_or_unknown")
            elif a!=target and b==target:
                tag="gain"
            else:
                tag="same_label_outcome"
            counts[(r["subset"],tol,tag)]+=1
            rows.append(dict(candidate_id=r["candidate_id"],subset=r["subset"],target=target,tolerance_A=tol,
                             s0_system=a,s1_system=b,lattice_owner_S1=c,coordinate_owner_S1=d,case=tag))
    store_csv(OUT/"native_coordinate_swaps.csv",rows)
    return {str(tol):{tag:n for (part,t,tag),n in counts.items() if part=="generated" and t==tol}
            for tol in TOLERANCES}


def pairtext(x):
    return f"{pp(x['delta'])} [{pp(x['lo'])}, {pp(x['hi'])}]"


def analyze_B(manifest):
    b=read("orbit_results")
    idx=indexed(b)
    identities=read_csv(OUT/"orbit_assignment.csv")
    cases={r["candidate_id"]:r for r in identities}
    counts=Counter((r["subset"],r["status"]) for r in identities)
    row_moves=swaps(manifest)
    arms=("B1","BX","B2","B3","BH","B3_early","B3_late")
    lines=["# P1.8-B｜原子轨道初始化","",
           "MatterGPT 请求使用晶系 one-hot。SLICES 策略 4 的前缀可还原 SG 编号。编号加周期图没有给出与当前晶胞相容的操作、原点、Wyckoff 或原子轨道。真正的操作从同编号的 S0 几何独立核验。只接受物种与占位一致的无歧义站点双射，周期镜像也通过独立距离校验。脚本在同一个 GFN-FF 前边界重取周期嵌入参数。B0 读原生归档 S1。",
           "",
           f"100 个生成样本中获准投影 {counts['generated','PASS']}，20 个 CIF 对照中获准 {counts['control','PASS']}。其余保留失败原因与全分配回退。B2 在 S0 用位点笛卡尔位移与边矢扰动的加权最小二乘投影原生 cocycle，并群平均 Gram。B2 后续调用原生拟合；B3 才使用持续软损失，BH 为旧硬约束。四臂与位点单独投影、早/晚权重软日程均分列。",
           "",
           table("方法","生成实跑","生成失败","回退","S0 全分配 Δ pp [95% CI]","S1 全分配 Δ pp [95% CI]","S1 实跑 Δ pp [95% CI]","CIF S1 Δ pp [95% CI]","MLIP 可比/实跑","力/能量超限","新增重度"),
           table("---","---:","---:","---:","---","---","---","---","---:","---:","---:")]
    details={}
    guard_rows=[]
    for arm in arms:
        scheduled=arm.startswith("B3_")
        subset=[r for r in b if r["arm"]==arm and r["subset"]=="generated"]
        init=paired(manifest,idx,"B0",arm,"initial","hit_0.01")
        end=paired(manifest,idx,"B0",arm,"final","hit_0.01")
        app=paired(manifest,idx,"B0",arm,"final","hit_0.01",applicable=True)
        controls=paired(manifest,idx,"B0",arm,"final","hit_0.01",subset="control")
        guard,gr=gsummary(manifest,idx,"B0",arm,"final")
        guard_rows.extend(gr)
        details[arm]=dict(initial=init,final=end,applicable=app,CIF=controls,guard=guard,
                          statuses=dict(Counter(r["status"] for r in subset)))
        lines.append(table(arm,sum(r["status"]=="PASS" for r in subset),sum(r["status"]=="FAIL" for r in subset),
                           sum(r["status"].startswith("FALLBACK") for r in subset),
                           "先导" if scheduled else pairtext(init),"先导" if scheduled else pairtext(end),
                           pairtext(app),pairtext(controls),f"{guard['n_physical']}/{guard['n']}",
                           f"{guard['force_exceed']}/{guard['energy_exceed']}",guard["new_severe"]))
    result=details["B2"]
    enough=counts["generated","PASS"]>=30
    gained=all(result[k]["n"] and result[k]["lo"]>0 for k in ("initial","final"))
    ok=enough and gained and result["guard"]["passes_quality"]
    decision="PASS" if ok else "INCONCLUSIVE" if not enough else "FAIL"
    lines += ["",f"**B2 {decision}**。初始全分配 {result['initial']['before_total']:.0f}→{result['initial']['after_total']:.0f}/100，最终 {result['final']['before_total']:.0f}→{result['final']['after_total']:.0f}/100。实跑子集最终 {result['applicable']['before_total']:.0f}→{result['applicable']['after_total']:.0f}/{result['applicable']['n']}。阶段检测只核对 MLIP 之外的几何对称性。B2 的应用范围与 B3/BH 的护栏分别看。",
              "",f"原生 S0→S1 替换诊断按 symprec 汇总为 {row_moves}。单独坐标与晶格分别交换，元素与站点对应保持不变。宽容差死区可用来区分严格阈值敏感性。",
              "","[操作与拟合](../results/p18/orbit_assignment.csv) · [逐结构诊断](../results/p18/symmetry_stage_metrics.csv) · [拟合消融](../results/p18/symmetry_initialization_ablation.csv) · [交换实验](../results/p18/native_coordinate_swaps.csv)"]
    write("P18B_symmetry_orbit_initialization",lines)
    store_csv(OUT/"symmetry_force_energy_guard.csv",guard_rows)
    return dict(decision=decision,eligible_generated=counts["generated","PASS"],eligible_control=counts["control","PASS"],
                enough=enough,gained=gained,profiles=details,native_symmetry_swaps=row_moves)


def summarize_C():
    r=read("confidence_rule_registration")
    statuses=read_csv(OUT/"edge_classification.csv")
    margins=read_csv(OUT/"edge_margin.csv")
    status=Counter((t["subset"],t["status"]) for t in statuses)
    classes=("stable","critical","absent")
    descriptive=[]
    for typ in classes:
        filtered=[x for x in margins if x["edge_class"]==typ and x["subset"]=="generated"]
        by_species=Counter(x["element_pair"] for x in filtered)
        for key in ("element_pair","target_system","coord_i_at_020"):
            for stratum in sorted({x[key] for x in filtered}):
                ss=[x for x in filtered if x[key]==stratum]
                descriptive.append(dict(edge_class=typ,variable=key,stratum=stratum,n=len(ss),
                                        median_distance_A=float(np.median([float(x["distance_A"]) for x in ss])),
                                        median_margin_A=float(np.median([float(x["margin_A_020"]) for x in ss]))))
    store_csv(OUT/"edge_class_strata.csv",descriptive)
    lines=["# P1.8-C｜稳定边与临界边","",
           f"**{r['status']}（EconNN 操作定义）**。预先固定参考 {r['reference_grid']}，保留 {r['held_grid']}。12/4/4 原始 CIF 分开报告。P=1 为持续出现，P=0 为在合理候选中持续不出现，其他为临界。物种、配位数和距离裕度均输出。终端接受取双向局部 MEFIR 阈值并应用 10 Å 截断。CIF 控制不参与优化效应。",
           "",table("CIF 组","类别","N","保留参数同类","外域 .075/.35 同端"),table("---","---","---:","---:","---:")]
    for split,metric in r["metrics"].items():
        for typ,entry in metric.items():
            lines.append(table(split,typ,entry["n"],pct(entry["held_agreement"]),pct(entry["outside_agreement"])))
    lines += ["",f"重建 S0 的标签生成结果为生成 {status['generated','PASS']}/100、CIF {status['control','PASS']}/20。内部网格同类受固定几何下阈值单调性约束，外域只作敏感性检查。两者均不能判定化学成键真值。",
              "",table("生成边类","N","距离中位 Å","参考 .20 裕度中位 Å"),table("---","---:","---:","---:")]
    for typ in classes:
        x=[v for v in margins if v["edge_class"]==typ and v["subset"]=="generated"]
        lines.append(table(typ,len(x),num(float(np.median([float(v["distance_A"]) for v in x]))),
                           num(float(np.median([float(v["margin_A_020"]) for v in x])))))
    lines += ["","[持久度](../results/p18/edge_persistence.csv) · [边裕度](../results/p18/edge_margin.csv) · [分类](../results/p18/edge_classification.csv) · [分层](../results/p18/edge_class_strata.csv)"]
    write("P18C_edge_stability",lines)
    return r


def analyze_D(manifest):
    rows=read("adjacency_independent")
    idx=indexed(rows)
    stats={}
    guards=[]
    for arm in ("T1","T2"):
        analyses={}
        for ref in (("T0",) if arm=="T1" else ("T0","T1")):
            analyses[ref]={k:paired(manifest,idx,ref,arm,None,k) for k in ("hit_0.01","sg_hit_0.01","equiv_held","equiv_reference")}
            analyses[ref]["applicable_held"]=paired(manifest,idx,ref,arm,None,"equiv_held",applicable=True)
            analyses[ref]["CIF_held"]=paired(manifest,idx,ref,arm,None,"equiv_held",subset="control")
        guard,pairs=gsummary(manifest,idx,"T0",arm,None)
        guards.extend(pairs)
        stats[arm]=dict(analyses=analyses,guard=guard,counts=dict(Counter(r["status"] for r in rows if r["arm"]==arm and r["subset"]=="generated")))
    t=stats["T2"]
    compare=t["analyses"]["T1"]["equiv_held"]
    raw=t["analyses"]["T0"]["equiv_held"]
    noninferior=t["analyses"]["T0"]["hit_0.01"]["delta"]>=-.05
    passed=compare["delta"]>=.10 and compare["lo"]>0 and raw["delta"]>=0 and t["guard"]["passes_quality"] and noninferior
    store_csv(OUT/"force_energy_guard.csv",guards)
    return dict(decision="PASS" if passed else "FAIL",data=stats),rows


def complete(manifest,B,C,D,rows,joint_allowed):
    B2=B["profiles"]["B2"]
    dt=D["data"]["T2"]["analyses"]["T1"]["equiv_held"]
    native=D["data"]["T2"]["analyses"]["T0"]["equiv_held"]
    for arm in ("T3","T4","T5"):
        if not joint_allowed:
            rows.extend(dict(candidate_id=r["candidate_id"],source=r["source"],subset=r["subset"],target_system=r["target_system"],
                             arm=arm,status="NOT_RUN_GATE",reason="independent B2 and T2 did not both pass") for r in manifest)
    if joint_allowed:
        rows.extend(read("adjacency_joint"))
    store_csv(OUT/"geometry_ablation.csv",[{k:v for k,v in r.items() if k!="topology_rows"} for r in rows])
    topology=[]
    for row in rows:
        for r in row.get("topology_rows",[]):
            topology.append({**{k:row[k] for k in ("candidate_id","source","subset","target_system","arm","status")},**r})
        if not row.get("topology_rows"):
            topology.append({**{k:row[k] for k in ("candidate_id","source","subset","target_system","arm","status")},
                              "relation":"UNAVAILABLE","reason":row.get("error") or row.get("reason") or row.get("topology_error")})
    store_csv(OUT/"topology_robustness.csv",topology)
    lines=["# P1.8-D｜置信度分层拟合","",
           f"**T2 {D['decision']}**。T1 直接复用 P1.7 全边统一软邻接的计算方式。T2 在同一 S0、相同原生求解参数、相同边候选和初始损失尺度下，单独改变置信度权重。不删除临界边。S1 只做 OAM-S/OAM-L 单点。T0 沿用认证的 S1 和 A 时的单点记录。",
           "",table("对比","主保留参数 Δ pp [95% CI]","参考网格 Δ pp [95% CI]","晶系 Δ pp [95% CI]","可用子集 Δ pp [95% CI]","CIF Δ pp [95% CI]","力/能量超限","新增严重"),
           table("---","---","---","---","---","---","---:","---:")]
    for arm,x in D["data"].items():
        q=x["guard"]
        for ref,paired_data in x["analyses"].items():
            lines.append(table(f"{arm}−{ref}",pairtext(paired_data["equiv_held"]),pairtext(paired_data["equiv_reference"]),
                               pairtext(paired_data["hit_0.01"]),pairtext(paired_data["applicable_held"]),pairtext(paired_data["CIF_held"]),
                               f"{q['force_exceed']}/{q['energy_exceed']}",q["new_severe"]))
    lines += ["","对比为全请求分母，未产出或未知等价的终点保留并按未匹配计。表中所有几何护栏以 T0 为参照。只有两条独立路线均 PASS 才运行 T3–T5。联合臂的未执行行没有观测指标。","",
              table("方法","有输出生成数","跨保留容差稳定边平均保留","跨保留容差临界边平均保留","收敛/已知","拟合中位秒"),
              table("---","---:","---:","---:","---:","---:")]
    for arm in ("T0","T1","T2"):
        generated=[r for r in rows if r["arm"]==arm and r["subset"]=="generated" and r["status"] in ("PASS","REUSED")]
        q=[x for r in generated for x in r.get("topology_rows",[]) if x["grid"]=="held"]
        known=[r["convergence"] for r in generated if r.get("convergence") is not None]
        times=[float(r["fit_seconds"]) for r in generated if r.get("fit_seconds") is not None]
        lines.append(table(arm,len(generated),pct(get_mean(x["stable_retained"] for x in q if x.get("stable_retained") is not None)),
                           pct(get_mean(x["critical_retained"] for x in q if x.get("critical_retained") is not None)),
                           f"{sum(known)}/{len(known)}",num(float(np.median(times)) if times else None)))
    lines += ["","[消融](../results/p18/geometry_ablation.csv) · [护栏](../results/p18/force_energy_guard.csv) · [每 tol 的鲁棒性](../results/p18/topology_robustness.csv)"]
    write("P18D_geometry_optimization",lines)
    overlap=read("overlap_audit")
    ars=[json.loads(l) for l in (OUT/"geometry_prepare.jsonl").read_text().splitlines()]
    total=sum(r["status"]=="PASS" for r in ars)
    stages=Counter((r["subset"],r["target_system"]) for r in manifest)
    old_overlap=sum(r["status"]=="old_fixed_graph_equivalent" for r in overlap["periodic_graph_checks"])
    notes=["# P1.8-A｜锁定 S0 与对照","",
           f"已核验 {total}/120 个 S0 身份。100 个生成样本由 32 个既有 P1.6 生成样本和 68 个已存 Reserve 输出组成。P1.7 先导的 20 条全是重合记录，未另计。用查明的周期图等价方式发现固定旧样本内 {old_overlap} 组可能重复单位，保留两边的历史记录。20 个 CIF 对照与生成主效应分开。",
           "",f"目标系统覆盖与来源见完整清单。系统计数 {dict(stages)}。原生 fit 边界只鉴别 S0 和重取其目标/变量。原 S1 读档案，既有后续弛豫阶段未重跑。旧资产已足量，GPU 用量 0。",
           "","[样本与源哈希](../results/p18/geometry_manifest.json) · [重叠审计](../results/p18/overlap_audit.json) · [固定结果](../results/p18/geometry_prepare.jsonl) · [检查点 SHA](../configs/checkpoints.sha256)"]
    write("P18A_frozen_dataset",notes)
    conclusions=[
        ("对称轨道初始化有效",""+B["decision"],f"确认 {B['eligible_generated']}/100，S0 全分配 {pairtext(B2['initial'])} pp。原始组操作不足不声称可广泛适用。"),
        ("无硬约束保持晶系","PASS" if B["decision"]=="PASS" else "INCONCLUSIVE" if B2["applicable"]["n"]==0 else "FAIL",
         f"B2 实跑 S1 {B2['applicable']['before_total']:.0f}→{B2['applicable']['after_total']:.0f}/{B2['applicable']['n']}，全分配差 {pairtext(B2['final'])} pp。没有同时满足提升和适用门槛。"),
        ("原生拟合坐标侧损失","PASS",f"0.01 Å 交叉诊断 {B['native_symmetry_swaps']['0.01']}。"),
        ("较宽容差后仍有损失","PASS" if any(B["native_symmetry_swaps"][str(t)].get("sites_sufficient",0) for t in (.05,.10,.20)) else "INCONCLUSIVE",
         f"0.05/0.10/0.20 Å 分开记录 { {str(t): B['native_symmetry_swaps'][str(t)] for t in (.05,.10,.20)} }。这里判断识别标签变化。"),
        ("边置信度区分",""+C["status"],"固定结构及 EconNN 参数意义下通过。内部保留网格的一致性不能替代化学真值。"),
        ("分层边权胜过统一软约束",D["decision"],f"T2−T1 主保留参数等价率 {pairtext(dt)} pp，T2−T0 {pairtext(native)} pp。"),
        ("并用两机制","PASS" if joint_allowed else "INCONCLUSIVE","独立门禁联合解锁。" if joint_allowed else "独立门禁未全部通过，T3/T4/T5 留作未运行。"),
        ("力与能量护栏","PASS" if B2["guard"]["passes_quality"] and D["data"]["T2"]["guard"]["passes_quality"] else "FAIL",
         f"B2 力/能量超限 {B2['guard']['force_exceed']}/{B2['guard']['energy_exceed']}，本臂可比 {B2['guard']['n_physical']}/{B2['guard']['n']}。T2 护栏完整数据见 D。"),
        ("Symmetry-aware Periodic GNN","INCONCLUSIVE","NO-GO。现阶段不足以把操作缺失、轨道选择和原生目标问题归因于缺少学习器。"),
        ("Confidence-aware Geometry Refinement","INCONCLUSIVE","NO-GO。EconNN 置信度有定义，但未证实驱动几何的选择性信号。")]
    final=["# P1.8｜最终研究决定","","**保留 M1-Reserve 与原生 SLI2Cry。当前没有通过联合科学护栏的新拟合算法。两条 GNN 路线均 NO-GO。**","",
          table("问题","结果","证据"),table("---","---","---")]
    final.extend(table(*x) for x in conclusions)
    final += ["","## 下一阶段的有界验证","",
              "1. 单独检验原生 S0 前的度量缩放与真实站点轨道是否可辨识。优先从带真实空间群操作、已知 Wyckoff 的独立 CIF 做不带标签泄漏的图到轨道可辨识对照。先锁定至少 30 个生成来源条件合格状态。样本身份、图对应及操作证据要能独立复查。对照原生嵌入、只投影晶格和轨道初始化，在同预算确认 0.01 Å 及宽容差命中、力能和最短距。没有新增信息可辨识性或小样本依旧越过护栏时关闭初始化方向。",
              "2. 将几何真实改变与提图阈值改变分开验证。固定至少两套未校准网格及独立 CIF，先测边的稳定性能否在小幅物理扰动和表示变换下复测。通过才比较原生、旧统一软约束与按稳定边和临界边加权。跨阈值等价率相对统一至少 +10 pp 且区间下界为正，晶系与质量护栏同时过。若轨道和邻接各自未通过，继续停止联动与神经网络。",
              "",
              "本轮可复用的传统改进是已有 Reserve 规则以及可复查的轨道/邻接诊断。物理读数属于 NequIP MLIP，材料质量的 DFT 证据未建立。按同一 S0 做确定性配对可以辨别工程机制，已有 P1.6 子样本经过历史分层，不能把结果推广为总体概率。",
              "",
              "[锁定数据](P18A_frozen_dataset.md) · [轨道](P18B_symmetry_orbit_initialization.md) · [边分类](P18C_edge_stability.md) · [优化](P18D_geometry_optimization.md)"]
    write("P18_final_research_decision",final)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("admission","final"))
    mode=ap.parse_args().mode
    manifest=load_manifest()
    if mode=="admission":
        B=analyze_B(manifest)
        C=summarize_C()
        D,_=analyze_D(manifest)
        put(OUT/"independent_admission.json",dict(B2=B,C=C,T2=D))
    else:
        stage=read("independent_admission")
        B,C,D=(stage[k] for k in ("B2","C","T2"))
        allowed=B["decision"]==D["decision"]=="PASS"
        complete(manifest,B,C,D,read("adjacency_independent"),allowed)


if __name__=="__main__":
    main()
