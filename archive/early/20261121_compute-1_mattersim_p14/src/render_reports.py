"""Render all P14 reports from closed output records."""
import collections
import csv
from datetime import datetime
from pathlib import Path
import json
import re
import statistics as stats

from structure_metrics import ROOT, load

LABEL={"1m":"MatterSim 1M","5m":"MatterSim 5M","nequip_s":"NequIP OAM-S"}
STAGES={"single":"单点","fixed":"固定晶胞","cell":"联合","full_policy_total":"完整流程"}
PROTOCOL=load(ROOT/"audit/protocol.json")


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    def escape(value):
        return str(value).replace("|",r"\|")
    return "\n".join("| "+" | ".join(map(escape,r))+" |" for r in [headers, ["---"]*len(headers), *rows])


def report(name, title, *sections):
    with (ROOT/name).open("x") as f:
        f.write("# "+title+"\n\n"+"\n\n".join(sections)+"\n")


def md_num(x, n=3):
    return "未得" if x is None or x=="" else f"{float(x):.{n}f}"


def spread(x, n=3):
    return "未得" if not x else f"{x[1]:.{n}f} [{x[0]:.{n}f}, {x[2]:.{n}f}]"


def duration(arm):
    paths=[ROOT/f"audit/{arm}_{name}.txt" for name in ("start","end")]
    if all(p.is_file() for p in paths):
        stamps=[re.sub(r"[.,](\d{6})\d*",r".\1",p.read_text().strip()) for p in paths]
        starts,ends=map(datetime.fromisoformat,stamps)
        return (ends-starts).total_seconds()
    return None


def time_budget(s,timings,batch_rows):
    d=s["cost"]
    q=s["quantiles"]
    headers=["后端","阶段","有效计时／64","P50 s","P90 s","P95 s","最大 s","平均步数","CPU 核时","CUDA 区间 h"]
    rows=[[LABEL[a["backend"]],STAGES[a["stage"]],a["n_measured"],*[md_num(a.get(k),2) for k in
            ("p50_s","p90_s","p95_s","max_s","mean_steps","cpu_core_h","cuda_event_h")]]
          for a in q if a["group"]=="all"]
    report("reports/P14_Performance_Report.md","P14 性能与长尾",table(headers,rows),
      "完整流程含单点、固定晶胞、联合优化及结果文件写出前的开销。联合跳过以 0 步计入平均步数和流程时长，单阶段分位数排除跳过。GPU 区间是同步 CUDA event 之间的延迟，可能包括主机投递空等。CPU 核时为各进程的 user+system 累计。GPU 和 CPU 的时间不作为同硬件速度比。各状态和结构计时保留到行。",
      table(["计时边界","墙钟秒","显存或内存说明"],timings),
      table(["后端","批大小","E/F/S 等价","结构/s","图构造 s","CUDA 区间 s","CPU 核占用 %","GPU 利用率 %","峰值 MiB","ΔE eV","ΔF eV/Å","Δ应力 GPa"],batch_rows),
      "小批量是原生多图图构造和一次批次 E/F/S 求导。每种批大小用同一个 64 样本跑三次，吞吐和构图取中位数，误差取所有分量最大值。精度门为 1e-4 eV、5e-5 eV/Å、0.005 GPa。CUDA 时间只覆盖 CPU→GPU 图移送及原生势计算。设备利用率用分段 NVML 快照计算，样本不足的格子显示未得。正式三臂未对失败轨迹自动改势后重跑，回退率为 0。联合因固定硬门跳过率单列。当前未验证批量多结构 FIRE。",
      table(["后端","大小或少见层","样本","流程 P95 s","联合 P95 s","联合收敛"], [
          [LABEL[a["backend"]],a["group"],a["n"],md_num(a.get("p95_s"),2),
           md_num(next(z for z in q if z["backend"]==a["backend"] and z["group"]==a["group"] and z["stage"]=="cell").get("p95_s"),2),
           next(z for z in q if z["backend"]==a["backend"] and z["group"]==a["group"] and z["stage"]=="cell")["n_converged_or_point_ok"]]
          for a in q if a["stage"]=="full_policy_total" and a["group"] in ("n2_8","n9_16","n17_20","rare_sampled","f_block")]),
      "[逐结构 GPU 时间](../performance/gpu_timing.csv) · [CPU 时间](../performance/cpu_timing.csv) · [板卡与显存](../performance/memory_profile.csv) · [分层分位数](../performance/runtime_quantiles.csv) · [原生 batch 证据](../performance/batch) · [扩展成本](../performance/expansion_cost_estimate.md)")
    exp=d.get("raw_request_total",{})
    groups=d.get("separate_size_and_rare_costs",{})
    report("performance/expansion_cost_estimate.md","3,832 个请求的离线成本场景",
      table(["方案","1 张同型 H20 GPU·h 中值 [95%区间]","OAM-S CPU 核时 中值 [95%区间]"],[
          ["1M 全量",spread(exp.get("1m_gpu")),"—"],
          ["5M 全量",spread(exp.get("5m_gpu")),"—"],
          ["1M + 5M 复核",spread(exp.get("1m_plus_5m_gpu")),"—"],
          ["1M + OAM-S 复核",spread(exp.get("1m_gpu")),spread(exp.get("1m_plus_nequip_cpu_core"))]]),
      f"采用 4,000 次按互斥层抽结构 ID 的 bootstrap。在层内用同一严格结构组来自历史的请求重数加权，然后用已知的层请求数展开。抽样框实际覆盖 {d['accounted_requests']:,} 条，3,832 敏感性场景再乘 {d['raw_request_scenario_factor']:.6f}。重复请求也各算一次。失败检查开销计入，轮次间排队、重复加载、外部存储波动和跨机性能未估计。分层样本尤其稀有组很小，区间为抽样重算，仍可能低估跨系统开销。",
      f"两段规则用高分歧层、1M 联合失败或 H/I 标记触发整套复核。拟升级的请求数为 {spread(exp.get('upgrade_requests'),0)}，对原始 1M+OAM-S 首阶段同几何分歧的 CPU 预扫是已完成一次性工程成本。无已存预扫的新数据需另做配对单点。抽样重数加权的 1M 联合成功率为 {spread([100*x for x in d['weighted_1m_joint_success']],1) if 'weighted_1m_joint_success' in d else '未得'}%。",
      table(["大小或稀有层¹","请求数","1M GPU·h","5M GPU·h","OAM-S CPU 核时"],[
            [seg,spread(x["requests"],0),spread(x["1m_gpu"]),spread(x["5m_gpu"]),spread(x["oams_cpu_core"])] for seg,x in groups.items()]),
      "¹分段表以 3,830 条可用请求为范围。少见层含被分到 rare 的代表与各层中的 f-block，用于重叠敏感性查看。流程与重数加权按保留的同组代表估计，替代 CIF 的耗时差没有重测。这些成本不构成扩跑申请。")


def model_reports(quality,q,r):
    for arm,name in LABEL.items():
        def one(stage):
            data=next(a for a in q if a["backend"]==arm and a["stage"]==stage and a["group"]=="all")
            b=quality.get(f"{arm}_{stage}",{})
            numerical=md_num(data.get("p95_s"),2)
            return [STAGES[stage],b.get("passed",data.get("n_converged_or_point_ok",0)),data["n"],
                    " / ".join(f"{100*x:.1f}%" for x in b.get("wilson_95",[])) or "—",
                    data.get("n_step_cap","—"),data.get("n_skipped","—"),data.get("hard_events","—"),numerical]
        extra="" if arm=="1m" else ("联合收敛净变化为同结构配对，1M 失败 → 5M 通过 "
                    f"{r['1m_fail_5m_pass']} 例，1M 通过 → 5M 失败 {r['1m_pass_5m_fail']} 例，精确 McNemar p={r['exact_mcnemar_p']:.4f}。几何和 PBE 案例按独立指标另列。"
                    if arm=="5m" else "OAM-S 使用 4 个单线程 CPU 进程。逐结构比较使用同几何 SHA，模型供风险交叉查证。")
        changes=""
        if arm=="5m":
            changes=table(["阶段","双收敛","指标","差值中位数","均值 [探索性 95% CI]"],[
                [STAGES[stage],r[stage]["mutual_convergence_n"],key,md_num(v["median"],4),
                 spread([v["mean_bootstrap_95"][0],v["mean"],v["mean_bootstrap_95"][1]],4)]
                for stage in ("fixed","cell") if stage in r
                for key,v in r[stage].items() if key!="mutual_convergence_n"])
            changes+="\n\n各列为 5M−1M 的双收敛子集配对差。MaxF 和应力在各自势的终态评价，子集有条件选择，因此不能视作独立势质量收益。"
        files={"1m":"P14_MatterSim_1M_Report","5m":"P14_MatterSim_5M_Report","nequip_s":"P14_NequiP_Report"}
        report("reports/"+files[arm]+".md",name+" 64 结构配对",
               table(["阶段","通过","分母","Wilson 95%","达步数上限","跳过","硬异常","P95 秒"],[one(k) for k in ("single","fixed","cell")]),
               "固定晶胞的通过标准为最大原子力 ≤0.02 eV/Å。联合另要求应力张量最大绝对分量 ≤0.5 GPa。统一使用 FIRE 最多 150 步，固定与联合都由同一原始结构开始。收敛分母保留原始 64。几何门 A–D 为硬停止。保留的中间或最后安全结构只用于诊断。",
               extra, changes, "[单点原始张量](../single_point) · [弛豫和步骤日志](../relaxation) · [几何总表](../geometry/geometry_metrics.csv) · [模型锁](../audit/model_lock.json) · [PBE 力和应力](../geometry/pbe_control_errors.csv) · [1M／5M 收敛翻转](../disagreement/5m_convergence_flips.csv)")


def geometry(s):
    st=s["status_rows"]
    match=read("geometry/structure_matching.csv")
    hb=[r for r in st if r["hard_codes"]]
    report("reports/P14_Geometry_Report.md","P14 几何评价和失败账本",
      "A 为周期最近邻碰撞，B/C 为体积比越过 0.70/1.30，D 为非有效晶格或条件数 >30，E 为未收敛。F 位移 >0.75 Å，G 超过半数原子的分元素配位向量改变，H 每原子能升幅 >0.10 eV 或偏离 >2 eV，I 力 >20 eV/Å 或应力绝对分量 >20 GPa。A 同时用元素对间距低于两共价半径和的 0.52 倍，或低于该元素对初始最近距的 0.65 倍。最短距包含周期镜像。F–I 仅作为风险标记。终态 RMSD 以原子身份配对并去除整体平移，晶格变化单列。",
      table(["后端","固定 A–I 计数","联合 A–I 计数"],[[LABEL[a],
        " ".join(f"{k}:{s['quality'][f'{a}_fixed']['codes'].get(k,0)}" for k in "ABCDEFGHI"),
        " ".join(f"{k}:{s['quality'][f'{a}_cell']['codes'].get(k,0)}" for k in "ABCDEFGHI")] for a in LABEL]),
      table(["结构","材料","后端","步骤","硬门","原因"],[[r["structure_id"],r["formula"],LABEL[r["backend"]],STAGES[r["stage"]],r["hard_codes"],r["reason"]] for r in hb]),
      table(["势对","阶段","两侧均收敛","StructureMatcher 通过","体积差 >5%","RMSD >0.25 Å"],[
        [pair,STAGES[stage],len(rs),sum(x["structurematcher_fit"]=="True" for x in rs),
         sum(abs(float(x["volume_delta_pct"]))>5 for x in rs),sum(float(x["rmsd_A"])>.25 for x in rs)]
        for pair,stage in sorted({(r["relation"],r["mode"]) for r in match})
        for rs in [[x for x in match if x["relation"]==pair and x["mode"]==stage and x["structurematcher_fit"] in ("True","False")]]]),
      "晶格残差取体积相对偏差除以相应 30% 界和条件数除以 30 中的较大值，便于比较与锁定晶格门的距离。它由记录中的最后安全状态计算，门拒绝的状态另存。StructureMatcher 参数 ltol=0.20、stol=0.30、angle_tol=5°，scale=False，保留原晶胞。只有双侧合格终态计算配对指标，失败对仍列出。",
      "[逐结构几何](../geometry/geometry_metrics.csv) · [终态配对](../geometry/structure_matching.csv) · [异常和原因](../geometry/anomaly_records.csv) · [前序 PBE 终态匹配几何](../../20261121_compute-1_mattersim_p13/dft_comparison/geometry_comparison.csv)")


def disagreement(s):
    risks=s["risk_pairs"]
    pairs=sorted({r["relation"] for r in risks})
    tests=s["high_low"]
    rows=[]
    for pair in pairs:
        q=[r for r in risks if r["relation"]==pair and "score" in r]
        for r in sorted(q,key=lambda r:r["score"],reverse=True)[:5]:
            rows.append([pair,r["structure_id"],r["formula"],r["stratum"],md_num(r["force_vector_rmse"]),md_num(r["stress_component_rmse"]),
                         r["status_x"],r["status_y"],"是" if r.get("risk") else "—"])
    per={(r["structure_id"],r["relation"]):r for r in risks}
    rare={r["structure_id"] for r in s["cohort"] if r["stratum"]=="rare"}
    rare_rows=[]
    for pair in pairs:
        for group,include in (("少见优先层",lambda r:r["structure_id"] in rare),
                              ("其余层",lambda r:r["structure_id"] not in rare)):
            q=[r for r in risks if r["relation"]==pair and "score" in r and include(r)]
            rare_rows.append([pair,group,len(q),md_num(stats.median(r["score"] for r in q) if q else None),
                              md_num(stats.median(r["force_vector_rmse"] for r in q) if q else None),
                              md_num(stats.median(r["stress_component_rmse"] for r in q) if q else None)])
    concordant=[]
    for i in s["cohort"]:
        a=per[i["structure_id"],"1m–nequip_s"]
        b=per[i["structure_id"],"5m–nequip_s"]
        if ((a.get("score",0)>5 and b.get("score",0)>5) or (a.get("risk") and b.get("risk"))):
            concordant.append((i["structure_id"],i["formula"],md_num(a.get("score")),md_num(b.get("score")),a.get("risk","—"),b.get("risk","—")))
    report("disagreement/risk_analysis.md","模型分歧、人为风险阈值和分层差异",
      "相同状态上的力向量 RMSE 用每原子三分量平方和取均方，单位 eV/Å。应力用 3×3 分量 RMSE，单位 GPa。归一分歧分数为 hypot(F_RMSE/0.10, S_RMSE/0.50)。双收敛终态再看体积、RMSD、配位和 StructureMatcher。训练来源可能交叠，势间分歧衡量风险。绝对能量没有进入分数。",
      table(["1M 结果","高分歧","低分歧","Fisher 双侧 p"],[[x["metric"],f"{x['high_events']}/{x['high_n']}",
                f"{x['low_events']}/{x['low_n']}",md_num(x.get("fisher_p"),4)] for x in tests]),
      table(["势对","结构","材料","层","力 RMSE","应力 RMSE","左联合","右联合","合格终态风险"],rows),
      table(["势对","分层","n","分数中位","力 RMSE 中位","应力 RMSE 中位"],rare_rows),
      "以下是两种 MatterSim 都与 OAM-S 高单点分歧或共同触发终态风险的描述性示例。归一分数 5 仅作表排序后容易阅读的展示切点。",
      table(["结构","材料","1M vs S","5M vs S","1M 终态风险","5M 终态风险"],concordant),
      "高低分歧组的事件检查为探索性，三个 p 值未经校正，样本在同一档案内预先富集。建议用分歧、1M 收敛和风险码联合路由。当前不能按元素从单个高风险案例推出元素造成误差。",
      "[全部配对](model_disagreement.csv) · [高低组事件](high_low_tests.csv) · [路由标签](routing_labels.csv)")
    report("reports/P14_Disagreement_Report.md","P14 分歧审计",
      "[同状态分歧和高低分歧风险](../disagreement/risk_analysis.md) · [逐结构 E/F/S](../single_point) · [终态几何](P14_Geometry_Report.md)")


def pbe_and_alignn(s):
    raw=read("bandgap/alignn_predictions.csv")
    names=["input","mattersim_1m","mattersim_5m"]
    with (ROOT/"bandgap/geometry_sensitivity.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(r for r in raw if r["geometry"]!="input")
    p=s["pbe"]
    pbe_source=ROOT.parent/"20261121_compute-1_mattersim_p13/dft_comparison/geometry_comparison.csv"
    with pbe_source.open() as f:
        geo=[r for r in csv.DictReader(f) if r["reference"]=="pbe_final" and r["mode"]=="cell"]
    p_rows=[[r["formula"],LABEL[r["backend"]],md_num(r["force_vector_rmse"],6),
             md_num(r["stress_component_rmse"],4),md_num(r["max_abs_stress_delta_GPa"],4)] for r in p]
    a_rows=[]
    for n in names:
        q=[a for a in raw if a["geometry"]==n]
        p=[a for a in q if a["status"]=="PASS"]
        dif=[float(a["change_eV"]) for a in p if a["accepted_endpoint"]=="True"]
        a_rows.append([n,len(q),len(p),len(dif),
            md_num(stats.median(dif) if dif else None,4),md_num(stats.median(map(abs,dif)) if dif else None,4),
            md_num(max(map(abs,dif),default=None),4),sum(x["status"]=="FAIL" for x in q)])
    report("reports/P14_PBE_ALIGNN_Report.md","P12 PBE 对照和 ALIGNN 几何敏感性",
      "Si、NaCl、BaS 使用已存在的 P12 PBE 终态。P14 在完全一致的几何和原子序上重新取得三种势 E/F/S，并逐个核对状态 SHA。以下误差是固定 PBE 几何上的残余；三个高对称样本不能代表复杂结构。P12 未获得完整 Ag₂S₂ PBE 弛豫终态及带隙，保留在 P13 风险档案。",
      table(["PBE 几何","后端","力向量 RMSE eV/Å","应力 RMSE GPa","最大应力分量误差 GPa"],p_rows),
      table(["材料","后端","相对体积 %","RMSD Å","StructureMatcher"],[
          [r["formula"],LABEL[r["backend"]],md_num(r["relative_volume_pct"]),md_num(r["fixed_identity_periodic_rmsd_A"],6),r["structurematcher_fit"]] for r in geo]),
      "上一表是 P13 已验收的终态几何配对。P14 同 PBE 几何的能量原值分别保存，跨模型不比较能量零点。形成能和 Energy Above Hull 所需同势参考态和竞争相未建立，P14 的 MatterSim 能量用途限于预筛。",
      table(["ALIGNN 几何","计划行","预测行","接受终态","Δ中位 eV","|Δ| 中位 eV","最大 |Δ| eV","预测失败"],a_rows),
      "ALIGNN 使用 P13 HTS 权重和折算前原始模型输出，三套几何统一转 JSON。零步同 SHA 复用同输入预测。有可导出安全端点的失败轨迹也保留预测，仅放在诊断行。变动衡量代理对几何的敏感性。没有 PBE 或其他真实标签覆盖这些 64 例。",
      "[PBE 原始张量与能量](../audit/PBE_controls) · [ALIGNN 全部状态](../bandgap/alignn_predictions.csv) · [几何敏感性](../bandgap/geometry_sensitivity.csv) · [P13 带隙校准](../../20261121_compute-1_mattersim_p13/reports/P13_DFT_Comparison.md)")
    return a_rows

def memory_and_batch():
    mem=read("performance/memory_profile.csv")
    timing=[]
    for a in ("1m","5m"):
        sub=[r for r in mem if r["backend"]==a]
        m=[max(float(r[k]) for r in sub if r[k]) for k in ("peak_allocated_MiB","peak_reserved_MiB","board_peak_observed_MiB")]
        timing.append([LABEL[a]+" 正式",md_num(duration(a),2),
            f"分配 {m[0]:.1f} MiB／保留 {m[1]:.1f} MiB／板卡观测峰 {m[2]:.0f} MiB"])
    mon=list((ROOT/"performance").glob("nequip_*_cpu_monitor.jsonl"))
    samples=[json.loads(l) for p in mon for l in p.read_text().splitlines()]
    peak=max((sum(a["rss_B"] for a in d["own_processes"])/2**30 for d in samples),default=None)
    avail=min((d["host_available_B"]/2**30 for d in samples),default=None)
    timing.append(["OAM-S CPU 正式含 PBE",md_num(duration("nequip"),2),f"4 工人 RSS 合计峰 {md_num(peak,2)} GiB，最低主机可用 {md_num(avail,1)} GiB"])
    timing.append(["两势原生批及 PBE",md_num(duration("batch"),2),"使用同一 H20"])
    rows=[]
    monitor=ROOT/"performance/batch_gpu_monitor.jsonl"
    logs=[json.loads(l) for l in monitor.read_text().splitlines()] if monitor.is_file() else []
    for arm in ("1m","5m"):
        for n in (1,4,8,16):
            p=ROOT/f"performance/batch/{arm}/batch{n}.json"
            r=load(p) if p.is_file() else {"status":"NOT_RUN","results":[]}
            reps=r["results"]
            med=lambda v: stats.median(v) if v else None
            sample_gpu=[v["gpu_util_pct"] for v in logs if "gpu_util_pct" in v and r.get("start_epoch",1e20)<=v["epoch"]<=r.get("end_epoch",0)]
            delta=[max((i["max_component_differences"][k] for i in reps),default=None) for k in ("energy_eV","forces_eV_A","stress_GPa")]
            rows.append([LABEL[arm],n,r["status"],md_num(med([x["throughput"] for x in reps]),2),
                md_num(med([x["cpu_graph_loading_s"] for x in reps]),3),
                md_num(med([x["cuda_timeline_s"] for x in reps]),3),
                md_num(med([100*x["cpu_process_s"]/x["wall_s"] for x in reps]),1),
                md_num(stats.mean(sample_gpu) if sample_gpu else None,1),md_num(r.get("peak_allocated_MiB"),1),
                *[("未得" if m is None else f"{m:.3g}") for m in delta]])
    return timing,rows


def decision(s,batch_rows):
    q=s["quality"]; m=q["1m_cell"]; cfg=PROTOCOL["decision"]
    complete=s["completed"] and len(s["pbe"])==9
    valid_batch=any(r[0]==LABEL["1m"] and r[1]>1 and r[2]=="PASS" for r in batch_rows)
    severe=len({r["structure_id"] for r in s["status_rows"] if r["backend"]=="1m" and r["hard_codes"]})
    failure_notes=[]
    if m["passed"]<cfg["conditional_joint_min"]:
        failure_notes.append(f"1M 联合收敛 {m['passed']}/64，低于条件放行门 {cfg['conditional_joint_min']}/64。")
    if severe>cfg["serious_anomaly_max_for_go"]:
        failure_notes.append(f"1M 有 {severe} 个结构触发硬几何门，高于全量门允许的 {cfg['serious_anomaly_max_for_go']} 个。")
    if not complete:
        failure_notes.append("三臂正式结果或历史 PBE 对照未完整交付。")
    if not valid_batch:
        failure_notes.append("1M 没有通过已冻结精度门的多图 batch。")
    if m["passed"]<cfg["conditional_joint_min"] or not complete or not valid_batch:
        status="STOP"
    elif m["passed"]<cfg["go_joint_min"] or severe>cfg["serious_anomaly_max_for_go"]:
        status="CONDITIONAL GO"
    else:
        status="GO"
    summary=f"{status}。MatterSim 1M 固定晶胞 {q['1m_fixed']['passed']}/64，联合 {m['passed']}/64。5M 联合 {q['5m_cell']['passed']}/64，OAM-S 联合 {q['nequip_s_cell']['passed']}/64。"
    report("reports/P14_GO_STOP_Decision.md","P14 批量扩展决定",summary,
           "\n".join("- "+x for x in failure_notes) or "量化门已满足。还需检查适用域和人工审核路由。",
           "固定门为 61/64 联合收敛进入常规放行评估，58/64 是最低条件放行计数。A–D 检查及输出账本用于识别失败。高低分歧、样本复杂度和势间结果详见相关报告。即使通过批单点精度门，批 FIRE 性能也需独立验证。",
           "1M 可保留同几何、带标记的快速单点能量／力／应力预筛。5M 和 OAM-S 用来复核指定失败和分歧结构。模型交叉一致只提供风险线索。所有扩展需独立授权和完整质量验收。",
           "[模型成对结果](P14_MatterSim_5M_Report.md) · [几何失败](P14_Geometry_Report.md) · [成本与长尾](P14_Performance_Report.md)")
    report("reports/P14_Expansion_Plan.md","后续校准范围与批量扩展门",
           f"本轮决策 {status}。本文件只保留可审计的后续路线。3,832 条未启动。",
           "1. 把 1M 固定 150 步内未收敛、起始几何门失败和联合路径几何门失败分别汇总。保留原标准和失败结构，优先检查各组长尾，任何新优化协议需另设合同和独立确认集。\n"
           "2. 下一轮 PBE 校准若获授权，至少预先锁定 12 例。按 4 例高分歧、4 例低分歧对照、4 例大晶胞或少见元素选同几何 E/F/S。建议其中约 4 例有实质判断冲突的结构做独立 PBE 晶胞优化，规模不足以认证整个材料空间。已有 Ag₂S₂ 未完成 PBE 终态，可单列技术特殊项。\n"
           "3. 通过新确认门后再申请生产范围、队列资源、复核比例及停机规则。复核选择以 1M 联合未收敛、H/I 或高分歧为触发。预算区间见成本文件。稳定性或形成能的升级需同势、同协议的元素与竞争相参考。",
           "[成本场景](../performance/expansion_cost_estimate.md) · [PBE 校准](P14_PBE_ALIGNN_Report.md) · [复核路由](../disagreement/routing_labels.csv)")
    return status,summary


def main():
    s=load(ROOT/"audit/analysis_summary.json")
    times,batches=memory_and_batch()
    model_reports(s["quality"],s["quantiles"],s["pairs_5m"])
    geometry(s)
    disagreement(s)
    coverage=pbe_and_alignn(s)
    time_budget(s,times,batches)
    status,sentence=decision(s,batches)
    q=s["quality"]; c=s["cost"].get("raw_request_total",{})
    p95=next(d.get("p95_s") for d in s["quantiles"] if d["backend"]=="1m" and d["stage"]=="full_policy_total" and d["group"]=="all")
    cell=next(d.get("p95_s") for d in s["quantiles"] if d["backend"]=="1m" and d["stage"]=="cell" and d["group"]=="all")
    hold=sum(duration(a) or 0 for a in ("1m","5m","batch"))
    high=next(x for x in s["high_low"] if x["metric"]=="cell_fail")
    report("README.md","P14 MatterSim 分层配对评价",f"**{sentence}**",
       "各阶段通过数均以固定分母 64 报告。64 个独立组来自 3,832 条历史端点，覆盖 60 个化学体系、57 种元素、2–20 原子。抽样配比为 16／16／12／8／8／4。",
       f"- 1M 全流程 P95 为 {md_num(p95,2)} 秒，联合单阶段 P95 为 {md_num(cell,2)} 秒。正式两势及原生 batch GPU 3 实测作业墙钟合计约 {hold/60:.2f} 分钟。\n"
       f"- 1M 联合失败在高、低分歧组分别为 {high['high_events']}/{high['high_n']}、{high['low_events']}/{high['low_n']}。\n"
       f"- 3,832 请求的 1M 工程成本估计 {spread(c.get('1m_gpu'),2)} GPU·h。预估无新任务被启动。\n"
       f"- P12 同状态 PBE E/F/S 对照 {len(s['pbe'])}/9。ALIGNN 预测覆盖 input／1M／5M 为 "+"/".join(str(row[2]) for row in coverage)+"，合格联合终态的代理敏感性单列。",
       "本轮不新增 DFT、不生成或训练。GPU 4 无 P14 CUDA 上下文。MatterSim 总能量为预筛数值，ALIGNN 为带隙代理。失败结构和过程日志完整保留。",
       "## 结果入口\n\n"
       "- [抽样与历史映射](sampling/P14_Sampling_Report.md) · [源文件和哈希核验](audit/hash_verification.json)\n"
       "- [1M](reports/P14_MatterSim_1M_Report.md) · [5M](reports/P14_MatterSim_5M_Report.md) · [OAM-S](reports/P14_NequiP_Report.md)\n"
       "- [几何与异常](reports/P14_Geometry_Report.md) · [模型分歧](reports/P14_Disagreement_Report.md) · [PBE 与 ALIGNN](reports/P14_PBE_ALIGNN_Report.md)\n"
       "- [计时、批吞吐和预测](reports/P14_Performance_Report.md) · [扩展门](reports/P14_GO_STOP_Decision.md) · [后续计划](reports/P14_Expansion_Plan.md)\n"
       "- [输出文件 SHA256](SHA256SUMS)")
    print(status,sentence)


if __name__=="__main__":
    main()
