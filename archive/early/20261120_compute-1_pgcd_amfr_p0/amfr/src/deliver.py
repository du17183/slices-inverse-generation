"""Render P0 decisions from frozen gates and captured CPU/GPU measurements."""
from collections import Counter
from datetime import datetime
import json
import re
import statistics
from pathlib import Path
import numpy as np

R = Path("amfr")
L = R/"logs"
P = R/"profiling"
M = json.loads((R/"results/metrics.json").read_text())
CFG = json.loads((R/"configs/protocol.json").read_text())


def jsonl(file):
    with file.open() as stream:
        return [json.loads(line) for line in stream]


def tlog(file):
    content = file.read_text()
    times = [datetime.fromisoformat(x) for x in content.splitlines() if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d",x)]
    return (times[-1]-times[0]).total_seconds() if len(times)==2 else None


def durable(path,text):
    with path.open("x") as f:
        f.write(text)


def pct(confidence):
    a,b=confidence["CI95"]
    return f'{confidence["point"]:+.2%} [{a:+.2%}, {b:+.2%}]'


def numeric(stage):
    timing = M["CPU_full_profile"]["all"]["timing"]
    return "\n".join(f'| {name} | {x["n"]} | {x["median"]:.3f} | {x["p95"]:.3f} | {x["max"]:.5g} |'
                     for name,key in stage if (x:=timing[key]) is not None)


def optimization(obs):
    stage1 = {r["id"]:r for r in jsonl(P/"full_stage12.jsonl")}
    n=len(obs)
    caps={"n":n,"repeats":[r["id"] for r in obs if r.get("official_split_match")],
          "route_layers":Counter(r["arms"].get("B3",{}).get("route","MISSING") for r in obs)}
    arms = {}
    for name in ("B0","B1","B3"):
        items=[(r["id"],r["arms"].get(name,{})) for r in obs]
        core_sec=sum(x.get("routing_compute_seconds",0) for i,x in items)
        history=sum(stage1[i]["wall_seconds"] for i,x in items)
        ok=sum(x.get("qualified",False) for i,x in items)
        per = [(i,x) for i,x in items if "routing_compute_seconds" in x]
        native_convergence=sum(x.get("converged",False) for i,x in items)
        arms[name] = {
            "requests":n, "attempted":len(per),"relax_wall_seconds":core_sec,
            "total_candidate_work_seconds":history+core_sec,
            "posthoc_evaluation_seconds":sum(x.get("evaluation_seconds",0) for i,x in items),
            "returned":sum(x.get("status")=="RETURNED" for i,x in items),
            "qualified":ok,"matched":sum(x.get("match",False) for i,x in items),"converged":native_convergence,
            "candidate_cost_sec_per_qualified":(history+core_sec)/ok if ok else None,
            "optimizer_steps_with_rejected_short_budget":sum(
              x.get("steps",0)+(x.get("short_trial") or {}).get("steps",0) for i,x in items),
            "failure_ids":[i for i,x in items if not x.get("qualified",False)],
        }
        for key in ("routing_compute_seconds","max_force","min_distance","steps","energy_eV_atom"):
            values=[x[key] for _,x in per if x.get(key) is not None]
            if values:
                arms[name][key+"_median_p95_max"]=list(map(float,np.quantile(values,[.5,.95,1])))
    return caps | {"arms":arms}


cpu_detail = {}
if (P/"CPU_component_detail.jsonl").exists():
    details=jsonl(P/"CPU_component_detail.jsonl")
    cpu_detail = {"n":len(details), "geometry_hash_equal":sum(r["stage_geometry_matches_first_run"] and r["status"]=="HANDOFF" for r in details),
                  "handoff":sum(r["status"]=="HANDOFF" for r in details)}
    for name,ks in {
        "邻接与配对势构造": ("get_uncovered_pair","get_uncovered_pair_lj","get_covered_pair_lj"),
        "原生 GFN-FF helper":("run_gfnff_helper",),
        "拓扑与度量":("convert_graph","simple_cycle_basis","get_lattice_basis","get_cocycle_basis","get_metric_tensor")}.items():
        data=[sum(r["timings"].get(k+"_seconds",0.) for k in ks) for r in details if r["status"]=="HANDOFF"]
        cpu_detail[name]={"n":len(data),"median":statistics.median(data),"sum":sum(data),"p95":float(np.quantile(data,.95))}

status_dirs = [
    ("CUDA 探针","gpu4_probe.log"),("原生/分拆默认冒烟","stage3_gpu4_smoke.log"),
    ("确定性冒烟","stage3_gpu4_det_smoke.log"),("正式 GPU 对照","stage3_gpu4_det_full.log"),
]
budget = {name:tlog(L/file) for name,file in status_dirs if (L/file).exists()}
start=datetime.fromisoformat((L/"gpu4_compile_start.txt").read_text().strip())
end=datetime.fromisoformat((L/"gpu4_compile_end.txt").read_text().strip())
budget["CUDA 势载体编译"]=(end-start).total_seconds()
budget["job_bound_gpu4_hours"]=sum(x for x in budget.values() if x is not None)/3600
pred = M.get("full_comparison",{}).get("val")
n = M.get("full_stage3_n",0)
status = "INCOMPLETE"
reason = "还未形成完整 GPU 对照。"
data = {}
if pred:
    raw = jsonl(P/"full_det_stage3.jsonl")
    data= {k:optimization([r for r in raw if k=="all" or r["split"]==k]) for k in ("all","train","val")}
    conv=pred["paired"]["B3"]
    guard = CFG["go"]
    components = dict(
        time=(conv["wall_saving"]["point"]>=guard["min_wall_saving"] and conv["wall_saving"]["CI95"][0]>0),
        match=conv["match_delta"]["CI95"][0] >= -guard["max_match_loss"],
        qualified=conv["qualified_delta"]["CI95"][0] >= -guard["max_qualified_loss"],
        energy=conv.get("joint_qualified_energy_delta",{}).get("CI95",[None,float("inf")])[1] <= guard["max_endpoint_energy_increase_eV_atom"],
        fallback=data["val"]["route_layers"].get("FULL",0)+data["val"]["route_layers"].get("SHORT_THEN_FULL",0)>0)
    status = "GO" if n==500 and all(components.values()) else "STOP" if n==500 else "INCOMPLETE"
    reason = "。".join(("通过 " if v else "未通过 ")+k for k,v in components.items())+"。"
    data["gates"]=components
    cohort={r["id"]:r for r in jsonl(P/"cohort.jsonl")}
    validation=[r for r in raw if r["split"]=="val"]
    data["descriptive_strata"]={}
    for label,key,bounds in (("原子数","n",[5,10,15,20]),("最大商图度","max_degree",[7,12,24])):
        lo=0
        for up in bounds:
            members=[r for r in validation if lo < cohort[r["id"]][key] <= up]
            if members:
                data["descriptive_strata"][f"{label} {lo+1}–{up}"]=optimization(members)
            lo=up

receipt = {"gpu4_charged_upper_bound":budget,"AMFR":status,"reason":reason,
           "PGCD":"BLOCKED_MISSING_VERSION_MATCHED_AUTHOR_CHECKPOINT","gpu3_cuda_started":False,
           "cpu_dissect_profile":cpu_detail,"full_calls":data}
durable(R/"results/decision.json",json.dumps(receipt,indent=2,ensure_ascii=False)+"\n")
text = [
    "# AMFR P0｜SLI2Cry 同起点重建与计时", "",
    f"**{status}。** {reason} 500 个冻结输入分为 100 个开发与 400 个验证材料。CPU 498/500 到达 Stage 2 交接，mp-1104659、mp-23456 在原生晶格基构造失败。参考结构来自官方仓库 MP-20 mini 资产，以两项标签唯一匹配并复核组成。500 个材料全部计入分母。", "",
    "## CPU 阶段瓶颈", "",
    "| 描述 | n | 中位数 | P95 | 最大 |", "| --- | ---: | ---: | ---: | ---: |",
    numeric((("Stage 1 原生含 GFN，秒","stage1_seconds"),("内含 GFN 目标，秒","gfn_targets_seconds"),
             ("Stage 2，秒","stage2_seconds"),("L-BFGS-B，秒","lbfgs_seconds"),("L-BFGS-B 目标调用，次","lbfgs_funcalls"),
             ("L-BFGS-B 迭代，次","lbfgs_nit"),("几何目标端点，原生单位","objective_final"),
             ("Stage 1+2 每材料墙钟，秒","stage12_trial_wall"))), "",
    "分层有 1–20 原子、1–6 个元素、7 类晶系，按商图度分层覆盖近邻复杂性。500 条来源图都单分量且周期秩 3，结果适用该范围。首次 CPU 阶段使用六个单线程进程，墙钟 203.48 秒，用户 CPU 时间 1,192.69 秒。Stage 1 和 Stage 2 独立按原生成边界观测，GFN 子段含在 Stage 1。 [分层身份](../amfr/profiling/cohort.jsonl) · [逐阶段结构和耗时](../amfr/profiling/full_stage12.jsonl) · [原生阶段合同](../audit/source_audit.md)", "",
    "## GPU 工程门", "",
    "原 GPU4 默认数学模式的冒烟为 9/12。mp-182 和 mp-1226229 已收敛但超出记录的一致性容差。mp-754382 的起始体积约 0.59 Å³/atom，B0、B2 均未收敛并出现数量级分歧。保持同一 TorchScript 权重、GPU 和 2×10⁻⁶ 一致性容差，启用 PyTorch 确定性算法与固定 cuBLAS 工作区，12/12 通过，才启动正式对照。等价表示原生与拆分执行通过字段比较。病态晶胞即使可重复也未被记为合格。 [原冒烟](../amfr/profiling/smoke_stage3.jsonl) · [确定性复验](../amfr/profiling/smoke_det_stage3.jsonl) · [合同](../amfr/configs/deterministic_diagnostic.md)", "",
]
if cpu_detail:
    text += [
       f"CPU 耗时细分的第二遍测量有 {cpu_detail['n']} 条，{cpu_detail['geometry_hash_equal']} 条成功几何阶段身份哈希与原次相符，两次都失败的结构另计。",
       "",
       "| 子项 | n | 中位秒 | P95 秒 |",
       "| --- | ---: | ---: | ---: |",
       *[f'| {key} | {x["n"]} | {x["median"]:.5f} | {x["p95"]:.5f} |'
         for key,x in cpu_detail.items() if isinstance(x,dict)], "",
       "[额外 CPU 时间观测](../amfr/profiling/CPU_component_detail.jsonl)", "",
    ]
if pred:
    text += [
        "## 正式同起点验证", "",
        "| 臂 | 最终返回 / 400 | 优化器收敛 / 400 | 几何与力合格 / 400 | 参考匹配 / 400 | 晶系命中 / 400 | Stage 3 秒/输入中位 | 计算秒/合格端点 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm,k in (("B0 原生完整","B0"),("B1 固定短","B1"),("B2 完整预算","B0"),("B3 自适应","B3")):
        x=pred["arms"][k]
        text.append(f'| {arm} | {x["returned"]} | {x["converged"]} | {x["qualified"]} | {x["match"]} | {x["crystal_hit"]} | {x["routing_compute_seconds"]["median"]:.3f} | {x["seconds_per_qualified"]:.3f} |')
    text += ["", "B2 的唯一执行差别是额外重复，预算和代码等同 B0。12 个独立冒烟后，正式计数共用 B0，三个实测臂均从同一个 CPU Stage 2 字节快照开始。计算秒/合格端点包含共用 CPU 阶段和每臂核心执行时钟。正式耗时与各资源分别保存在账本。", ""]
    for arm in ("B1","B3"):
        p=pred["paired"][arm]
        e=p.get("joint_qualified_energy_delta")
        text.append(f'- {arm} 相对 B0，时间节省 {pct(p["wall_saving"])}，StructureMatcher 匹配率差 {pct(p["match_delta"])}，合格率差 {pct(p["qualified_delta"])}。')
        if e is not None:
            text.append(f'  双臂均通过的 n={e["n"]}，OAM-L 能量配对差 {e["point"]:+.6f} eV/atom，95% CI [{e["CI95"][0]:+.6f}, {e["CI95"][1]:+.6f}]。')
    text += ["", "B3 验证的路由次数为 "+str(dict(data["val"]["route_layers"]))+"。短试合格时，原生完整臂也会按同一优化器判据提前停。若短试失败后回退，需要加计一次短试和一次筛门单点。这解释了为什么原生自带提前停会限制控制器的可节省空间。", "", "[完整 500 输入及真实优化器记录](../amfr/profiling/full_det_stage3.jsonl) · [置信区间与逐臂几何](../amfr/results/metrics.json)", ""]
    text += [
        "### 验证集复杂度拆分", "",
        "| 分层 | n | B0 / B3 合格端点 | B0 / B3 Stage 3 累计秒 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label,g in data["descriptive_strata"].items():
        a,b=(g["arms"][arm] for arm in ("B0","B3"))
        text.append(f'| {label} | {g["n"]} | {a["qualified"]} / {b["qualified"]} | {a["relax_wall_seconds"]:.2f} / {b["relax_wall_seconds"]:.2f} |')
    text += ["", "两个分层族分别汇报且互相重叠。分层比较只用于定位成本。", ""]
text += ["## 资源结算", "",
         f'GPU4 任务墙钟保守合计 {budget["job_bound_gpu4_hours"]:.4f} GPU·h，含启停、离线载体编译、两次冒烟和正式进程。GPU3 未启动 CUDA。CPU 阶段单计。',
         "",
         "OAM-L 属于机器学习势。结构匹配使用 Pymatgen StructureMatcher，能量和最大力仅解释为该势评价。逐条端点、能量、失败与原生完成状态均可从 JSONL 复核。 [资源追踪](../amfr/logs/gpu4_monitor.log) · [判定和资源台账](../amfr/results/decision.json)",
]
durable(Path("reports/AMFR_P0_Report.md"),"\n".join(text)+"\n")
