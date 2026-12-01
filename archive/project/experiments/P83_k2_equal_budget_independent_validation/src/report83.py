"""Pairing, reports, and resource accounting for three fixed training budgets."""
from collections import Counter
import csv
import datetime
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import t

from core83 import *

REPORT = OUT / "reports"
TITLES = {"B1":"Equal Updates", "B2":"Equal Main-task Tokens", "B3":"Equal CUDA Update Clock"}
SLUGS = {"B1":"updates", "B2":"tokens", "B3":"time"}
METRICS = ("joint", "novel", "reasonable", "unique", "hits")
PROXIES = ("ALIGNN", "P0")

def write(name, content):
    p = REPORT / f"P83_{name}.md"
    tmp = p.with_suffix(".partial")
    tmp.write_text(content.rstrip() + "\n")
    tmp.replace(p)

def tab(headers, rows):
    h = [headers, ["---"]*len(headers), *rows]
    return "\n".join("| " + " | ".join(str(x) for x in row) + " |" for row in h)

def to_csv(p, rows):
    with p.open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def rel(p,q):
    return 100*(p-q)/abs(q) if q else None

def q95(a):
    return np.quantile(a,[.025,.975]).tolist()

def seed_result(p):
    p = np.asarray(p)
    m, sd = float(p.mean()), float(p.std(ddof=1))
    radius = float(t.ppf(.975,2))*sd/math.sqrt(3)
    return dict(delta_pp=m,sd_pp=sd,seed95=[m-radius,m+radius])

def num(x, digits=2):
    return f"{x:.{digits}f}" if x is not None else "未记录"

def ci(x):
    return f"[{x[0]:+.2f}, {x[1]:+.2f}]"

def fmt(x):
    return f"{x:+.2f}"

def history(cases, leases):
    h = {v["work"][1]:v for v in read(P82/"logs/gpu_budget.json") if v["work"][0]=="train82.py" and v["work"][1].startswith(("A3-","A4-"))}
    records=[]
    for b in PHASES:
        for name,c in cases[b].items():
            original=read(P82/"training"/c["arm"]/"done.json")
            raw=[json.loads(l) for l in (P82/"training"/c["arm"]/"updates.jsonl").read_text().splitlines()][:c["step"]]
            values=[l for l in raw[-50:]]
            denom=sum(l["tokens"] for l in values)
            a_denom=sum(l["auxiliary_tokens"] for l in values)
            p=read(OUT/b/"generation"/name/"done.json") if (OUT/b/"generation"/name/"done.json").exists() else None
            records.append(dict(budget=b,case=name,training_seed=c["training_seed"],method=c["method"],updates=c["step"],main_tokens=c["tokens"],
                auxiliary_tokens=c["auxiliary_tokens"],exposures=c["exposures"],effective_epoch=c["exposures"]/20000,
                training_event_s=c["gpu_event_s"],over_60s=c["gpu_event_s"]-60 if b=="B3" else None,
                synchronized_update_wall_s=c["step_wall_s"],wall_minus_event_s=c["step_wall_s"]-c["gpu_event_s"],
                cumulative_snapshot_wall_s=c["snapshot_wall_s"], historical_full_arm_elapsed_s=original["elapsed_s"],
                historical_full_arm_lease_wall_s=h[c["arm"]]["wall_s"],historical_gpu=h[c["arm"]]["card"],
                update_event_p95_s=float(np.quantile([l["gpu_event_s"] for l in raw],.95)),
                update_wall_p95_s=float(np.quantile([l["step_wall_s"] for l in raw],.95)),
                valid_nll=read(Path(c["resource"])).get("validation",{}).get("nll"),
                historical_gpu_start_utilization_pct=h[c["arm"]]["preflight_utilization_percent"],
                historical_gpu_start_processes=h[c["arm"]]["preflight_processes"],
                rolling50_main_nll=sum(l["generation"]*l["tokens"] for l in values)/denom,
                rolling50_aux_nll=sum(l["auxiliary"]*l["auxiliary_tokens"] for l in values)/a_denom if a_denom else None,
                p83_inference_hold_s=p["wall_s"] if p else None,weights_sha256=c["sha256"]))
    to_csv(REPORT/"P83_training_and_inference_resources.csv",records)
    write("training_efficiency_analysis", "# 三种训练预算与本轮部署成本\n\n"+tab(
        ("预算","方法/Seed","Updates","主 Token","辅助 Token","累计更新 CUDA 事件 s","累计同步更新墙钟 s","墙钟与事件差 s",
         "首次跨 60 s 超出 ms","历史快照累计墙钟 s","历史完整训练持卡 s","P83 单臂推理持卡 s"),
        ([x["budget"],x["case"],x["updates"],x["main_tokens"],x["auxiliary_tokens"],num(x["training_event_s"],4),
          num(x["synchronized_update_wall_s"],4),num(x["wall_minus_event_s"],4),num(x["over_60s"]*1000,3) if x["over_60s"] is not None else "—",
          num(x["cumulative_snapshot_wall_s"]),num(x["historical_full_arm_lease_wall_s"]),num(x["p83_inference_hold_s"])] for x in records))
        + "\n\nCUDA 更新时钟由每步 CUDA start/end event 累加。更新墙钟含数据准备、事件同步及其他 CPU 开销，墙钟与事件之差无法分离纯同步等待。完整训练持卡包含写盘和验证，表中同一训练臂在三类比较重复引用。实际共享干扰记录见历史显存与进程抽样，其对每步时钟的贡献未单独测量。逐更新 P95 已保存。\n\n"
        +"P83 只发生推理，重新加载模型及核验的成本记入 P83 租约。结构重构、结构匹配、ALIGNN、P0 均运行于 CPU。有效/代理联合吞吐分别给出每 GPU 推理小时和每个 CPU 重构 worker 小时的分母。共享硬件的端到端整体观测另列，不向各方法虚分公共排队时间。\n\n"
        +"[训练与推理逐臂账本](P83_training_and_inference_resources.csv) · [历史共享进程](../../P82_large_scale_conditional_control_replication/logs/gpu_observations.jsonl) · [本轮 GPU 账本](../logs/gpu_budget.json)。")
    matched = {}
    for b in PHASES:
        matched[b] = {}
        for seed in SEEDS:
            m,k = (next(x for x in records if x["budget"]==b and x["training_seed"]==seed and x["method"]==method) for method in ("MLE","K2"))
            matched[b][seed] = dict(delta_updates=k["updates"]-m["updates"],delta_main_tokens=k["main_tokens"]-m["main_tokens"],
                auxiliary_tokens=k["auxiliary_tokens"],delta_event_s=k["training_event_s"]-m["training_event_s"],
                delta_synchronized_wall_s=k["synchronized_update_wall_s"]-m["synchronized_update_wall_s"],
                event_pct=rel(k["training_event_s"],m["training_event_s"]))
    dump(OUT/"manifests/training_budget_deltas.json",matched)
    p=REPORT/"P83_training_efficiency_analysis.md"
    text=p.read_text()+"\n"+tab(("预算","训练 Seed","K2 更新差","K2 主 Token 差","K2 辅 Token","K2 事件差 s","K2 事件相对变化 %"),
       ([b,seed,r["delta_updates"],r["delta_main_tokens"],r["auxiliary_tokens"],fmt(r["delta_event_s"]),fmt(r["event_pct"])]
         for b, seeds in matched.items() for seed,r in seeds.items()))
    write("training_efficiency_analysis",text)
    return records

def measure(phase,cases):
    root=OUT/phase
    lease={v["card"]:v for v in read(OUT/"logs/gpu_budget.json") if v["work"][-1]==phase}
    metrics=read(root/"analysis/metrics.json")
    roster_rows=roster(phase)
    req=[r["request_id"] for r in roster_rows]
    n=len(req)
    assert len(set(req))==n
    rows=[]
    for name,c in cases.items():
        m=metrics[name]
        rawfiles=sorted((root/"generation"/name).glob("block_*.json"))
        raw=[r for f in rawfiles for r in read(f)["records"]]
        assert [r["request_id"] for r in raw]==req and len({r["sample_id"] for r in raw})==n
        assert all(r["checkpoint_sha"]==c["sha256"] and r["train_seed"]==c["training_seed"] for r in raw)
        analysis = read(root/"analysis"/f"rows_{name}.json")
        assert [r["request"] for r in analysis]==req
        g=read(root/"generation"/name/"done.json")
        assert g["weight_sha"]==c["sha256"] and g["count"]==n and g["card"]==c["card"]
        aligned=m["metrics"]["ALIGNN"]
        p0=m["metrics"]["P0"]
        good=aligned["unique"]*n/100
        joint=aligned["joint"]*n/100
        rows.append(dict(budget=phase,seed=c["training_seed"],method=c["method"],case=name,requests=n,step=c["step"],
            main_tokens=c["tokens"],auxiliary_tokens=c["auxiliary_tokens"],event_s=c["gpu_event_s"],
            reasonable_pp=aligned["reasonable"],unique_pp=aligned["unique"],common_novel_pp=aligned["novel"],
            extended_library_outside_pp=m["historical"]["ALIGNN"]["union"]["novel"],reference_unknown_n=m["common_reference_unknown"],
            fine_tune_match_pp=m["own_train_match"],duplicates_pp=m["duplicate_pp"],E2_count=m["graph"]["e2_unique"],
            E2_parseable=m["graph"]["e2_parseable"],E3_count=m["graph"]["e3_unique"],geometry_mean=m["graph"]["geometry_mean"],
            geometry_n=m["graph"]["geometry_n"],ALIGNN_joint_pp=aligned["joint"],P0_joint_pp=p0["joint"],
            ALIGNN_hit_all_pp=aligned["hits"],P0_hit_all_pp=p0["hits"],ALIGNN_hit_scored_pp=aligned["valid_hit_pct"],
            P0_hit_scored_pp=p0["valid_hit_pct"],ALIGNN_coverage_pp=aligned["coverage"],P0_coverage_pp=p0["coverage"],
            ALIGNN_MAE=aligned["mae"],P0_MAE=p0["mae"],ALIGNN_mean=m["response"]["window_summary"]["-1.0"]["ALIGNN"]["mean"],
            P0_mean=m["response"]["window_summary"]["-1.0"]["P0"]["mean"],Ridge_mean=m["response"]["window_summary"]["-1.0"]["Ridge"]["mean"],
            ALIGNN_prediction_quantiles=json.dumps(q5(analysis,"ALIGNN")),P0_prediction_quantiles=json.dumps(q5(analysis,"P0")),
            inference_wall_s=g["wall_s"],decode_s=m["decode_s"],inference_cuda_s=sum(x["gpu_event_s"] for x in g["times"]),
            physical_forwards=sum(x["physical_steps"] for x in g["times"]),CPU_worker_s=m["cpu_worker_s"],gpu_card=c["card"],
            card_shared_lease_s=lease[c["card"]]["wall_s"],reasonable_unique_per_inference_gpu_h=good*3600/g["wall_s"],
            joint_per_inference_gpu_h=joint*3600/g["wall_s"],reasonable_unique_per_cpu_worker_h=good*3600/m["cpu_worker_s"] if m["cpu_worker_s"] else None,
            joint_per_cpu_worker_h=joint*3600/m["cpu_worker_s"] if m["cpu_worker_s"] else None,status_counts=json.dumps(m["status_counts"],sort_keys=True)))
    result={}
    paired_arrays={}
    with np.load(root/"analysis/boot_tapes.npz",allow_pickle=False) as z:
        for kind in PROXIES:
            result[kind]={}
            for metric in METRICS:
                pp=[]; raw=[]
                cells=[]
                for seed in SEEDS:
                    k,b=(case_name(method,seed) for method in ("K2","MLE"))
                    kc,bc=(metrics[case]["metrics"][kind][metric] for case in (k,b))
                    delta=kc-bc
                    draws=z[f"{k}/{kind}/{metric}"]-z[f"{b}/{kind}/{metric}"]
                    assert draws.shape==(BOOT,)
                    pp.append(delta); raw.append(draws)
                    centered=draws-draws.mean()+delta
                    paired_arrays[f"{kind}/{metric}/{seed}/raw"]=draws
                    paired_arrays[f"{kind}/{metric}/{seed}/centered"]=centered
                    cells.append(dict(seed=seed,K2=kc,MLE=bc,delta=delta,relative_pct=rel(kc,bc),raw95=q95(draws),centered95=q95(centered)))
                overall=np.mean(raw,axis=0)
                r=seed_result(pp)
                result[kind][metric]=dict(r,per_seed=cells,raw_request95=q95(overall),centered_request95=q95(overall-overall.mean()+r["delta_pp"]),
                    MLE=float(np.mean([x["MLE"] for x in cells])),K2=float(np.mean([x["K2"] for x in cells])))
                paired_arrays[f"{kind}/{metric}/fixed_seeds_joint_boot"]=overall
    np.savez_compressed(root/"analysis/paired_deltas.npz",**paired_arrays)
    dump(root/"analysis/paired_results.json",result)
    report_phase(phase,rows,result)
    return rows,result

def q5(rows, proxy):
    a=[r[proxy] for r in rows if r["reasonable"] and r[proxy] is not None]
    return np.quantile(a,[0,.1,.5,.9,1]).tolist() if a else []

def report_phase(phase,rows,r):
    joint=r["ALIGNN"]["joint"]
    main=tab(("训练 Seed","MLE %","K2 %","K2−MLE pp","相对变化 %","配对批95% CI，pp"),
        ([x["seed"],num(x["MLE"]),num(x["K2"]),fmt(x["delta"]),num(x["relative_pct"]),ci(x["centered95"])] for x in joint["per_seed"]))
    aux=["reasonable_pp","unique_pp","common_novel_pp","extended_library_outside_pp","fine_tune_match_pp","duplicates_pp","E2_count","E3_count",
         "geometry_mean","P0_joint_pp","ALIGNN_hit_all_pp","P0_hit_all_pp","ALIGNN_coverage_pp","P0_coverage_pp","ALIGNN_MAE","P0_MAE"]
    labels=["合理%","合理唯一%","共同库外%","历史扩展库外%","已曝光微调结构匹配%","重复%","E2","E3","几何距离","P0联合%","ALIGNN命中%","P0命中%",
            "ALIGNN覆盖%","P0覆盖%","ALIGNN MAE","P0 MAE"]
    panel=tab(("实验臂","请求",*labels),([x["case"],x["requests"],*[num(x[k],4 if k in ("geometry_mean","ALIGNN_MAE","P0_MAE") else 2) for k in aux]] for x in rows))
    p0=r["P0"]["joint"]; nov=r["ALIGNN"]["novel"]
    write(f"equal_{SLUGS[phase]}_results",f"# {phase} · {TITLES[phase]}\n\n"+main+f"\n\n三 Seed 平均 {fmt(joint['delta_pp'])} pp，Seed 间 SD {joint['sd_pp']:.2f} pp，Seed 95% CI {ci(joint['seed95'])}。固定这三个训练模型的配对批区间 {ci(joint['centered_request95'])}，原始区间 {ci(joint['raw_request95'])}。\n\nP0 联合差 {fmt(p0['delta_pp'])} pp，Seed 区间 {ci(p0['seed95'])}。共同库外合理唯一差 {fmt(nov['delta_pp'])} pp，Seed 区间 {ci(nov['seed95'])}。\n\n"
        +panel+"\n\n上表比率分母为所有请求。MAE 限于合理且对应代理成功的结构。E2 和 E3 为类数，几何距离在 E3 代表上计算。原始分布的极值、10/50/90 分位数、条件命中率和失败分类见总表。\n\n"
        +f"[逐样本结构、匹配与代理](../{phase}/analysis/) · [配对结果](../{phase}/analysis/paired_results.json) · [4000 次配对原始重采样](../{phase}/analysis/paired_deltas.npz)。")

def summaries(cases, data, records):
    totals=[]
    for b,group in data.items():
        for m in ("MLE","K2"):
            a=[x for x in group if x["method"]==m]
            n=sum(x["requests"] for x in a)
            unit=sum(x["inference_wall_s"] for x in a)/3600
            totals.append([b,m,n,num(np.mean([x["unique_pp"] for x in a])),num(np.mean([x["common_novel_pp"] for x in a])),
                num(np.mean([x["P0_joint_pp"] for x in a])),num(np.mean([x["fine_tune_match_pp"] for x in a])),
                num(np.mean([x["geometry_mean"] for x in a]),4),num(sum(x["requests"]*x["unique_pp"]/100 for x in a)/unit,0),
                num(sum(x["requests"]*x["ALIGNN_joint_pp"]/100 for x in a)/unit,0)])
    resource=[]
    for b in data:
        for m in ("MLE","K2"):
            a=[x for x in records if x["budget"]==b and x["method"]==m]
            resource.append([b,m,sum(x["updates"] for x in a),sum(x["main_tokens"] for x in a),sum(x["auxiliary_tokens"] for x in a),
                num(sum(x["synchronized_update_wall_s"] for x in a)),num(sum(x["training_event_s"] for x in a)),
                num(sum(x["p83_inference_hold_s"] for x in a)/3600,5)])
    end=[]
    for b in data:
        root=OUT/b
        recon=read(root/"reconstruction/formal_receipt.json")
        ali=read(root/"evaluators/receipt_83.json")
        cal=read(root/"analysis/cpu_receipt.json")
        end.append([b,recon["n"],num(recon["wall_s"]),num(ali["wall_s"]),num(cal["statistics_wall_s"]),
                    num(sum(x["CPU_worker_s"] for x in data[b]))])
    return (tab(("预算","方法","请求","合理唯一%","共同库外%","P0联合%","已曝光微调匹配%","几何距离","合理唯一/GPU推理h","联合/GPU推理h"),totals)
        +"\n\n"+tab(("预算","方法","Updates 合计","主 Token","辅助 Token","历史同步更新墙钟 s","历史事件 s","P83 单臂持卡 GPU·h"),resource)
        +"\n\n"+tab(("预算","重构回执","重构进程墙钟 s","ALIGNN进程墙钟 s","匹配及统计墙钟 s","CPU worker 累计 s"),end))

def mechanism(records):
    sources={
        "P45":"P45_advanced_sequence_architecture/reports/P45_decision.md",
        "P46":"P46_mtp_k2_replication/reports/P46_decision.md",
        "P47":"P47_constraint_aware_mtp/reports/P47_decision.md",
        "P48":"P48_mtp_auxiliary_task_optimization/reports/P48_decision.md",
        "P49":"P49_sequential_mtp/reports/P49_decision.md",
        "P50":"P50_mtp_future_supervision_research/reports/P50_final_decision.md",
        "P51":"P51_mtp_forensic_audit/reports/P51_decision.md",
        "P52":"P52_top_fp32_precision/reports/P52_decision.md",
        "P53":"P53_periodic_graph_relation_prediction/reports/P53_decision.md",
        "P54":"P54_incremental_periodic_relation/reports/P54_decision.md",
        "P55":"P55_constraint_triggered_mtp/reports/P55_decision.md",
        "P56":"P56_innovation_discovery/reports/P56_decision.md",
        "P57-A":"P57_grammar_addressed_ssm_memory/reports/P57A_decision.md",
        "P57-B":"P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md",
        "P58":"P58_adaptive_compute_allocation/reports/P58_decision.md",
        "P59":"P59_flowllm_crystalflow_adaptation/reports/P59_decision.md",
        "P60":"P60_structure_aware_discrete_diffusion/reports/P60_decision.md",
        "P61":"P61C_structure_constrained_joint_denoising/reports/P61C_decision.md",
        "P62":"P62_serialization_marginal_likelihood/reports/P62_final_decision.md",
        "P63":"P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md",
    }
    lines=[]
    hashes={}
    for cohort,f in sources.items():
        p=EXP/f
        hashes[cohort]=sha(p)
        s=[l for l in p.read_text().splitlines() if l.strip()]
        statement=next((l for l in s if l.startswith("**")),s[0])
        lines.append([f"[{cohort}](../../{f})",statement.replace("|","／")[:300]])
    dump(OUT/"manifests/historical_sources.json",dict(sources=sources,sha256=hashes))
    p81_path=EXP/"P81_supervised_data_scaling/reports/P81_learning_curves.csv"
    with p81_path.open() as f:
        growth=[x for x in csv.DictReader(f) if x["data_n"]=="20000" and x["step"]=="2000"]
    p81_table=tab(("P81 实验臂","训练方法","固定步","验证 NLL","开发 ALIGNN 联合率%"),
        ([q["arm"],q["method"],q["step"],q["valid_nll"],q["dev_alignn_joint_pp"]] for q in growth))
    p82_post=[x for x in records if x["budget"]=="B1"]
    p82_table=tab(("P82 预算快照","更新步","验证 NLL"),
        ([x["case"],x["updates"],num(x["valid_nll"],4)] for x in p82_post))
    write("k2_mechanism_analysis","# MECHANISM UNRESOLVED\n\n"+tab(
        ("预算","实验臂","末 50 更新主 NLL","末 50 更新 H2 NLL","主 Token","H2 Token"),
        ([x["budget"],x["case"],num(x["rolling50_main_nll"],4),num(x["rolling50_aux_nll"],4),x["main_tokens"],x["auxiliary_tokens"]] for x in records))
        +"\n\n"+p81_table+"\n\n"+p82_table+"\n\nNLL 按相应真实监督 Token 加权。只有 B1/B2 同一 Seed 的训练前缀曝光量匹配。B3 比较实际训练时钟，K2 辅助算量会改变可以完成的更新数。验证集 NLL 见 P82 记录，其中等 Token 和等时点缺逐位置验证 NLL。联合产出使用生成后的结构去重与属性代理，NLL 只描述训练拟合。\n\n"
        +"P82 的辅助头预测 t+2，较远预测距离不在该训练合同内。P55 的已存 H2 拆分比较了角色、压力、EOS 阶段。H2 −NLL 与 H1 收益的 Spearman 仅 0.0020、0.0161、0.0121，控制混淆后的 H2 关联及高压额外项区间跨零。P55 已否决把这批相关性作为固定位置辅助加权的依据。P82 日志未按位置保存 H2 损失，无法把 P83 生成差归因于某位置或预测距离。亮点可能来自额外辅助目标或正则化，两者在设计中没有拆开。\n\n"
        +"[P55 H2 逐层诊断](../../P55_constraint_triggered_mtp/reports/P55_h2_auxiliary_analysis.md) · [P81 学习曲线](../../P81_supervised_data_scaling/reports/P81_learning_curves.csv) · [P82 损失和持卡](../../P82_large_scale_conditional_control_replication/reports/P82_training_and_checkpoint_selection.md)。\n\n"
        +tab(("阶段","已存裁决或首项结论"),lines))

def final_decision(results,data,ledger):
    rule=AUTH["decision"]
    r=results["B3"]
    a,p,nov=r["ALIGNN"]["joint"],r["P0"]["joint"],r["ALIGNN"]["novel"]
    seed_direction=sum(x["delta"]>0 for x in a["per_seed"])
    reversed_seed=min(x["delta"] for x in a["per_seed"])<rule["negative_seed_pp"]
    guard=nov["delta_pp"]>=rule["nominal_novelty_floor_pp"] and nov["seed95"][1]>=0
    p0_consistent=p["seed95"][1]>=0
    strongest=a["delta_pp"]>=rule["go_delta_pp"] and a["seed95"][0]>0 and a["centered_request95"][0]>0
    conditional=a["delta_pp"]>0 and seed_direction>=2 and not reversed_seed and guard and p0_consistent         and (a["seed95"][0]<=0 or a["centered_request95"][0]<=0)
    # No auxiliary-only matched-control arm can identify a specific effect of the second lookahead.
    outcome="CONDITIONAL GO" if conditional else "STOP"
    if strongest and seed_direction>=2 and not reversed_seed and guard and p0_consistent:
        outcome="CONDITIONAL GO"
    reason=("先做同计算、同主 Token 的辅助正则对照设计，隔离真实 t+2 监督的增量。当前只允许诊断设计，训练未放行。"
            if outcome=="CONDITIONAL GO" else "停止以 K2 为第二创新点继续叠加模块。把标准 K2 保留为成熟训练基线。")
    stat=[]
    for b in PHASES:
        if b not in results:
            stat.append([b,"NOT RUN","—","—","—"])
            continue
        j=results[b]["ALIGNN"]["joint"]
        stat.append([b,fmt(j["delta_pp"]),ci(j["seed95"]),ci(j["centered_request95"]),", ".join(fmt(x["delta"]) for x in j["per_seed"])])
    gpuh=sum(q["wall_s"] for q in ledger)/3600
    lines=[f"# {outcome} · P83 K2 等预算独立复核", "",
       f"{sum(x['requests'] for rows in data.values() for x in rows)} 条全新生成请求。主终点 B3 的 K2−MLE 差为 {fmt(a['delta_pp'])} pp，训练 Seed 级 95% CI {ci(a['seed95'])}。历史三个训练 Seed 原样复用，推断针对全新的生成请求。", "",
       tab(("预算","ALIGNN联合差 pp","训练 Seed 95% CI","固定 Seed 配对批 95% CI","821／822／823差 pp"),stat),"",
       f"等时 P0 差 {fmt(p['delta_pp'])} pp，训练 Seed 区间 {ci(p['seed95'])}。等时共同库外合理唯一差 {fmt(nov['delta_pp'])} pp，训练 Seed 区间 {ci(nov['seed95'])}。P0 明确反向={not p0_consistent}，正向 Seed={seed_direction}/3，明显反向 Seed={reversed_seed}，共同库外护栏={guard}。", "",
       "三个预算分别控制更新、主 Token 或同步 CUDA 更新时钟。P83 使用同一个生成时的主头，H2 不参与解码。生成差异可能受到优化阶段和辅助训练的共同影响。训练日志未验证独立的 t+2 机制。历史 P55 在控制混淆后未支持为约束触发位置加权。", "",
       f"{reason} 目前不能把标准 K2 写成第二创新点。P82 的 INCONCLUSIVE 和历史判定保留。形成能结论限于冻结 ALIGNN 与 P0 代理。", "",
       "B1 初次 CPU 统计缺少匹配锁目录，恢复时复用现成的 1,800 个生成、重构和评分记录。单样本重构看门狗按冻结协议记录并计入原分母。", "",
       f"累计实际持卡 {gpuh:.5f} GPU·h（上限 1.5）。全部阶段从现有权重出发。历史资源与本轮推理解码分计。", "",
       "[三种预算逐 Seed 与全部指标](P83_experiment_summary.csv) · [训练和推理资源](P83_training_efficiency_analysis.md) · [机制复核](P83_k2_mechanism_analysis.md)。"]
    def interprets(b):
        if b not in results:
            return "NOT RUN"
        x=results[b]["ALIGNN"]["joint"]
        judgement=("区间支持正向" if x["seed95"][0]>0 else "训练 Seed 区间跨零" if x["seed95"][1]>=0 else "区间支持负向")
        return f"{fmt(x['delta_pp'])} pp，{judgement}"
    differences=[]
    for b,rows in data.items():
        def mean(method,key):
            return float(np.mean([x[key] for x in rows if x["method"]==method]))
        def rate(method):
            rr=[x for x in rows if x["method"]==method]
            return sum(x["requests"]*x["unique_pp"]/100 for x in rr)*3600/sum(x["inference_wall_s"] for x in rr)
        differences.append(f"{b} 匹配率差 {fmt(mean('K2','fine_tune_match_pp')-mean('MLE','fine_tune_match_pp'))} pp，"
                           f"每推理 GPU 小时合理唯一数 MLE {rate('MLE'):.0f}、K2 {rate('K2'):.0f}")
    auxiliary=read(OUT/"manifests/training_budget_deltas.json")
    costs=", ".join(f"{seed}: {fmt(v['delta_event_s'])} 秒（{fmt(v['event_pct'])}%）" for seed,v in auxiliary["B1"].items())
    tokens=", ".join(f"{seed}: {v['delta_main_tokens']:+d}" for seed,v in auxiliary["B3"].items())
    answers=[
        f"全新请求的主窗口结果 B1 {interprets('B1')}。B2 {interprets('B2')}。B3 {interprets('B3')}。P82 的 +8.73 pp 使用开发集选步，与本轮固定步数比较不同。P82 的 Frozen+C2 与 Frozen T1.08 各为 40.2%，仅作历史参考。",
        f"相同更新次数。{interprets('B1')}。",
        f"相同主 Token。{interprets('B2')}。",
        f"相同更新时钟。{interprets('B3')}。",
        f"主比较逐 Seed 差为 {', '.join(fmt(x['delta']) for x in a['per_seed'])} pp，正向 {seed_direction}/3。三套预算分别见上表。",
        f"等时共同库外合理唯一差 {fmt(nov['delta_pp'])} pp。本轮结构护栏 {'通过' if guard else '失败'}。",
        "已曝光训练结构匹配查看实际训练 tape。"+"。".join(differences)+"。",
        "部署推理吞吐见第 7 项与资源账本。CPU 重构和匹配不计入 GPU 推理吞吐。",
        f"固定 2000 更新的 K2 额外事件时钟为 {costs}。等时 K2−MLE 主 Token 差 {tokens}。计时包含整个训练更新，未隔离辅助头内核。",
        "本设计可分别观察额外曝光和时钟的影响。效应不能单独归因于辅助算量。相同主 Token 下 K2 仍有额外 H2 目标计算。",
        "P82 保存 t+2 辅助训练损失。距离之间的边际贡献未辨识。",
        "P55 无法在控制角色与难度后确认约束触发位置的独立收益，因此无需复试按触发位置加权。",
        "缺同预算普通辅助正则对照，无法分离两种解释。",
        f"第二创新点基础准入为 {outcome}。",
        reason,
        "下一阶段算法训练未放行。",
    ]
    lines.extend(["","## 协议十六问","",*(f"{i}. {x}" for i,x in enumerate(answers,1))])
    write("final_decision","\n".join(lines))
    write("next_algorithm_recommendation",f"# {outcome} · 后续算法准入\n\n{reason}\n\n"+tab(
        ("方向","证据","决定"),[
        ("自适应预测距离","当前仅有 H2 辅助距离记录","不启动"),
        ("阶段感知 MTP","P55 的专项因果与调整后交互缺证据","不启动"),
        ("预算约束 MTP","等时、等主 Token 与等更新结果各自列示","不启动"),
        ("梯度优化","缺乏新数据的梯度冲突和独立生成增量证据","不启动"),
        ("数据规模自适应监督","P83 固定 D20000","不启动"),
        ("普通正则与真实 t+2 区分","现有配对无法分离这两种解释","仅设计" if outcome=="CONDITIONAL GO" else "归档")])+
        "\n\n[历史约束归因](../../P55_constraint_triggered_mtp/reports/P55_decision.md) · [本轮裁决](P83_final_decision.md)。")
    dump(OUT/"manifests/decision.json",dict(outcome=outcome,mechanism="UNRESOLVED",training_released=False,
        equal_time_primary=a,positive_seeds=seed_direction,obvious_reversal=reversed_seed,novelty_guard_passed=guard,
        p0_opposite_interval=not p0_consistent,gpu_hours=gpuh,next=reason))
    return outcome

def main():
    start=datetime.datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    conf=read(OUT/"configs/compute_lock.json")
    all_cases=read(OUT/"manifests/checkpoints.json")
    identity=read(OUT/"manifests/identity_audit.json")
    ledger=read(OUT/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in ledger)
    usage=sum(q["wall_s"] for q in ledger)
    assert usage<=AUTH["max_gpu_seconds"]
    write("checkpoint_audit","# 检查点和训练预算核对\n\n"
        +f"已重算 {len(identity['files'])} 个运行相关封存件及共同初始化 SHA。全部匹配 P82 封存。训练 Seed 821、822、823 分别从 D20000 配对 tape 恢复。固定词表 {len(identity['tokenizer'])}，窗口 {identity['span']}。共同初始化 SHA 为 `{identity['initialization']['sha256']}`。\n\n"
        +tab(("预算","模型","Optimizer Updates","主 Token","辅助 Token","CUDA事件秒","SHA256"),
             ([b,name,c["step"],c["tokens"],c["auxiliary_tokens"],num(c["gpu_event_s"],6),c["sha256"]] for b in PHASES for name,c in all_cases[b].items()))
        +"\n\n推理逐模型以 weights_only CPU strict load 恢复原生模型身份。B1/B2 的同 Seed 两方法数据顺序与累积主 Token 相同。B3 对照更新日志核实首次跨 60 秒的位置。\n\n"
        +"[输入哈希与词表](../manifests/identity_audit.json) · [预算快照映射](../manifests/checkpoints.json)。")
    paired={}
    data={}
    for phase in PHASES:
        if phase in conf["phases"]:
            data[phase],paired[phase]=measure(phase,all_cases[phase])
        else:
            write(f"equal_{SLUGS[phase]}_results",f"# {phase} · NOT RUN\n\n按测速预算优先级省略。")
    records=history(all_cases,ledger)
    mechanism(records)
    to_csv(REPORT/"P83_experiment_summary.csv",[x for g in data.values() for x in g])
    decision=final_decision(paired,data,ledger)
    summary=summaries(all_cases,data,records)
    resources=tab(("GPU","用途","北京时间开始","持卡秒","退出状态","开始利用率%"),
        ([q["card"],q["work"][-1],datetime.datetime.fromtimestamp(q["wall_start"],ZoneInfo("Asia/Shanghai")).isoformat(),
          num(q["wall_s"],3),q["status"],q["preflight_utilization_percent"]] for q in ledger))
    write("resource_receipt","# 实际计算账本\n\n"+resources+f"\n\n预算上限 {AUTH['max_gpu_seconds']} 秒，累计 {usage:.3f} 秒 ({usage/3600:.5f} GPU·h)。\n\n"
        +summary+"\n\n[原始 GPU 账本](../logs/gpu_budget.json) · [CPU 阶段回执与匹配报告](P83_experiment_summary.csv)。")
    mine={q["pid"] for q in (json.loads(v) for v in (OUT/"logs/gpu_observations.jsonl").read_text().splitlines()) if "pid" in q}
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits"],text=True,timeout=8)
    running={int(line.split(",")[1].strip()) for line in apps.splitlines() if line.count(",")==2}
    assert not mine & running
    dump(OUT/"manifests/resource_release.json",dict(time=start,ours=sorted(mine),ours_remaining=sorted(mine&running),
        relevant_processes=[line for line in apps.splitlines() if any(uuid in line for uuid in AUTH["cards"].values())]))
    (OUT/"README.md").write_text(f"# P83 · {decision}\n\n每种训练预算的每个方法及 Seed 使用 {conf['n']} 条冻结新请求。累计 {usage/3600:.5f} GPU·h。\n\n"
        +"[最终裁决](reports/P83_final_decision.md) · [预注册协议](reports/P83_protocol.md) · [资源账本](reports/P83_resource_receipt.md) · [逐臂总表](reports/P83_experiment_summary.csv)。\n")
    # Live control files are intentionally excluded from the final artifact seal.
    skip={"SHA256SUMS","logs/background.log","logs/gpu_budget.lock","runtime/background_status.txt","runtime/driver.lock","runtime/background.pid"}
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and not str(p.relative_to(OUT)).startswith("runtime/")
                 and str(p.relative_to(OUT)) not in skip)
    print(decision,usage,len(paths),flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        checksum=list(executor.map(sha,paths))
    (OUT/"SHA256SUMS").write_text("".join(f"{v}  {p.relative_to(OUT)}\n" for p,v in zip(paths,checksum,strict=True)))
if __name__=="__main__":
    main()
