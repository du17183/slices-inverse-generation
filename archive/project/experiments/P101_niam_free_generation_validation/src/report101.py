"""Generate an auditable summary from all fifteen frozen cells."""
from collections import Counter,defaultdict
import csv
from functools import lru_cache
import math
import time

import numpy as np
from scipy.stats import t as student

from common101 import *

DISPLAY = {"PRA":"Original PRA", "NIAM_Control":"Parameter-Matched Control"}
PRIMARY = ("reasonable_unique_pp","common_novel_unique_pp")
BOOT = {"reasonable_unique_pp":"ALIGNN_unique","common_novel_unique_pp":"ALIGNN_novel",
        "ALIGNN_joint_pp":"ALIGNN_joint","P0_joint_pp":"P0_joint","BOTH_joint_pp":"BOTH_joint",
        "reasonable_pp":"ALIGNN_reasonable"}


def name(key):
    return DISPLAY.get(key,key)


def csvrows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def interval(a):
    mu=float(np.mean(a))
    sd=float(np.std(a,ddof=1))
    half=float(student.ppf(.975,len(a)-1))*sd/math.sqrt(len(a))
    return dict(mean=mu,sd=sd,CI95_lo=mu-half,CI95_hi=mu+half)


def med(a):
    return float(np.median(a)) if len(a) else None


def avg(a):
    return float(np.mean(a)) if len(a) else None


def fmt(a, d=2):
    return f"{a:.{d}f}" if a is not None else "—"


def get(x, p, m):
    return x["measures"][p]["points"][m]


def pct(a,n=N):
    return 100*a/n if n else None


def summary():
    all_cells, costs, failures, requests, div = {}, [], [], [], []
    totals=defaultdict(float)
    for seed in SEEDS:
        for arm in ARMS:
            k=key(seed,arm)
            d=read(T/"analysis"/f"{k}.json")
            tape=read(T/"analysis"/f"{k}_requests.json")
            assert len(tape)==N and [r["index"] for r in tape]==list(range(N))
            count=d["counts"]
            all_graphs=read(M/"native_E2"/f"{k}.json")
            assert all_graphs["n_native"]==count["native"]
            stat=dict(seed=seed,arm=arm,n=N,native_pp=pct(count["native"]),reasonable_pp=pct(count["reasonable"]),
                      cif_pp=pct(sum(r["cif_written"] for r in tape)),reasonable_unique_pp=get(d,"ALIGNN","unique"),
                      common_novel_unique_pp=get(d,"ALIGNN","novel"),expanded_novel_unique_pp=d["measures"]["ALIGNN"]["expanded_novel"],
                      E2_coverage=count["E2"],E3_coverage=count["E3"],compositions=count["unique_compositions"],E2_unresolved=count["e2_unknown"],
                      E2_native_coverage=all_graphs["groups"],E2_native_unresolved=all_graphs["unresolved"],
                      E3_pair_unresolved_requests=sum(bool(r.get("pair_unknown")) for r in tape),
                      common_reference_unresolved=sum(r["unique"] and "common" in r["ref_unknown"] for r in tape),
                      expanded_reference_unresolved=sum(r["unique"] and "union" in r["ref_unknown"] for r in tape),
                      ALIGNN_joint_pp=get(d,"ALIGNN","joint"),P0_joint_pp=get(d,"P0","joint"),BOTH_joint_pp=get(d,"BOTH","joint"),
                      disconnect_pp=pct(sum((r["graph_components"] or 0)>1 for r in tape)),
                      native_status_unknown_pp=pct(count["native_unknown"]),
                      full_node_coverage_pp=pct(sum(r["n_nodes"]>0 and r["n_covered"]==r["n_nodes"] for r in tape)),
                      mean_nodes=avg([r["n_nodes"] for r in tape]),mean_tokens=avg([r["tokens"] for r in tape]),
                      valid_completion_pp=pct(sum(r["normal_readout"] and r["eos_prefix_legal"] for r in tape)),
                      dead_prefix_pp=pct(sum(r["dead_step"] is not None for r in tape)),
                      unaddressable_node_pp=pct(sum(r["first_unaddressable_node"] for r in tape)),
                      duplicate_pp=pct(count["reasonable"]-count["E3"]),
                      parameterized_family_pp=pct(count["status"].get("PARAMETERIZED_FAMILY",0)),
                      underdetermined_pp=pct(count["status"].get("UNDERDETERMINED",0)),
                      geometry_diversity=d["counts"]["geometry_diversity"],
                      E3_repeat_among_reasonable_pp=pct(count["reasonable"]-count["E3"],count["reasonable"]),
                      ALIGNN_hit_pp=get(d,"ALIGNN","hits"),P0_hit_pp=get(d,"P0","hits"),BOTH_hit_pp=get(d,"BOTH","hits"),
                      ALIGNN_hit_given_reasonable_pp=100*d["measures"]["ALIGNN"]["hit_given_reasonable"],
                      P0_hit_given_reasonable_pp=100*d["measures"]["P0"]["hit_given_reasonable"],
                      BOTH_hit_given_reasonable_pp=100*d["measures"]["BOTH"]["hit_given_reasonable"])
            patterns=d["disagreement"]["hit_pattern"]
            stat["proxy_disagreement_pp_among_both_measured"]=pct(patterns.get("(True, False)",0)+patterns.get("(False, True)",0),d["disagreement"]["n"])
            for p in ("ALIGNN","P0"):
                stat[p+"_MAE_eV_atom"]=d["measures"][p].get("mae")
                stat[p+"_prediction_count"]=d["measures"][p]["n_measured"]
            all_cells[seed,arm]=stat
            diagnostics=Counter((r["status"],r["reason"]) for r in tape)
            statuses=("UNIQUE_CIF","PARAMETERIZED_FAMILY","UNDERDETERMINED","INVALID_STRUCTURE","NUMERIC_FAILURE",
                      "OPTIMIZATION_FAILURE","CELL_COLLAPSE","GEOMETRY_REJECTED","TIMEOUT")
            report={s:count["status"].get(s,0) for s in statuses}
            assert sum(report.values())==N,(k,count)
            for (s,reason),n in diagnostics.items():
                failures.append(dict(seed=seed,arm=arm,status=s,reason=reason,count=n,denominator=N,percent=pct(n)))
            stat.update(report)
            records=read(M/"prefix"/f"{k}.json")
            assert [r["sample_id"] for r in records]==[r["sample_id"] for r in tape]
            stat["invalid_reference_tokens"]=sum(q["invalid_references"] for q in records)
            stat["reference_tokens"]=sum(q["endpoint_emissions"] for q in records)
            for r in tape:
                r.update(records[r["index"]])
                r["edges_formula"]=r["edges"] if r["normal_readout"] else None
                requests.append(r)
            div.append(dict(seed=seed,arm=arm,
                all_node_counts=Counter(r["n_nodes"] for r in tape),reasonable_node_counts=count["nodes"],
                edges=Counter(r["edges_formula"] for r in tape if r["edges_formula"] is not None),
                composition_counts=Counter(r["formula"] for r in tape if r["reasonable"]),
                geometry_pair_mean=d["counts"]["geometry_diversity"],geometry_profile_summary=read(M/"nearest"/f"{k}.json"),
                E2=count["E2"],E3=count["E3"],duplicates=count["reasonable"]-count["E3"]))
            generation=read(paths("formal",k)/"done.json")
            model=read(paths("formal",k)/"model.json")
            times=generation["times"]
            ls=np.repeat([q["held_segment_s"] for q in times],BATCH)
            wall=generation["wall_s"]
            effort=wall+count["reconstruction_s"]+sum(count["proxy_s"].values())+d["struct_match_wall_s"]
            added=read(M/"cases.json")[k]["added_parameters"]
            costs.append(dict(seed=seed,arm=arm,card=generation["card"],active_parameters=model["parameter_count"],
                added_parameters_vs_own_base=added,pointer_memory_bytes=max(q["additional_cache_bytes"] for q in times),
                kv_bytes=max(q["kv_bytes"] for q in times),load_seconds=model["load_s"],n=N,
                batch_latency_mean_s=float(ls.mean()),batch_latency_p50_s=float(np.quantile(ls,.5)),
                batch_latency_p95_s=float(np.quantile(ls,.95)),amortized_per_request_mean_ms=1000*float(ls.mean()/BATCH),
                amortized_p50_ms=1000*float(np.quantile(ls,.5)/BATCH),amortized_p95_ms=1000*float(np.quantile(ls,.95)/BATCH),
                gpu_sum_events_s=sum(q["gpu_event_s"] for q in times),gpu_cell_wall_s=wall,gpu_cell_h=wall/3600,
                gpu_allocated_bytes=generation["peak_allocated_bytes"],gpu_reserved_bytes=generation["peak_reserved_bytes"],
                cpu_reconstruction_request_wall_sum_s=count["reconstruction_s"],cpu_alignment_request_wall_sum_s=count["proxy_s"]["ALIGNN"],
                cpu_p0_request_wall_sum_s=count["proxy_s"]["P0"],cpu_match_wall_s=d["struct_match_wall_s"],
                equivalent_serial_effort_s=effort,
                reasonable_unique_per_GPU_minute=count["E3"]*60/wall,strict_novel_per_GPU_minute=d["measures"]["ALIGNN"]["n_novel_classes"]*60/wall,
                reasonable_unique_per_serial_equivalent_minute=count["E3"]*60/effort,
                novel_per_serial_equivalent_minute=d["measures"]["ALIGNN"]["n_novel_classes"]*60/effort))
    assert len(requests)==15*N and len({r["sample_id"] for r in requests})==15*N
    emit(R/"P101_per_seed_results.csv",all_cells.values())
    emit(R/"P101_per_request_results.csv",requests)
    emit(R/"P101_compute_summary.csv",costs)
    emit(R/"P101_failure_attribution.csv",failures)
    dump(M/"diversity_details.json",div)
    ordered=[r for r in all_cells.values()]
    aggregation=[]
    keys=[k for k,v in ordered[0].items() if isinstance(v,(int,float)) and k not in {"seed","n"}]
    for arm in ARMS:
        for field in keys:
            vals=[all_cells[s,arm][field] for s in SEEDS]
            if any(v is None for v in vals):
                continue
            aggregation.append(dict(arm=arm,metric=field,seed9301=vals[0],seed9302=vals[1],seed9303=vals[2],**interval(vals)))
    emit(R/"P101_experiment_summary.csv",aggregation)
    deltas=[]
    for ref in ("B0","NIAM_Control","PRA","K2"):
        for metric in keys:
            ours=[all_cells[s,"NIAM"][metric] for s in SEEDS]
            theirs=[all_cells[s,ref][metric] for s in SEEDS]
            if any(v is None for v in ours+theirs):
                continue
            d=np.asarray(ours)-np.asarray(theirs)
            p={}
            if metric in BOOT:
                a=np.asarray([sample(s,"NIAM",metric)-sample(s,ref,metric) for s in SEEDS])
                rr=a-a.mean(axis=1)[:,None]+d[:,None]
                lo,hi=np.quantile(rr.mean(0),[.025,.975])
                p=dict(paired_batch95_lo=float(lo),paired_batch95_hi=float(hi),reps=4000)
            deltas.append(dict(ref=ref,metric=metric,seed9301=d[0],seed9302=d[1],seed9303=d[2],
                positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum()),
                relative_pct=float(d.mean()/np.mean(theirs)*100) if np.mean(theirs) else None,**interval(d),**p))
    emit(R/"P101_paired_differences.csv",deltas)
    compare={(r["ref"],r["metric"]):r for r in deltas}
    return all_cells,aggregation,compare,costs,requests


@lru_cache(maxsize=60)
def sample(seed,arm,metric):
    with np.load(T/"analysis"/f"{key(seed,arm)}_bootstrap.npz",allow_pickle=False) as archive:
        return archive[BOOT[metric]]


def cell_table(cells,fields):
    head=["训练 Seed","方法"]+list(fields.values())
    lines=["| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|"]
    for (s,a),r in cells.items():
        lines.append("| "+" | ".join([str(s),name(a),*[fmt(r[f]) for f in fields]])+" |")
    return "\n".join(lines)


def paired_table(cors,fields):
    lines=["| NIAM 对照 | 指标 | 9301 | 9302 | 9303 | 平均差 ± SD | Seed 95% CI |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for comp in ("B0","NIAM_Control","PRA","K2"):
        for key,label in fields.items():
            d=cors[comp,key]
            lines.append(f"| {name(comp)} | {label} | {d['seed9301']:+.2f} | {d['seed9302']:+.2f} | {d['seed9303']:+.2f} |"
                         f" {d['mean']:+.2f} ± {d['sd']:.2f} | [{d['CI95_lo']:+.2f}, {d['CI95_hi']:+.2f}] |")
    return "\n".join(lines)


def write(stem, title, text):
    (R/f"P101_{stem}.md").write_text(f"# {title}\n\n{text.strip()}\n")


def mechanism(cells,compare):
    file=P[100]/"reports/P100_node_identity_results.csv"
    raw=csvrows(file)
    raw.extend(r for r in csvrows(P[100]/"reports/P100_reference_query_results.csv") if r["readout"]=="fused")
    comparison=csvrows(P[100]/"reports/P100_seed_level_results.csv")
    selected=[]
    pairs=csvrows(P[100]/"manifests/first_second_reference_consistency.csv")
    for row in raw:
        if row["arm"]=="PRA" and row["variant"] in ("Original","B0","NIAM","NIAM_Control") and row["readout"] in ("pointer","fused"):
            selected.append(row)
    emit(R/"P101_P100_mechanism_references.csv",selected)
    emit(R/"P101_P100_repeat_identity.csv",[r for r in pairs if r["arm"]=="PRA" and r["variant"] in ("Original","B0","NIAM","NIAM_Control")])
    lines=["| 方法 | 裸指针身份 Top-1 | 裸指针 Top-3 | 同元素竞争 Top-1 | 同节点重复两次均正确 | 融合端点 Top-1 | 裸指针熵 | 合理唯一率 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("Original","B0","NIAM","NIAM_Control"):
        def rmean(readout,f,stratum="ALL"):
            vals=[float(r[f]) for r in selected if r["variant"]==a and r["readout"]==readout and r["stratum"]==stratum]
            assert len(vals)==3
            return avg(vals)
        actual="PRA" if a=="Original" else a
        repeated=avg([float(r["both_correct"]) for r in pairs if r["arm"]=="PRA" and r["variant"]==a])
        lines.append(f"| {name(actual)} | {100*rmean('pointer','top1'):.3f}% | {100*rmean('pointer','top3'):.3f}% | "
                     f"{100*rmean('pointer','top1','same_element_competitors'):.3f}% | {100*repeated:.3f}% | {100*rmean('fused','top1'):.3f}% | "
                     f"{rmean('pointer','entropy'):.4f} | {avg([cells[s,actual]['reasonable_unique_pp'] for s in SEEDS]):.2f}% |")
    p100d=[r for r in comparison if r["variant"]=="NIAM" and r["comparator"] in ("B0","NIAM_Control")
           and r["readout"] in ("pointer","fused") and r["metric"] in ("top1","nll")]
    lines.extend(["","| P100 对照 | 读出 | 指标 | 三 Seed 平均差 | 95% CI |","|---|---|---|---:|---:|"])
    for row in p100d:
        factor=100 if row["metric"]=="top1" else 1
        vals=[float(row[k])*factor for k in ("mean","CI95_lo","CI95_hi")]
        lines.append(f"| {row['comparator']} | {row['readout']} | {row['metric']} | {vals[0]:+.5f} | [{vals[1]:+.5f}, {vals[2]:+.5f}] |")
    attribution=paired_table(compare,{"native_pp":"原生图通过率 pp","disconnect_pp":"已识别多分量 pp",
                                      "full_node_coverage_pp":"节点闭合覆盖 pp","mean_nodes":"节点/请求",
                                      "mean_tokens":"Token/请求","reasonable_unique_pp":"合理唯一 pp"})
    write("mechanism_to_generation_analysis","P101 机制到自由生成", 
        "\n".join(lines)+"\n\n身份 Top-1 以真实被引用节点为标签，等价于裸指针节点读出 Top-1。真实标签来自 P100 独立的 200 个结构，"
        "每 Seed 16,042 条前缀，融合准确率限可见合法端点。候选节点数 1–7、8–13、14–20 三组分别为 4,068、5,322、6,652 条前缀。"
        "辅助 CSV 保存引用距离、候选节点数、角色、重复引用、同元素竞争及合法支持分层。"
        "自由生成没有给定唯一正确的后续端点，图构建成功和非法引用率单独统计。P101 的模型生成 C2 均已固定，合法端点约束本身会压低非法引用。"
        "自由序列内的阶段差是描述性的，无法从关联中识别哪类边或序列变化造成 CIF 差异。\n\n"+attribution+
        "\n\n[冻结 P100 裸指针指标](../../P100_node_identity_reference_query/reports/P100_node_identity_results.csv) · "
        "[冻结 P100 融合指标](../../P100_node_identity_reference_query/reports/P100_reference_query_results.csv) · "
        "[概率流审计](../../P100_node_identity_reference_query/reports/P100_c2_probability_flow_audit.md) · "
        "[冒烟前缀的概率明细](../manifests/smoke_probability_trace.json) · [全量采样 Token 和 C2 掩码回放](../manifests/prefix_audit_done.json)")


def finish(cells,agg,contrast,cost,req):
    summary={(d["arm"],d["metric"]):d for d in agg}
    rows=read(M/"cases.json")
    maxpar=max(read(paths("smoke",k)/"model.json")["checks"]["logit_parity_maxabs"] for k in rows)
    auth=read(M/"formal_resources.json")
    smoke=read(M/"smoke_resources.json")
    reasonable={r:contrast[r,PRIMARY[0]] for r in ("B0","NIAM_Control","PRA","K2")}
    novel={r:contrast[r,PRIMARY[1]] for r in ("B0","NIAM_Control","PRA","K2")}
    ci=lambda d:f"[{d['CI95_lo']:+.2f}, {d['CI95_hi']:+.2f}]"
    delta=lambda d:f"{d['mean']:+.2f} pp，95% CI {ci(d)}"
    cost_table=["| 方法 | 各 Seed 活跃参数范围 | 新增 | 均值/P50/P95 批延时 (s) | 均值/P50/P95 摊销 (ms/请求) | 生成持卡 GPU·h | 合理唯一/GPU 分钟 | 共同库外/GPU 分钟 | 合理唯一/串行折算分钟 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    aggregate_cost={}
    for arm in ARMS:
        qq=[q for q in cost if q["arm"]==arm]
        ys=sum(cells[s,arm][PRIMARY[0]]*N/100 for s in SEEDS)
        ny=sum(cells[s,arm][PRIMARY[1]]*N/100 for s in SEEDS)
        dur=sum(q["gpu_cell_wall_s"] for q in qq)
        effort=sum(q["equivalent_serial_effort_s"] for q in qq)
        ls=[t["held_segment_s"] for s in SEEDS for t in read(paths("formal",key(s,arm))/"done.json")["times"]]
        mean=avg(ls)
        p50=float(np.quantile(ls,.5))
        p95=float(np.quantile(ls,.95))
        aggregate_cost[arm]=dict(batch_mean=mean,batch_p95=p95,gpu_minutes=dur/60,
                                unique_per_gpu_min=ys*60/dur,novel_per_gpu_min=ny*60/dur)
        lo,hi=min(q["active_parameters"] for q in qq),max(q["active_parameters"] for q in qq)
        cost_table.append(f"| {name(arm)} | {lo:,}–{hi:,} | {qq[0]['added_parameters_vs_own_base']:,} |"
                          f" {mean:.3f}/{p50:.3f}/{p95:.3f} | {1000*mean/BATCH:.1f}/{1000*p50/BATCH:.1f}/{1000*p95/BATCH:.1f} |"
                          f" {dur/3600:.4f} | {ys*60/dur:.2f} | {ny*60/dur:.2f} | {ys*60/effort:.2f} |")
    mean_latency_gain=100*(aggregate_cost["NIAM"]["batch_mean"]/aggregate_cost["B0"]["batch_mean"]-1)
    throughput_gain=100*(aggregate_cost["NIAM"]["unique_per_gpu_min"]/aggregate_cost["B0"]["unique_per_gpu_min"]-1)
    ctl="NIAM_Control"
    stable=all(reasonable[r]["positive"]==3 and reasonable[r]["CI95_lo"]>0 for r in ("B0",ctl))
    promising=all(reasonable[r]["mean"]>0 and reasonable[r]["positive"]>=2 for r in ("B0",ctl))
    total_gpu=auth["cumulative_gpu_h"]
    assert total_gpu<=2 and all(l["context_released"] for l in auth["leases"]+smoke["leases"])
    if stable and all(novel[r]["mean"]>=0 for r in ("B0",ctl)) and throughput_gain>=0:
        verdict="GO"
        why="两项机制对照均三 Seed 同向，合理唯一的 Seed 区间支持收益，共同库外产出和 GPU 吞吐得到保持。"
    elif promising:
        verdict="CONDITIONAL GO"
        why="两项机制对照有正向自由生成信号，Seed 级不确定性、共同库外产出或吞吐限制了确认。"
    else:
        verdict="STOP"
        why="自由生成未显示同时超过 B0 与同参数对照的可重复收益，独立教师前缀中的裸指针收益不足以支持第二创新点。"
    dump(M/"final_decision.json",dict(verdict=verdict,reason=why,primary=reasonable,novel=novel,total_gpu_h=total_gpu,
               max_kv_parity_abs=maxpar,throughput_vs_B0_pct=throughput_gain,lab_no_retrain=True))
    integrity=["| Seed | K2 完整 SHA256 | 共同 PRA 底座 SHA256 | B0 SHA256 | NIAM SHA256 | 同参数 SHA256 |",
               "|---|---|---|---|---|---|"]
    for seed in SEEDS:
        k,p,b,n,c=(rows[key(seed,a)] for a in ARMS)
        assert p["sha256"]==b["sha256"]==n["sha256"]==c["sha256"]
        integrity.append(f"| {seed} | `{k['sha256']}` | `{p['sha256']}` | `{b['head_sha256']}` | `{n['head_sha256']}` | `{c['head_sha256']}` |")
    write("checkpoint_integrity","P101 权重、源码与约束核验",
        f"""三 Seed 的六份 P93 权重及九份 P100 已封存权重均经 SHA256 核对和 strict load。每个训练 Seed 内四个 PRA 衍生/原始臂共享同一 PRA-MLE 底座，三个训练 Seed 使用独立底座。P100 的 B0、NIAM 和同参数对照训练顺序 SHA、320 次更新与起始 Q/K 读取路径一致。K2 保持原生主头。

已验证 183 词表、原生连续形成能输入、固定晶系 one-hot、冻结 C2 和 P96 后端。15 个单元均通过独立完整前缀和 KV 路径对照，最大绝对 logits 差 {maxpar:.3g}，阈值 1e-4。用于流式推理的元素 ID、声明位置与 P100 归档约定一致。每条序列独有 20×96 槽数组，每次新声明写入对应槽，当前查询只能看到已声明节点。用修改未来 Token 的前缀回放检查因果隔离。保留原 Gate 参数、词表融合函数、采样温度和 C2。运行未训练任何模型。

"""+"\n".join(integrity)+
         "\n\n[权重清单](../manifests/P101_checkpoint_manifest.csv) · [源码及历史 SHA](../manifests/historical.sha256) · [独立冒烟](../manifests/smoke_acceptance.json)")
    fields={"cif_pp":"CIF 写出 %","reasonable_unique_pp":"合理唯一 %","common_novel_unique_pp":"共同库外 %","expanded_novel_unique_pp":"扩展库外 %",
            "E2_coverage":"E2 个数","E3_coverage":"E3 个数","ALIGNN_joint_pp":"ALIGNN 联合 %","P0_joint_pp":"P0 联合 %"}
    means=["| 方法 | 指标 | 9301 | 9302 | 9303 | Mean ± SD |",
           "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for m,l in fields.items():
            d=summary[arm,m]
            means.append(f"| {name(arm)} | {l} | {d['seed9301']:.2f} | {d['seed9302']:.2f} | {d['seed9303']:.2f} | {d['mean']:.2f} ± {d['sd']:.2f} |")
    write("generation_results","P101 自由生成主结果",
        f"""7500 条正式请求全部保留，300 条冒烟已排除。每个 Seed 和实验臂的正式分母均为 500。五臂使用相同的采样批 RNG、条件、415 步和 C2。全量 Token、原始 SLICES、首次 EOS、死前缀、覆盖与约束触发证据均可追溯。属性联合指共同库外合理 E3 类中至少一个成员达到对应代理窗口。队列仅包含固定形成能目标。"""+
        "\n\n"+"\n".join(means)+"\n\n[逐 Seed CSV](P101_per_seed_results.csv) · [逐请求 CSV](P101_per_request_results.csv) · [生成原始记录](../generated)")
    tally=Counter(r["status"] for r in req)
    rejects=Counter(r["ALIGNN_status"] for r in req)
    rejects_p0=Counter(r["P0_status"] for r in req)
    write("reconstruction_results","P101 P96 重构与属性代理",
        f"""P96 处理 {len(req):,} 个请求。仅 UNIQUE_CIF 且通过冻结几何规则者进入 E3。参数化结构族和欠定图保留原状态。写出 CIF 的几何诊断端点单列。各状态计数 {dict(tally)}。ALIGNN 状态 {dict(rejects)}。P0 状态 {dict(rejects_p0)}。代理缺失或失败在全部请求分母中保留。ALIGNN/NequIP P0 形成能是代理值。代理命中按 −1.00 ± 0.35 eV/atom，双命中要求同一请求两代理均命中。两者常同时预测时，另报二元命中分歧。P96 单结构 90 秒守卫保持冻结合同。

"""+cell_table(cells,{"cif_pp":"写出 CIF %","reasonable_pp":"合理 CIF %","parameterized_family_pp":"参数化族 %",
          "ALIGNN_hit_pp":"ALIGNN 命中 %","P0_hit_pp":"P0 命中 %","BOTH_hit_pp":"双命中 %",
          "proxy_disagreement_pp_among_both_measured":"命中分歧 %（双实测分母）"})+
        "\n\n[失败归因](P101_failure_attribution.csv) · [完整逐请求状态](P101_per_request_results.csv)")
    write("structural_diversity","P101 周期图、三维结构与共同库覆盖",
        """E2 使用冻结元素标签和周期电压图的精确见证，快速分桶只缩小比较范围。E3 使用冻结双向 StructureMatcher 和请求顺序代表。两者在合理 CIF 子集上计数。共同库未知、E2 和 E3 未解比较在表中单列。覆盖是按已证实等价合并后的观测计数。严格主口径为 P96 共同库外，参照 24,500 个结构。沿用 P97 所称“名义扩展”的历史 supervised∪external 库外作辅助，该库有 23,583 个结构，实际是共同库的子集。新增三维几何最近邻基于 P38 RDF、元素和体积组合距离，按有效独立 E3 代表计算。组成、节点与边分布保存在各单元原始清单。

"""+cell_table(cells,{"E2_coverage":"E2","E3_coverage":"E3","E2_unresolved":"E2 未解请求","compositions":"独立组成",
          "E2_native_coverage":"原生有效图 E2","E2_native_unresolved":"原生图 E2 未解",
          "E3_pair_unresolved_requests":"E3 未解请求",
          "E3_repeat_among_reasonable_pp":"合理结构重复 %","geometry_diversity":"平均几何距离",
          "common_novel_unique_pp":"共同库外 %","expanded_novel_unique_pp":"扩展库外 %"})+
        "\n\n另对所有原生有效图计算 E2，保留参数化族和其他重构失败，E3 仍限合理 CIF。 [组成、节点与几何](../manifests/diversity_details.json) · [几何最近邻逐结构](../manifests/nearest) · [原生有效图 E2](../manifests/native_E2)")
    write("three_seed_statistics","P101 三训练 Seed 配对分析",
        """四个比较均按 NIAM 减去对应对照书写。区间为三个配对 Seed 差的双侧 95% t 区间，自由度 2。结构去重的辅助区间按每 Seed 的 25 个配对批 RNG 重抽 4000 次，同抽样权重重建各臂目录，再作差并以观察差重心校正。批重抽区间补充固定训练 Seed 的采样不确定性。训练 Seed 只计三组。冻结判据禁止用请求级证据代替跨 Seed 复现。正/负方向、相对变化和辅助区间见 CSV。

"""+paired_table(contrast,{"reasonable_unique_pp":"合理唯一 pp","common_novel_unique_pp":"共同库外 pp",
                           "ALIGNN_joint_pp":"ALIGNN 联合 pp","P0_joint_pp":"P0 联合 pp"})+
        "\n\n[配对 CSV](P101_paired_differences.csv)")
    peak=max(q["gpu_allocated_bytes"] for q in cost)/2**30
    peak_res=max(q["gpu_reserved_bytes"] for q in cost)/2**30
    runtime=sum(q["gpu_cell_h"] for q in cost)
    p96=read(M/"p96_done.json")["wall_s"]
    ps=[read(M/f"{p}_done.json")["wall_s"] for p in ("ALIGNN","P0")]
    match_s=read(M/"matching_done.json")["wall_s"]
    write("compute_efficiency","P101 计算和吞吐",
        f"""持卡合计 {total_gpu:.6f} GPU·h，包括工程 {smoke['phase_gpu_h']:.6f}、正式及加载 {auth['phase_gpu_h']:.6f}。各生成单元墙钟合计 {runtime:.6f} GPU·h。两卡已释放本实验进程，其他共享作业保持。生成显存峰值 allocated {peak:.3f} GiB，reserved {peak_res:.3f} GiB。跨生产批的单请求 P50/P95 以每条的实际共同批等待时延记，摊销时间另除以 20。CSV 区分设备事件、持卡墙钟、并行阶段经过时间及 CPU 单请求墙钟和。P96 经过 {p96/60:.2f} 分钟，ALIGNN/P0 经过 {ps[0]/60:.2f}/{ps[1]/60:.2f} 分钟，匹配经过 {match_s/60:.2f} 分钟，多阶段并行。串行折算吞吐使用生成、P96 请求、评价请求和匹配时间之和。NIAM 对 B0 平均批延时 {mean_latency_gain:+.2f}%，每 GPU 分钟合理唯一产出 {throughput_gain:+.2f}%。

每样本 NIAM 缓存 20 个 96 维键，键容量与 PRA/B0 相同。批 20 的键缓存为 153600 字节（FP32，解析状态另计）。P100 参数额外 57,408，NIAM 与隐藏态同参数对照相同。所有 PRA 实验臂使用原生 Q 投影、96 维候选点积、Gate 和融合。每步每序列 Q 和候选新 K 各有 49,152 次乘加，20 槽匹配 1,920 次乘加。NIAM 额外使用两个索引取值和两次 LayerNorm，同参数对照用隐藏态归一化和 57,408 次乘加生成对应特征。实现按批计算候选 K，仅在声明位置写槽。运算次数来自张量维度，开销用批时实测。GPU 分钟分母为生成，端到端串行折算另列。

"""+ "\n".join(cost_table)+"\n\n[资源账本](../manifests/formal_resources.json) · [每单元原始耗时](P101_compute_summary.csv)")
    write("algorithmic_novelty_assessment","P101 算法定位",
        f"""PRA 沿用局部地址指针。NIAM 在已声明节点的键内引入显式元素与声明位置，比 B0 多 57,408 参数。隐藏态同参数对照将等量容量用于从声明隐状态提取特征。二者对照允许分离特征路由与容量。冻结 P100 带标签前缀观察到裸指针改善；P101 相对 B0 的合理唯一差 {delta(reasonable['B0'])}，相对同参数对照 {delta(reasonable[ctl])}。因此本轮裁决 **{verdict}**。{why}

研究背景和文献定位延用 P100 核查。声明槽继承 Pointer Networks 的地址机制及动态实体记忆的既有思路，SLICES 的元素和位置编码及冻结生成的置信结论是本研究的任务适配证据。P101 无法从 K2 比较中单独归因给 NIAM，因为训练目标不同。当前证据限定 P93 三个主干、固定 C2 和单一目标。自由生成证据不足时，论文可以报告这种身份编码在受控读出中的收益及其传递限制。

[历史文献与机制定位](../../P100_node_identity_reference_query/reports/P100_algorithmic_novelty_assessment.md)""")
    follow={"STOP":"停止当前 NIAM 路线，归档为机制可提取但生成收益未确立的探索。不启动 P102。",
            "CONDITIONAL GO":"仅申请一次预先冻结目标的复核。先明确当前不确定性来自哪个主要终点，再定样本上限。此次保持 Gate，P102 需独立批准。",
            "GO":"可以申请 P102 独立确认。预先限定验证目标、匹配算力和最大样本量，保持原生 Gate。"}[verdict]
    write("next_stage_recommendation","P101 后续建议",follow+
        "\n\n当前结果只支持固定 C2、P96 和指定形成能目标下的判断。保留 K2 作为训练强基线。")
    invalid=sum(r["invalid_reference_tokens"] for r in cells.values())
    observed_e2=contrast[ctl,"E2_coverage"]
    observed_e3=contrast[ctl,"E3_coverage"]
    responses=[
        "完整。九份适配权重、六份 P93 K2/PRA 权重身份和 strict 加载均已核查。",
        "三个训练 Seed 的底座权重不同；同一 Seed 的四个 PRA 系列臂底座完全一致。",
        "是，每个训练 Seed 内 NIAM/B0 的底座 SHA 相同。",
        "是，冻结原 Gate、词表头、融合函数，KV 前缀对照最大差 "+f"{maxpar:.3g}。",
        f"合理唯一产出相对 B0 为 {delta(reasonable['B0'])}。判断依据包含三个配对方向及区间。",
        f"NIAM−B0 三 Seed 方向为 {reasonable['B0']['positive']} 正、{reasonable['B0']['negative']} 负、{reasonable['B0']['zero']} 持平。",
        f"NIAM−同参数为 {delta(reasonable[ctl])}。",
        f"NIAM−原 PRA 为 {delta(reasonable['PRA'])}。",
        f"两个关键比较的正向 Seed 数分别为 {reasonable['B0']['positive']}/3、{reasonable[ctl]['positive']}/3。",
        f"共同库外相对 B0 {delta(novel['B0'])}，相对同参数 {delta(novel[ctl])}。",
        "P100 的裸指针改善只伴随约 +0.002 pp 的原融合端点 Top-1（相对 B0），没有可靠传递证据。",
        "带标签前缀没有显示融合 Top-1 稳定改善。自由生成的正确端点不可逐项定义。",
        f"全量 C2 回放共记录 {invalid} 次越过已声明槽的端点；规则使此项接近下限。",
        f"已识别断连图的 NIAM−B0 差 {delta(contrast['B0','disconnect_pp'])}；尚未通过解析的请求不推断连通性。",
        f"相对同参数对照，E2/E3 平均增量分别 {observed_e2['mean']:+.2f}/{observed_e3['mean']:+.2f} 个每 500 请求，区间见配对 CSV。",
        f"相对 B0 的 ALIGNN 联合 {delta(contrast['B0','ALIGNN_joint_pp'])}，P0 联合 {delta(contrast['B0','P0_joint_pp'])}。均为代理。",
        f"57,408 个额外活跃参数；对 B0 批均延时 {mean_latency_gain:+.2f}%，本实验 {total_gpu:.6f} GPU·h。",
        f"对 B0 每 GPU 分钟合理唯一产出 {throughput_gain:+.2f}%，结合主终点裁决 {verdict}。",
        f"{why} L2 任务适配与独立贡献的边界见算法定位。",
        follow]
    write("final_decision","P101 最终裁决",f"**{verdict}**。{why}\n\n"+
        "\n".join(f"{i}. {v}" for i,v in enumerate(responses,1))+
        "\n\n[冻结协议](P101_protocol.md) · [完整三 Seed 配对](P101_three_seed_statistics.md)")
    (H/"README.md").write_text(f"""# P101 NIAM 自由生成验证

**{verdict}**。{why}

三训练 Seed × 五臂各 500 条，总计 7500 条正式请求，全部纳入统计。另有 300 条工程冒烟。统一使用原生融合、C2、P96、冻结共同参考库与 CPU 双代理。实际 GPU 支出 {total_gpu:.6f} GPU·h，预算 2.0 GPU·h。

- NIAM−B0 合理唯一 {delta(reasonable['B0'])}。
- NIAM−同参数对照合理唯一 {delta(reasonable[ctl])}。
- NIAM−Original PRA 合理唯一 {delta(reasonable['PRA'])}。
- NIAM−K2 合理唯一 {delta(reasonable['K2'])}。

[最终裁决](reports/P101_final_decision.md) · [生成结果](reports/P101_generation_results.md) · [三 Seed 统计](reports/P101_three_seed_statistics.md) · [结构多样性](reports/P101_structural_diversity.md) · [机制传递](reports/P101_mechanism_to_generation_analysis.md) · [成本](reports/P101_compute_efficiency.md) · [SHA256](SHA256SUMS)
""")


def main():
    checks=("smoke_acceptance","formal_resources","p96_done","ALIGNN_done","P0_done","matching_done","geometry_metrics_done","prefix_audit_done")
    assert all((M/f"{f}.json").is_file() for f in checks)
    cells, agg, contrast, cost, req=summary()
    mechanism(cells,contrast)
    finish(cells,agg,contrast,cost,req)


if __name__=="__main__":
    main()
