"""Apply the preregistered Pilot thresholds and render complete comparisons."""
import csv
import sys

from study50 import ARMS, DATA, HERE, PLAN, RUNS, data, dump

DECODE = ("C0","C2")
STRONG = ("M2","M5")


def assess(arm, result):
    cells={(x["arm"],x["decode"]):x for x in result["cells"]}
    e=result["effects"]
    structure=result["structural_effects"]
    s=result["structural"]
    effect=lambda b,d,k: e[f"{arm}-{b}:{d}"][k]
    improvement={}
    positive={}
    opposite={}
    for d in DECODE:
        improvement[d]=all(effect(b,d,"unique")["delta"]>=PLAN["gain_min"] for b in STRONG)
        positive[d]=all(effect(b,d,"unique")["ci"][0]>0 for b in STRONG)
        opposite[d]=all(effect(b,d,"unique")["delta"]>=PLAN["noninf"] for b in STRONG)
    checks={}
    for d in DECODE:
        c=cells[arm,d]
        checks[f"{d}_proxy_coverage"]=(c["rate_proxy_coverage"] or 0)>=PLAN["coverage_min"]
        for b in STRONG:
            for k,threshold in (("novel",PLAN["noninf"]),("geometry_ratio",PLAN["diversity_ratio"])):
                row=effect(b,d,k)
                checks[f"{d}_{b}_{k}"]=row["delta"] is not None and row["delta"]>=threshold
            row=effect(b,d,"proxy_mae")
            checks[f"{d}_{b}_proxy"]=row["delta"] is not None and row["delta"]<=PLAN["proxy_margin"]
    checks["h1_nll"]=s[arm]["all"]["nll"]-s["M2"]["all"]["nll"]<=.05
    origin=arm.removesuffix("_clock")
    t=data(RUNS/origin/"receipt.json")
    t_train=t["counts"]["step_s"]
    if arm.endswith("_clock"):
        t_train=t["time_match"]["active_s"]
    cap=PLAN["time_ratio_max"]*data(DATA/"identity_lock.json")["reused"]["M2"]["training_active_s"]
    checks["training_cost"]=t_train<=cap
    structure_gain=[k for k in ("V","U","PERIOD","ref_long") if all(
        structure[f"{arm}-{b}"][k]["simultaneous_ci"][0]>0 for b in STRONG)]
    if arm.startswith("T4"):
        checks["structure_attribution"]=bool(structure_gain)
    valid_modes=[d for i,d in enumerate(DECODE) if improvement[d] and opposite[DECODE[1-i]]]
    if valid_modes and all(checks.values()):
        verdict="GO" if any(positive[d] for d in valid_modes) else "CONDITIONAL GO"
    elif not all(checks.values()) or all(
            effect(b,d,"unique")["delta"]<=0 for d in DECODE for b in STRONG):
        verdict="STOP"
    else:
        verdict="INCONCLUSIVE"
    return dict(verdict=verdict,checks=checks,noninferior_point=opposite,
                improvement_point=improvement,positive_CI=positive,eligible_modes=valid_modes,
                structure_gain=structure_gain,active_training_s=t_train)


def fmt(v, digits=4):
    return "NA" if v is None else f"{v:.{digits}f}"


def render(stage, variants):
    result=data(DATA/f"{stage}_generation_results.json")
    decisions={a:assess(a,result) for a in result["arms"] if a not in ARMS}
    dump(DATA/f"{stage}_decision.json",decisions)
    name=HERE/stage/"reports"/f"P50_{stage}_pilot.md"
    summary=["# P50 "+stage+" 单种子 Pilot","",
             "判断对象为 Seed 42 固定 Checkpoint。所有百分比分母为该单元全部请求，属性 MAE 分母为合理且成功代理预测的结构。"
             "区间按固定请求的晶体组配对 bootstrap 10,000 次，无法量化训练 Seed 间变异。","",
             "|臂|解码|请求|解析|重构|合理|合理唯一|训练外合理唯一|几何均距|几何近邻|簇|角度距离|代理 MAE|命中/全部|命中/合理|每分钟合理唯一|GPU 解码秒|CPU 重构秒|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["cells"]:
        summary.append("|"+"|".join(map(str,[r["arm"],r["decode"],r["requests"],
          round(r["rate_parsed"]*r["requests"]),r["raw_recon"],r["reasonable_count"],r["unique"],r["novel"],
          fmt(r["rate_geometry"]),fmt(r["mean_nearest"]),r["geometry_clusters"],fmt(r["rate_angular"]),
          fmt(r["rate_proxy_mae"]),fmt(r["rate_proxy_hit_all"]),fmt(r["rate_proxy_hit_eligible"]),
          fmt(r["reasonable_unique_min"],2),fmt(r["dec_s"],2),fmt(r["recon_s"],2)]))+"|")
    summary += ["","|对照|合理唯一率差 pp 与 95% CI|训练外唯一率差 pp 与 95% CI|几何距离比|代理 MAE 差|",
       "|---|---|---|---:|---:|"]
    for k,r in result["effects"].items():
        def ci(field):
            v=r[field]
            if v["ci"] is None:
                return "NA"
            return f'{v["delta"]*100:+.2f} [{v["ci"][0]*100:+.2f}, {v["ci"][1]*100:+.2f}]'
        summary.append(f'|{k}|{ci("unique")}|{ci("novel")}|{fmt(r["geometry_ratio"]["delta"])}|{fmt(r["proxy_mae"]["delta"])}|')
    summary += ["","|臂|H1 NLL|长序列 NLL|U top-1|V top-1|周期标签 top-1|远引用 top-1|EOS top-1|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,s in result["structural"].items():
        summary.append("|"+"|".join([a,fmt(s["all"]["nll"]),fmt(s.get("long_sequence",{}).get("nll")),
           *(fmt(s[k]["top1"]) for k in ("U","V","PERIOD","ref_long","EOS"))])+"|")
    summary += ["","## 判定",""]
    for a,r in decisions.items():
        bad=", ".join(k for k,v in r["checks"].items() if not v)
        summary.append(f'- **{a} {r["verdict"]}**。活跃训练 {r["active_training_s"]:.2f} 秒，'
            f'符合生成点估计和交叉护栏的解码 {r["eligible_modes"]}，结构指标通过 {r["structure_gain"]}。'
            f'未通过项 {bad or "无"}。')
    for arm in variants:
        r=data(RUNS/arm/"receipt.json")
        details=[]
        for step,v in r["validation"].items():
            details.append(f'  - 更新 {step}，'+", ".join(f"{k}={fmt(q)}" for k,q in v.items() if k!="counts" and isinstance(q,(int,float))))
        summary.extend([f'- {arm} 共有 {r["train_params"]:,} 个训练参数，{r["counts"]["input_tokens"]:,} 个 H1 标签，'
           f'{r["counts"]["future_labels"]:,} 个辅助监督位置，估算 {r["counts"]["estimated_train_flops"]:.3e} FLOP，'
           f'峰值 allocated {r["peak_allocated"]/2**30:.2f} GiB，活跃吞吐 {r["tokens_per_s"]:.0f} token/s。'
           f'时间快照 {r["time_match"]}。',*details])
    summary += ["","形成能为冻结代理。原始预测和失效请求均保存在 runs/pilot，每个模型只使用 H1 推理。端到端线性服务吞吐以 GPU 解码、CPU 重构和结构匹配的实测阶段时间之和计算。新增投影和 TOP 的有限样本目标只用于训练。"]
    name.write_text("\n".join(summary)+"\n")
    print({k:r["verdict"] for k,r in decisions.items()},flush=True)


if __name__=="__main__":
    render(sys.argv[1],sys.argv[2:])
