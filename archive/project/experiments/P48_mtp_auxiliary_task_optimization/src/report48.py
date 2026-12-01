"""Render measured developmental results and summarize the predeclared disposition."""
import csv
import json

from study48 import DATA, HERE, PLAN, RUNS, WEIGHTS, data, dump

REPORT=HERE/"reports"


def write(name, header, paragraphs):
    (REPORT/f"P48_{name}.md").write_text("# P48｜"+header+"\n\n"+"\n\n".join(paragraphs)+"\n")


def table(head, rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"---|"*len(head),
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def f(x, digits=4):
    return f"{x:.{digits}f}" if x is not None else "不可用"


def ci(q,scale=1):
    if q is None or q["delta"] is None or q["ci"] is None:
        return "不可用"
    return f"{q['delta']*scale:+.4f} [{q['ci'][0]*scale:+.4f}, {q['ci'][1]*scale:+.4f}]"


def pilot_gate(p,select):
    main,fixed=select["algorithm"],select["fixed"]
    ft=p["contrasts"]
    cells={(r["arm"],r["decode"]):r for r in p["cells"]}
    def e(a,d,m): return ft[f"{main}-{a}:{d}"][m]
    def lower(q,target): return bool(q["ci"] and q["ci"][0]>=target)
    core=e("W4","C0","unique")
    checks=dict(c0_size=core["delta"]>=PLAN["c0_min"],c0_ci=lower(core,0) and core["ci"][0]>0,
                fixed_ci=lower(e(fixed,"C0","unique"),0) and e(fixed,"C0","unique")["ci"][0]>0,
                c2=lower(e("W4","C2","unique"),PLAN["c2_margin"]),
                c2_mle=lower(e("W0","C2","unique"),0) and e("W0","C2","unique")["ci"][0]>0)
    for d in ("C0","C2"):
        checks[f"novel_{d}"]=lower(e(fixed,d,"novel"),PLAN["novelty_margin"])
        checks[f"geometry_{d}"]=lower(e(fixed,d,"geometry_ratio"),PLAN["geometry_ratio"])
        prop=e("W0",d,"proxy_mae")
        checks[f"proxy_{d}"]=(bool(prop["ci"] and prop["ci"][1]<=PLAN["proxy_margin"]) and
              all(cells[a,d]["rate_proxy_coverage"]>=PLAN["proxy_coverage"] for a in (main,"W0")))
    checks["mechanism"]=all(q["holm"]<.05 for q in p["holm"].values())
    if main=="GP":
        match=ft["GP_time-W4:C0"]["unique"]
        checks["equal_cost"]=bool(match["ci"] and match["ci"][0]>0 and
           ft["GP_time-W4:C2"]["unique"]["ci"][0]>=PLAN["c2_margin"])
    else:
        checks["same_compute_path"] = True
    if all(checks.values()):
        status="GO"
    elif core["delta"]>=PLAN["c0_min"] and e(fixed,"C0","unique")["delta"]>0 and e("W4","C2","unique")["delta"]>=PLAN["c2_margin"] and checks["mechanism"]:
        status="CONDITIONAL GO"
    else:
        status="STOP"
    return status,checks


def main():
    dev=data(DATA/"dev_results.json")
    select=data(DATA/"algorithm_selection.json")
    pilot=data(DATA/"pilot_results.json") if (DATA/"pilot_results.json").is_file() else None
    prev=data(DATA/"dev_selection.json")
    ds=data(DATA/"gradient_summary.json")
    diag=data(DATA/"gradient_diagnostics.json")
    cells=dev["cells"]
    combined=[dict(cohort="development",**q) for q in cells]
    if pilot:
        combined += [dict(cohort="independent_pilot",**q) for q in pilot["cells"]]
    cols=list(dict.fromkeys(k for r in combined for k in r if k!="raw_status"))
    with (REPORT/"P48_experiment_summary.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=cols,extrasaction="ignore")
        w.writeheader()
        w.writerows(combined)
    devtable=table(["臂","λ","解码","合理唯一","训练集外唯一","匹配训练集","MAE","指纹两两均值","唯一/分钟"],
          [(r["arm"],WEIGHTS[r["arm"]],r["decode"],f"{r['unique']}/{r['requests']}",r["novel"],r["seen"],
            f(r["rate_proxy_mae"]),f(r["rate_geometry"]),f(r["reasonable_unique_min"],2)) for r in cells])
    write("weight_sensitivity","固定权重敏感性",["【已直接核查】同一新开发名单，每臂每解码 300 条，选择过程未使用独立 Pilot 请求。",devtable,
          f"【由数据推断】按预注册规则得到 {prev['arm']}。满足全部开发护栏的固定臂为 {prev['eligible']}。如列表为空，W4 为预定回退对照。",
          table(["臂","C2","训练集外","几何","属性"],[(a,*["PASS" if flags[k] else "FAIL" for k in ("c2","novelty","geometry","proxy")]) for a,flags in prev["gate"].items()]),
          "[配对效果与 CI](../data/dev_results.json) · [选择门](../data/dev_selection.json) · [权重图](../figures/weight_sensitivity.pdf)"])
    write("gradient_conflict_diagnostics","主辅梯度、阶段与 AdamW 验证",[
          "独立 32 批/阶段，冻结组重复跨阶段配对。角色分层为每阶段每类型最多 4 个固定批，作为描述性结果。共享 unembedding 与前中后 Transformer 层独立汇总。",
          table(["臂","步数","分组","负余弦比例","一阶伤害比例","梯度比中位","加权 H2 范数中位"],
            [(a,s,k,f(q["negative"]),f(q["harm"]),f(q["median_ratio"]),f(q["median_weighted_g2"]))
             for a,stages in ds["by_stage"].items() for s,axes in stages.items() for k,q in axes.items()]),
          f"1500 步日志恢复状态 {diag['bridge_1500']}。只有原训练损失逐步匹配的桥接模型进入该阶段诊断。",
          f"独立验证批上 GP−标准 AdamW 的 H1 单步变化均值 {ds['GP_vs_standard_independent_mean']:+.6f} nat/token，不增比例 {ds['GP_vs_standard_not_worse']:.1%}。W4−W2 的同批 H1 差 {ds['h1_diff_W4_minus_W2']} nat/token。",
          "[原始批梯度与参数位移](../data/gradient_diagnostics.json) · [统计](../data/gradient_summary.json)"])
    write("algorithm_selection","择一结果",[f"主候选 {select['algorithm'] or '无，停止复杂方法'}。固定强对照 {select['fixed']}。",
          table(["机制","冻结门","结果"],[(kind,gate,"PASS" if yes else "FAIL") for kind in ("GP","S") for gate,yes in select[kind].items()]),
          "[机读决策](../data/algorithm_selection.json) · [预注册](P48_preregistered_analysis.md)"])
    new_arms=[a for a in ("W1","W3",*select["new_training"]) if (RUNS/a/"receipt.json").is_file()]
    timings={a:data(RUNS/a/"receipt.json") for a in new_arms}
    curves={**diag["validation"],**{a:r["validation"] for a,r in timings.items() if a not in diag["validation"]}}
    write("training_results","训练与学习曲线",[
        table(["臂","步数","H1","H2","长序列 H1","EOS","U","V","周期标签"],
          [(a,k,*[f(q["nll"].get(n),5) for n in ("H1","H2","long","EOS","U","V","PERIOD")])
           for a, stages in curves.items() for k,q in stages.items()]),
        "历史 W0 保留单头，其 H2 量未定义。W1/W3 的学习曲线严格用共同 30 个开发组。梯度范数详见批级诊断及训练日志。",
        "[学习曲线数据](../data/gradient_diagnostics.json)"])
    main_cells=pilot["cells"] if pilot else cells
    cohort="独立 Pilot" if pilot else "开发数据，独立 Pilot 未进入"
    write("generation_results","生成结果",[cohort,table(["臂","解码","请求","解析 %","重构 %","合理 %","合理唯一","节点覆盖失败","EOS 违例 %","长序列闭合 %"],
        [(q["arm"],q["decode"],q["requests"],*[f(100*q[key],2) for key in ("rate_parsed","rate_reconstruction","rate_reasonable")],
          q["unique"],q["coverage_fail"],f(100*q["rate_eos_error"],2),f(100*q["rate_long_closure"],2)) for q in main_cells]),
        "解析、重构、合理和 EOS 使用全请求分母。长序列闭合以长序列或无首 EOS 的请求为分母。 [明细与差值](../data/"+("pilot" if pilot else "dev")+"_results.json)"])
    write("diversity_novelty_analysis","几何与训练集匹配",[cohort,table(["臂","解码","唯一数","训练外数","训练匹配","P30 两两距离","最近邻均值","簇数","角度距离"],
        [(r["arm"],r["decode"],r["unique"],r["novel"],r["seen"],f(r["rate_geometry"]),f(r["mean_nearest"]),r["geometry_clusters"],f(r["rate_angular"])) for r in main_cells]),
        "训练外率使用全请求分母。Novel 和 Unique 用冻结 StructureMatcher 与引入的训练参考；几何指纹仅在合理唯一结构上统计。Frozen 的历史差值见 A3 复核，由于名单不同，此处没有做直接差值。 [A3 历史复核](P48_A3_historical_reaudit.md)"])
    write("property_control_analysis","形成能代理",[cohort,table(["臂","解码","可评分数","覆盖率","代理 MAE","全请求命中率"],
        [(r["arm"],r["decode"],r["proxy_n"],f(r["rate_proxy_coverage"]),f(r["rate_proxy_mae"]),f(r["rate_proxy_hit_all"])) for r in main_cells]),
        "MAE 使用可评分的合理结构。全请求目标窗口为 ±0.35 eV/atom，未评分记为未命中。这里报告既有形成能代理，未进行 DFT。"])
    receipts=[data(DATA/f"gpu_{p}.json") for p in ("B","C","pilot") if (DATA/f"gpu_{p}.json").exists()]
    held=sum(r["held_s"] for r in receipts)/3600
    write("compute_efficiency","GPU 与 CPU 成本",[f"卡使用 compute-2 GPU0，累计 {held:.5f} GPU·h。分阶段释放。冻结上限 5 GPU·h。",
        table(["阶段","持卡秒","状态"],[(r["phase"],f(r["held_s"],2),r["status"]) for r in receipts]),
        table(["臂","训练步","活跃训练秒","峰值 GiB","有效 Token/s"],[(a,r["updates"],f(r["counts"]["step_s"],2),f(r["peak_allocated"]/2**30,3),f(r["tokens_per_s"],1)) for a,r in timings.items()]),
        "开发集各臂使用同等 300 条/解码。固定臂原始训练 token 曝光相同，W0 没有 H2 标签，训练 FLOPs 与原生优化墙钟可能不同。共享进程使跨日墙钟不能视为固定计算量。"])
    status,checks=pilot_gate(pilot,select) if pilot else ("STOP",{})
    if pilot:
        summary=[f"独立 Seed42 Pilot 判定 **{status}**。",table(["冻结护栏","通过"],list(checks.items())),
            "[全部配对效果和 Holm](../data/pilot_results.json)"]
    else:
        summary=["**STOP，未进入新算法的独立 Pilot。** 固定权重敏感性和真实梯度诊断已完成。两种机制均未同时满足各自的冻结放行条件。",
                 "没有 GP/S 的新增训练、独立生成效应、等计算收益或跨种子结论。P46 的跨 seed 局部 C2 收益和原 INCONCLUSIVE 保持。"]
    write("mechanism_and_novelty","机制归因与论文边界",[*summary,
        "H1/H2 的原始梯度余弦、实际 AdamW 的一步损失与完整生成效果是三个不同层级。本文档中的权重灵敏度属于开发分析；既有方法的相似机制详见文献审计。 [文献](P48_literature_and_source_audit.md)"])
    write("decision","最终判定",[*summary, f"开发固定对照 {select['fixed']}。本轮不自动启动多 seed。总占卡 {held:.5f} GPU·h。",
         "[A3 复核](P48_A3_historical_reaudit.md) · [固定权重](P48_weight_sensitivity.md) · [算法门](P48_algorithm_selection.md) · [梯度](P48_gradient_conflict_diagnostics.md)"])
    dump(DATA/"decision.json",dict(status=status,checks=checks,chosen_algorithm=select["algorithm"],fixed=prev["arm"],
                                  n_development=sum(q["requests"] for q in cells), n_pilot=sum(q["requests"] for q in pilot["cells"]) if pilot else 0,gpu_h=held))
    (HERE/"README.md").write_text(f"# P48｜MTP 主辅任务优化\n\n**{status}** · 固定对照 {select['fixed']} · {held:.5f} GPU·h。\n\n"
        "[最终判定](reports/P48_decision.md) · [A3 复核](reports/P48_A3_historical_reaudit.md) · [固定权重结果](reports/P48_weight_sensitivity.md) · "
        "[阶段与梯度](reports/P48_gradient_conflict_diagnostics.md) · [生成数据表](reports/P48_experiment_summary.csv) · [SHA256](SHA256SUMS)\n")


if __name__ == "__main__":
    main()
