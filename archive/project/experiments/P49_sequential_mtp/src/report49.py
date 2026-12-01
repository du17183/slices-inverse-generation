"""Produce self-contained P49 reports without fabricating unexecuted phases."""
import argparse
import csv
from pathlib import Path

from study49 import DATA,HERE,HIST,PLAN,RUNS,data,dump

OUT=HERE/"reports"


def put(key,title,*paragraphs):
    (OUT/f"P49_{key}.md").write_text(f"# P49｜{title}\n\n"+"\n\n".join(paragraphs)+"\n")


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def f(value,digits=4):
    return f"{value:.{digits}f}" if value is not None else "不可用"


def paired(q,scale=1):
    if q is None or q["delta"] is None or not q["ci"]:
        return "不可用"
    return f"{q['delta']*scale:+.3f} [{q['ci'][0]*scale:+.3f}, {q['ci'][1]*scale:+.3f}]"


def decision(gen,struct):
    effects=gen["contrasts"]
    cells={(r["arm"],r["decode"]):r for r in gen["cells"]}
    def compare(ref,d,name,a="M3"): return effects[f"{a}-{ref}:{d}"][name]
    def low(q,v): return q["ci"] is not None and q["ci"][0]>=v
    conditions={}
    hard=[]
    checks={}
    primary=[]
    pointful=[]
    opposite={"C0":"C2","C2":"C0"}
    t=data(RUNS/"M3/receipt.json")
    clock=t["time_match"]
    for d,other in opposite.items():
        point=all(compare(a,d,"unique")["delta"]>=PLAN["gain_min"] for a in ("M2","M4")) and compare("M5",d,"unique")["delta"]>0
        robust=point and all(compare(a,d,"unique")["ci"][0]>0 for a in ("M2","M4","M5")) and gen["holm"][d]<.05
        noninf=all(low(compare(a,other,"unique"),PLAN["noninf"]) for a in ("M2","M4"))
        conditions[d]=dict(point=point,primary=robust,other_mode=noninf)
        if robust and noninf:
            primary.append(d)
        if point and all(compare(a,other,"unique")["ci"][1]>=PLAN["noninf"] and
                         compare(a,other,"unique")["delta"]>=PLAN["noninf"] for a in ("M2","M4")):
            pointful.append(d)
        for ref in ("M2","M4","M5"):
            for stat,cut in (("novel",PLAN["noninf"]),("geometry_ratio",PLAN["diversity_ratio"])):
                q=compare(ref,d,stat)
                checks[f"{stat}:{d}:{ref}"]=low(q,cut)
                if q["ci"] and q["ci"][1]<cut:
                    hard.append(f"{stat} {d} vs {ref}")
        q=compare("M1",d,"proxy_mae")
        cov=all(cells[a,d]["rate_proxy_coverage"]>=PLAN["coverage_min"] for a in ("M1","M3"))
        checks[f"proxy:{d}"]=bool(cov and q["ci"] and q["ci"][1]<=PLAN["proxy_margin"])
        if not cov or q["ci"] and q["ci"][0]>PLAN["proxy_margin"]:
            hard.append(f"proxy {d}")
    ratio=t["counts"]["step_s"]/clock["target_s"]
    equal_time=[]
    if "M3T" in gen["arms"] and clock["approximate"]:
        for d,other in opposite.items():
            if (all(compare(a,d,"unique","M3T")["delta"]>=PLAN["gain_min"] and
                   compare(a,d,"unique","M3T")["ci"][0]>0 for a in ("M2","M4")) and
                all(low(compare(a,other,"unique","M3T"),PLAN["noninf"]) for a in ("M2","M4"))):
                equal_time.append(d)
    checks["cost"]=ratio<=PLAN["time_ratio_max"] or bool(set(equal_time)&set(primary))
    method=bool(struct["qualifying_structural_roles"])
    if method and primary and all(checks.values()):
        status="GO"
    elif method and pointful and not hard and (ratio<=PLAN["time_ratio_max"] or set(equal_time)&set(pointful)):
        status="CONDITIONAL GO"
    else:
        status="STOP"
    return dict(status=status,core=conditions,guardrails=checks,clear_harm=hard,primary_modes=primary,
                structural_roles=struct["qualifying_structural_roles"],active_cost_ratio=ratio,equal_time_modes=equal_time)


def pending(reason):
    for name,title,note in (
        ("compute_budget","GPU 性能门与预算","已封存 Benchmark 方法、规划上限与统一缩样规则。实测速率及最终 GPU 预算等待 Benchmark。"),
        ("training_results","训练结果","已完成原始权重、数据及历史对照复用认证。新增训练还没有可汇报曲线。"),
        ("structural_prediction_analysis","结构预测分析","真实 A_val 前三组的六臂统计程序通过 CPU 接口检查。该检查使用初始化权重，只确认 P43 角色、引用距离和 H2 移位，不能解释训练后效应。"),
        ("generation_results","生成结果","500 条配对名单已冻结。正式 C0/C2 尚无端点。"),
        ("diversity_novelty_analysis","多样性与新颖性","待正式结果。逐结构匹配、训练参考和指纹代码已经接入。"),
        ("compute_efficiency","计算与推理效率","已测参数，暂未测本轮 GPU·h、FLOPs 实际吞吐或端到端效率。")):
        put(name,title,note,"资源状态："+reason)
    put("novelty_audit","论文贡献边界","已有 DeepSeek-V3 顺序式 MTP 的直接机制先例。CPU 已证实模型接入和因果合同。Level A 的迁移效果及 Level B 的 SLICES 结构效应仍待训练和生成；Level C 无新增机制。", "[文献审计](P49_literature_and_source_audit.md)")
    put("decision","执行状态 BLOCKED",reason,"已实际完成 A–D：历史复用、原文/源码核查、M3/M4 架构实现、13 类真实权重 CPU 测试。E/F 配对合同和 GPU 入口就绪。H1/H2 结构统计只完成 CPU 接口检查。无科学 GO/STOP 结论。")
    (OUT/"P49_experiment_summary.csv").write_text("arm,decode,requests,status\n")
    (HERE/"README.md").write_text("# P49｜Sequential MTP\n\n**BLOCKED**。"+reason+"\n\n[执行状态](reports/P49_decision.md) · [架构](reports/P49_architecture_implementation.md) · [CPU 因果测试](reports/P49_causal_and_teacher_forcing_audit.md) · [分析合同](reports/P49_experiment_design.md)\n")


def finish():
    gen=data(DATA/"generation_results.json")
    struct=data(DATA/"structural_results.json")
    budget=data(DATA/"measured_budget.json")
    gpu=data(DATA/"gpu_receipt.json")
    assert gpu["status"]=="PASS" and gpu["held_s"]<=budget["actual_bound_s"]
    train={a:data(RUNS/a/"receipt.json") for a in ("M3","M4")}
    d=decision(gen,struct)
    dump(DATA/"decision.json",d)
    put("compute_budget","实际 Benchmark 与预算",f"{budget['requests']} 个请求/臂/解码。 Benchmark 持卡 {budget['benchmark_held_s']:.2f} 秒，实测冻结硬上限 {budget['actual_bound_s']/3600:.4f} GPU·h。实耗 {gpu['held_s']/3600:.5f} GPU·h。",
        f"两臂秒/步 {budget['measured_s_per_step']}，秒/请求 {budget['measured_s_per_request']}。", "[预算机读件](../data/measured_budget.json)")
    put("training_results","固定曝光训练",table(["臂","步数","H1 NLL","H2 NLL","长序列","EOS","U","V","周期标签"],
        [(a,s,*[f(q["nll"].get(k),5) for k in ("H1","H2","long","EOS","U","V","PERIOD")]) for a,c in train.items() for s,q in c["validation"].items()]),
        "H2 各臂条件集合不同，不能把 H1/H2 加总后的数值降低解释为独立生成收益。旧臂复用身份与最终统一结构分析见对应报告。")
    put("structural_prediction_analysis","按位置、距离和完整边的预测",f"统一验证 {struct['groups']} 个 Crystal Group。短≤48，中49–99，长≥100，按训练集先定。边 Exact Match 为同一真实 U/V/周期三位置全部 Top-1 正确。H2 属于有真值前词的条件预测。",
        table(["臂","头","角色","标签数","NLL","Top-1 %","Top-5 %"],[(a,h,k,q["n"],f(q.get("nll")),f(q["top1"]*100,2) if q["top1"] is not None else "不可用",f(q.get("top5",0)*100,2) if q.get("top5") is not None else "—") for a,arms in struct["absolute"].items() for h,roles in arms.items() for k,q in roles.items()]),
        table(["M3−对照","头","角色","Top-1 差 pp [95% CI]"],[(a,h,k,paired(v,100)) for a,views in struct["contrasts"].items() for h,roles in views.items() for k,v in roles.items() if k in ("V","PERIOD","ref_long","edge_exact")]),
        f"达到同时下界的 H1 结构指标 {struct['qualifying_structural_roles']}。 [完整组间统计](../data/structural_results.json)")
    rows=gen["cells"]
    with (OUT/"P49_experiment_summary.csv").open("w",newline="") as target:
        keys=list(dict.fromkeys(k for r in rows for k in r if k!="raw_status"))
        writer=csv.DictWriter(target,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    put("generation_results","C0/C2 生成结果",table(["臂","解码","合理唯一/请求","合理数","解析 %","重构 %","EOS 错误 %","节点覆盖失败","长序列闭合 %","代理 MAE","代理命中 %"],
        [(r["arm"],r["decode"],f"{r['unique']}/{r['requests']}",r["reasonable_count"],f(r["rate_parsed"]*100,2),f(r["rate_reconstruction"]*100,2),f(r["rate_eos_error"]*100,2),r["coverage_fail"],f(r["rate_long_closure"]*100,2),f(r["rate_proxy_mae"]),f(r["rate_proxy_hit_all"]*100,2)) for r in rows]),
        table(["对照","合理唯一差 pp [95% CI]","训练外差 pp [95% CI]","代理 MAE 差 [95% CI]"],[(name,paired(q["unique"],100),paired(q["novel"],100),paired(q["proxy_mae"])) for name,q in gen["contrasts"].items()]),
        "失败全部保留。长序列闭合分母为长序列或无首 EOS 的请求。代理使用历史冻结形成能模型，覆盖数和全请求命中及配对区间另存。[全指标](../data/generation_results.json)")
    put("diversity_novelty_analysis","结构匹配与几何",table(["臂","解码","训练外数","训练内匹配","P30 两两均距","最近邻均距","簇数","角度距离"],
        [(r["arm"],r["decode"],r["novel"],r["seen"],f(r["rate_geometry"]),f(r["mean_nearest"]),r["geometry_clusters"],f(r["rate_angular"])) for r in rows]),
        "每次配对自助法在原始 StructureMatcher 图内重新去重。几何指纹只在合理唯一代表上重抽，训练外产出以所有请求为分母。")
    put("compute_efficiency","效率与资源",table(["臂","训练参数","活跃 GPU 秒","估算训练 FLOPs","峰显存 GiB","有效原始 token/s"],
       [(a,c["params"],f(c["counts"]["step_s"],2),f(c["counts"]["estimated_train_flops"],0),f(c["peak_allocated"]/2**30,2),f(c["tokens_per_s"],1)) for a,c in train.items()]),
       table(["臂","解码","GPU token/s","CPU 成功重构/s","完整合理唯一/分钟"],
       [(r["arm"],r["decode"],f(r["gpu_model_tokens_s"],1),f(r["cpu_recon_sps"],2),f(r["reasonable_unique_min"],2)) for r in rows]),
       f"M3 近似等时间点 {train['M3']['time_match']}。相对 P46 标准训练的活跃比 {d['active_cost_ratio']:.3f}。推理不运行 H2，实测 CPU/GPU 阶段时钟分别登记。GPU {gpu['host']} / {gpu['index']}，实际累计 {gpu['held_s']/3600:.5f} GPU·h。")
    put("novelty_audit","原创性分级","已知机制是 DeepSeek-V3 类顺序 MTP。本轮实现属于 Level A 迁移。Level B 需要独立结构与生成收益，Level C 涉及新结构机制且本轮没有实施。",
         f"本 Pilot 判定 {d['status']}。达到同时结构门的指标 {d['structural_roles']}。 [文献先例](P49_literature_and_source_audit.md)")
    put("decision","最终判定 "+d["status"],f"**{d['status']}**。Seed 42，{len(gen['arms'])} 个权重 × 两个 C0/C2 单元 × 每单元 {budget['requests']} 条。",
        table(["解码","点估计门","主统计门","另一解码非劣门","Holm p"],[(k,v["point"],v["primary"],v["other_mode"],f(gen["holm"][k],5)) for k,v in d["core"].items()]),
        table(["护栏","通过"],list(d["guardrails"].items())),
        "完整 20 问的架构、因果与出发点见[架构](P49_architecture_implementation.md)及[因果审计](P49_causal_and_teacher_forcing_audit.md)。位置效应见[结构分析](P49_structural_prediction_analysis.md)。M4/M5、C0/C2、形成能与材料产出差见[生成](P49_generation_results.md)，几何和训练外见[匹配](P49_diversity_novelty_analysis.md)，成本与等时点见[效率](P49_compute_efficiency.md)。",
        f"Level B 通过结构指标 {d['structural_roles']}，主生成模式 {d['primary_modes']}，明确护栏伤害 {d['clear_harm']}。三 seed 复核资格只在 GO 时成立。单 seed 即使通过也仅支持进一步验证，直接迁移不构成独立新机制。")
    (HERE/"README.md").write_text(f"# P49｜Sequential MTP\n\n**{d['status']}**，GPU {gpu['held_s']/3600:.5f} GPU·h。\n\n[判定](reports/P49_decision.md) · [结构分析](reports/P49_structural_prediction_analysis.md) · [生成表](reports/P49_experiment_summary.csv) · [SHA256 清单](SHA256SUMS)\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--blocked")
    a=p.parse_args()
    pending(a.blocked) if a.blocked else finish()
