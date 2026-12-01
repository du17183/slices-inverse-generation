"""Verification and final tables. This module never loads a neural model."""
from collections import Counter
from pathlib import Path
import math
import re
import statistics
from common105 import *

def table(head, body):
    return "| "+" | ".join(head)+" |\n| "+" | ".join("---" for _ in head)+" |\n"+"\n".join("| "+" | ".join(map(str,x))+" |" for x in body)

def fmt(x,d=5):
    return f"{x:.{d}f}" if x is not None else "—"

def e(x,d=3):
    return f"{x:.{d}e}" if x is not None else "—"

def emit_results():
    s=load(D/"P105_mass_summary.json")
    q=load(D/"P105_compute_summary.json")
    w=load(D/"P105_input_audit.json")
    run=load(D/"P105_estimator_run.json")
    orbit=load(D/"P105_exact_enumeration.json")
    data=rows(R/"P105_finite_mass_results.csv")
    nll=rows(R/"P105_view_probability_manifest.csv")
    literature=rows(R/"P105_literature_catalog.csv")
    assert len(data)==len(nll)==2856
    assert Counter((a["arm"],a["seed"]) for a in nll)=={(a,str(s)):476 for a in ARMS for s in SEEDS}
    result2=s["comparisons"]["2"]
    assert all(r["complete_EOS"]=="True" for r in nll) and all(float(r["log_Z"])<=0 for r in data)
    assert w["same_test_groups"]==238 and w["train_test_exact_overlap"]==0
    assert orbit["real"]["n"]==24 and orbit["toy"]["n"]==6960 and orbit["toy"]["C2_status"]=={"PASS":6960}
    assert len(literature)==len({r["title"] for r in literature})==38
    assert len(set(w["checkpoint_hashes"].values()))==6
    srces=rows(M/"P105_source_receipts.csv")
    assert len(srces)==27
    results=rows(R/"P105_importance_sampling_results.csv")
    by=[r for r in s["seed_arms"] if r["arm"] in ARMS]
    rank2=[r for r in by if r["K"]==2]
    grouped=[]
    for a in ARMS:
        pair=[r for r in data if r["arm"]==a and r["K"]=="2"]
        for f in ("average_view_nll","finite_nll","ELBO_uniform","gap_KL_uniform","r_max","N_eff_entropy","Hill2_weights"):
            keys={"average_view_nll":"complete_view_average_nll","finite_nll":"finite_marginal_nll",
                  "r_max":"r_max","N_eff_entropy":"entropy_effective_views","Hill2_weights":"gradient_effective_views"}
            if f in keys:
                v=statistics.mean(float(x[keys[f]]) for x in pair)
            elif f=="ELBO_uniform":
                v=math.log(2)-statistics.mean(float(x["complete_view_average_nll"]) for x in pair)
            else:
                v=statistics.mean(float(x["complete_view_average_nll"])-math.log(2)-float(x["finite_marginal_nll"]) for x in pair)
            grouped.append(dict(arm=a,targets=len(pair),objective=f,value=v,comparability="same two views; frozen score only"))
    emit(R/"P105_objective_by_model.csv",grouped)
    options=[
        ("Exact enumeration","certified finite diagnostic scopes","not needed / finite uniform known","exact with all probabilities","0","24 / 6960 terms","diagnostic only"),
        ("Finite-view sum","known target subset","not needed","exact on K observed, lower bound for full","0 on subset","K distinct sequence scores","differentiable; P63 prior and concentration"),
        ("Importance Sampling","target with computable full support","P104 two only","unbiased Z with full support; biased log","chi-square per draw / K","K draws and probability scores","full E2 BLOCKED"),
        ("Stratified IS","known disjoint partition","per stratum must be normalized","unbiased Z with full strata","sum of stratum variances / counts","allocation and view scores","true complete strata BLOCKED"),
        ("SIS/SMC","complete prefix state model","no exact real proposal","Z unbiased only under valid kernels/resampling","degeneracy possible","particles*steps","conditional theory"),
        ("AIS","defined bridge and base measure","not certified for full E2","normalizing ratio for valid kernels","mixing dependent","transition kernels and repeated scores","BLOCKED"),
        ("Variational ECML","full or known finite domain","uniform finite, full unknown","bound lower than log target","score estimator variance","q and model updates","fixed q duplicates REVA; learn q BLOCKED"),
        ("REVA","expected NLL over known training views","uniform within finite group","unbiased estimate of that mean NLL","per-view gradient variability","one sequence/group per update","existing history STOP")]
    keys=("estimator","target","q_computable","unbiased","variance","compute","trainability")
    emit(R/"P105_estimator_comparison.csv",[dict(zip(keys,x)) for x in options])
    t1=table(["模型","训练 Seed","K","平均 Z_K（算术）","平均视图概率","平均 r_max","平均 N_eff"],[
       (r["arm"],r["seed"],r["K"],e(r["arithmetic_mean_Z"]),e(r["arithmetic_mean_view_probability"]),fmt(r["r_max"],6),
        fmt(r["entropy_effective_views"],6)) for r in by]+[(a,"三 Seed","4/8","NOT AVAILABLE","—","—","—") for a in ARMS])
    t2=table(["估计器","目标","q","无偏/精确","方差","计算","能否训练"],options)
    t3=[]
    for r in results:
        if (r["dataset"]=="P104_FINITE_TWO_VIEW" and r["K"]=="8") or (
            r["dataset"]=="SYNTHETIC_FULL_SCOPED_GL3_MISSING_MODE" and r["K"]=="64" and r["proposal"] in ("Uniform","Edge order only","Structure-aware full support")):
            t3.append((r["dataset"],r["proposal"],r["K"],fmt(float(r["ess_mean"]),3),fmt(float(r["relative_variance"]),5),
                       fmt(float(r["log_bias_nats"]),5),e(float(r["support_mass_coverage"]))))
    t3=table(["域","方法","K 抽取","平均 ESS","相对方差","log 偏差","质量覆盖"],t3)
    t4=table(["方案","序列/组","前向评分序列","Token","更新 CUDA GPU·h/臂","显存"],[
        (x["method"],fmt(x["mean_sequences_per_group"],3),x["sequences_scored"] or "—",x["valid_target_tokens"] or "—",
         fmt(x["cuda_update_GPU_h"],5),"5.33 / 10.13 GiB实测（allocated/reserved）" if x["observed"] else "未实测") for x in q["estimates"]])
    t5=table(["候选","数学正确性","估计可靠性","训练","与 REVA","原创空间","决策"],[
      ("FVML","精确有限和","精确但完备度未知","已有 P63","权重不同","P63 和已发表排序边际","STOP"),
      ("IW ECML","有条件正确","全 q 缺失","预算无法认证","不同","周期轨道估计有待证明","BLOCKED"),
      ("Variational ECML","合法下界","完整 q 未认证","固定 q 可训练","固定 q 同梯度","潜顺序推断已有直接先例","BLOCKED"),
      ("REVA","已知集预期 NLL","结构等权已确认","历史已执行","基线","P104 与分子随机表示","历史 STOP")])
    answers=[
      "固定首 EOS、有界词表/长度和相同条件下，以严格 E2 电压图等价映射的全部合法序列原像定义。E1 把晶胞图表固定。",
      "不同。E2 计拓扑轨道，E3 计冻结后端对给定三维参照的验收事件。E3 容差非传递，参数化族不获唯一 CIF。",
      "REVA 是加权平均 log p；ECML 先对同类互斥 p 求和再取 log。均匀情况下差为 log K+KL(U∥π)。",
      "在独立 log p 坐标上均给 1/K 权重，固定总质量时促进覆盖。共享参数时无法保证每条都增。",
      "会。真实两个已知视图中原序在 714 个结构×Seed 全部占优，每模型族的平均最大份额均约 0.999。",
      "能，归档了含 EOS 的完整似然，跨训练 Seed 的六份权重 SHA 逐一复核。K=1、2 有记录，K=4、8 缺。",
      "能。严格同类、真实长度和 EOS、同一模型条件、文本去重后的非负概率之和是全类下界。",
      "有限和随添加合格项上升，未知覆盖会混入结构排序，平分 K 不校正完整类质量，结构组应等权并限制对照同 K。",
      "能在狭域证明。真实四边固定多重集 24 项，单节点固定头三自环 E2 6,960 项。没有一般真实 E2 的完整枚举。",
      "有限类理论全支持存在，小域可直接用均匀 q；真实全 E2 未认证且有效方差不明。外部语言支持加指标的直接估计通常为稀有事件。",
      "固定整边置换和显式小域能精确计算。真实跨节点/边向/晶胞/代表元 q 与拒绝常数未知。",
      "对所有通向同一去重 Token 串的变换路径概率求和。固定边重数给 ∏c! / m!，拒绝后另除接受总质量。",
      "已知两视图可算而无需 IS。大域合成 K=64 均匀平均 ESS≈63.28，仍漏主模式约 98.85%，实用全类方差不能认证。",
      "不意味着。Jensen 给 E log Zhat≤log Z，无偏线性估计的 log 有下偏。",
      "有，log Z−ELBO=KL(q∥p/Z)。有限固定支撑成立但可很松。",
      "固定 q 时，负 ELBO 等于 REVA 减固定熵，θ 梯度相同。均值 NLL 本身也不等于全类边际。",
      "对象边际、排序后验、自动同构、有限字符串概率求和有直接先例。周期电压是额外域约束，当前做法也与 P63 重叠。",
      "有限和梯度可算，P104 的全已知视图估计多 9.44% Token；全域 IW/学习 q 的真实预算不明，权重集中是实证风险。",
      "不放行。P105 数学成立、只有有限域概率，缺独立机制和可靠生成假设。",
      "当前路线停止；保留精确小域、历史分解和估计失效对照作为可复现研究结果。"]
    tr=result2["seeds"]
    head="# P105 最终裁决 · STOP\n\n**真实全 E2 的重要性/变分提议 BLOCKED。有限视图边际数学成立，但与 P63 的已测目标重叠，未支持启动 P106。**\n\n"
    head+=f"固定两视图平均 log mass 差 {tr['mean']:+.5f} nats，三个训练 Seed 的 95% CI [{tr['ci95'][0]:+.5f}, {tr['ci95'][1]:+.5f}]。三 Seed 原序仍占主导。算术质量差对少量结构高度敏感，Seed 区间跨零。档案恢复与数值计算在 compute-2 CPU 完成，GPU 0。\n\n"
    body="\n\n".join(f"## {name}\n\n{data}" for name,data in (
        ("表一 · 有限概率质量与集中度",t1),("表二 · 估计器",t2),("表三 · 概率估计质量",t3),
        ("表四 · 训练预算估算",t4),("表五 · 算法裁决",t5)))
    foot="\n\n## 二十问\n\n"+"\n".join(f"{i}. {a}" for i,a in enumerate(answers,1))
    (R/"P105_final_decision.md").write_text(head+body+foot+
        "\n\n[完整日志与复现入口](../README.md) · [38 篇逐篇核查](P105_literature_catalog.csv) · [SHA256](../SHA256SUMS)\n")
    save(M/"P105_CPU_resource_ledger.json",dict(host=(H/"logs/hostname.txt").read_text().strip(),date_Asia_Shanghai="2026-11-29",
           GPU_h=0,neural_forward_calls=0,new_CIF=0,new_DFT=0,
           recorded_CPU_core_wall_s=28.59, CPU_core_peak_RSS_KiB=327524, archived_prefix_CPU_wall_s=1.00,
           unprofiled_other=["asset cryptographic recovery","analysis code and report composition","literature","final checks"],
           visibility="empty CUDA_VISIBLE_DEVICES; requested nvidia-smi inventory only"))
    save(M/"P105_verification.json",dict(restored_probabilities=len(nll),exact_toy_scope=orbit["toy"]["n"],exact_real_scope=orbit["real"]["n"],
           literature=len(literature),MC_repetitions=run["repetitions"],MC_seed=run["mc_seed"],pairs=1428,scored_K=[1,2],
           required_model_hashes=6,history_sha_receipts=len(srces),formal_requests_readonly=1800,decision="STOP",historical_retraining=False))
    print("P105 all archived and exact receipts PASS")

if __name__=="__main__":
    emit_results()
