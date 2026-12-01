"""Keep the three-seed training verdict and the architecture pilot distinct."""
from pathlib import Path
import numpy as np

from run_panel import TOP, read, dump, sha
from results import table, ci, fmt, percent

OTHER = TOP.parent/"P89_fixedcoverage_multiseed_validation"


def main():
    fixed=read(OTHER/"manifests/final_decision.json")
    p92=read(TOP/"manifests/final_decision.json")
    seed=9201
    run=TOP/"runs/9201"
    cases=read(run/"test/configs/cases.json")
    picks=read(run/"manifests/test_owners.json")["selected"]
    diag={a:read(run/"manifests"/f"heldout_{a}.json") for a in ("MLE","K2","PRA","HET","FEPT")}
    dev=read(run/"dev/analysis/metrics.json")
    trained={k:read(run/"training"/k/"done.json") for k in diag}
    eq=[]
    for a in diag:
        plan=read(run/"dev/configs/cases.json")[f"{a}-u2000"]
        point=dev[f"{a}-u2000"]["metrics"]["ALIGNN"]
        score=point["joint"]
        eq.append((a,plan["tokens"],plan["auxiliary_tokens"],round(plan["gpu_event_s"],3),fmt(score),fmt(point["novel"])))
    eq_table=table(("方法","主词元","辅助词元","更新CUDA秒","开发ALIGNN联合%","开发库外唯一%"),eq)
    body=["# P89 与 P92 整合决策","", f"P89 **{fixed['decision']}**。P92 **{p92['decision']}**。",
          "P89 的证据单位为三个独立训练 Seed。P92 的证据单位为一个训练 Seed 上的自由生成。两个研究问题不合并统计。"]
    main_f=fixed["comparisons"]["FixedCoverage−TypeMatchedRandom"]["alignn"]
    main_k=fixed["comparisons"]["FixedCoverage−K2"]["alignn"]
    nv=fixed["comparisons"]["FixedCoverage−TypeMatchedRandom"]["novel"]
    base=diag["MLE"]["structure_summaries"]
    parts=[]
    het=p92["comparisons"]["HET−MLE"]
    pra=p92["comparisons"]["PRA−MLE"]
    fept=p92["comparisons"]["FEPT−MLE"]
    c0=read(TOP/"manifests/c0_c2_descriptive.json")["9201"]
    def difference(arm):
        def j(k,d):return c0[k][d]["measures"]["ALIGNN"]["joint"]
        return (j(arm,"C2")-j(arm,"C0"))-(j("MLE","C2")-j("MLE","C0"))
    hmetric=diag["HET"]["structure_summaries"]
    pm=diag["PRA"]["structure_summaries"]
    fm=diag["FEPT"]["structure_summaries"]
    cands=[
      ("FixedCoverage",f'+{main_f["delta"]:.2f} pp 对 TypeMatchedRandom' if main_f["delta"]>=0 else f'{main_f["delta"]:.2f} pp 对 TypeMatchedRandom',
       "冻结配额与匹配跨度",f"跨 Seed 需按主门，C0/C2 仅机制探针",f"{fixed['GPUh']:.4f} GPU·h 整条路线",fixed["decision"])
    ]
    for a in ("HET","PRA","FEPT"):
        desc={"HET":"已提交事件的第二尺度","PRA":"按可见节点声明学习输出概率","FEPT":"组质量与组内似然分开归一化"}[a]
        item=next(r for r in p92["ranking"] if r["arm"]==a)
        cands.append((a,f'{item["delta"]:+.2f} pp 对 MLE',desc,f"描述性差上差 {difference(a):+.2f} pp",f'{trained[a]["new_parameters"]:,} 参数，生成用时比 {item["cost_ratio"]:.3f}',item["decision"]))
    cands.append(("PSCT","CPU 接口","因果前缀状态调制","在线生成未核查","65,984 参数，未实测生成","无"))
    body+=["","## 第二创新点候选总表","",table(("方法","实际收益","机制","与 C2","计算成本","后续依据"),cands)]
    stopfixed=fixed["decision"]!="GO"
    top=p92["go"]
    nll=[m for m in ("HET","PRA","FEPT") if diag[m]["structure_summaries"]["All"]["nll"]<base["All"]["nll"] and m not in top]
    q=[
      f"三 Seed FixedCoverage−TypeMatchedRandom 为 {main_f['per_seed']} pp，Seed 区间 {ci(main_f['seed_ci'])}。主门包含 +3 pp 与三方向同时为正。",
      f"同配额对照差为 {main_f['delta']:+.2f} pp，请求配对区间 {ci(main_f['request_ci'])}。",
      f"对 K2 差 {main_k['delta']:+.2f} pp，请求区间 {ci(main_k['request_ci'])}，Seed 区间 {ci(main_k['seed_ci'])}。",
      f"对 TypeMatchedRandom 的库外合理唯一差 {nv['delta']:+.2f} pp {ci(nv['request_ci'])}，非劣门 {fixed['gate']['structure_guard']}。",
      f"结构事件可建模。正式 HET−MLE 为 {het['alignn']['delta']:+.2f} pp {ci(het['alignn']['request_ci'])}。",
      f"事件流只能重组织已有信息。全词 NLL 为 {hmetric['All']['nll']:.4f}，MLE {base['All']['nll']:.4f}。同权重模块消融与事件统计见 heldout_HET.json。",
      f"严格大于 96 的可见声明距离，PRA {percent(pm['ref_gt96']['top1'])}% 对 MLE {percent(base['ref_gt96']['top1'])}%。",
      f"普通双流注意力的主对照为 MLE。PRA−MLE {pra['alignn']['delta']:+.2f} pp {ci(pra['alignn']['request_ci'])}。裸指针胜率和混合后引用准确率是两个量。",
      f"同请求 100 条 C0/C2 的 PRA−MLE 差上差 {difference('PRA'):+.2f} pp。用此量诊断，尚无跨 Seed 正向交互证据。",
      f"FEPT 的周期标签 Top-1 {percent(fm['PERIOD']['top1'])}% 对 MLE {percent(base['PERIOD']['top1'])}%。完整边三词命中另列。正式效应 {fept['alignn']['delta']:+.2f} pp。",
      "FEPT 允许所有词元，学习阶段相关的词元组和组内概率。C2 推理仍在外部计算合法集合。接口区分已通过，独立收益看 Pilot。",
      "PSCT 调制融合后的通道，P18 改成对注意力，P57 使用指定地址、状态读写和 SSM。仅通过 CPU 原型。结果不能与三个训练架构并列。",
      f"通过自由生成筛选 {', '.join(top) if top else '无'}。未过门的正点差按探索信号归档。",
      f"教师强制 NLL 比 MLE 低但未过自由生成门的候选 {', '.join(nll) if nll else '无'}。",
      "实际五个正式训练快照均选中物理 Step2000。三架构与 MLE 同主词元量且同更新数，K2 另有辅助词元。CUDA 层耗时不同，缺少独立的等墙钟确认。",
      "可分离工程组合为 HET+PRA 或 PRA+FEPT。FixedCoverage 必须先过独立门。未经单项放行，不组合。",
      "没有执行 2×2，正负交互均未核查。",
      ("保留 FixedCoverage 的确认性证据，综合判断仍要说明与 K2 的差距和两代理边界。" if not stopfixed
       else "FixedCoverage 未达到确认性 GO。当前保留标准 K2 作为训练基线。"),
      f"P92 获准建议复验候选 {', '.join(top) if top else '无'}。本次没有执行新增三 Seed 的 P92 验证。",
      ("即使通过 P89，论文声明需限于冻结监督对照、训练配置和代理终点。" if not stopfixed
       else "本轮没有确认第二核心点。C2 的历史证据与两线阴性、局部机制结果可以独立撰写。"),
    ]
    body+=["","## 20 项问题","",table(("问题","核查"),[(i,k) for i,k in enumerate(q,1)]),"",
           "## 相同更新预算的架构诊断","",eq_table,
           "本表来自已冻结开发请求的 Step2000，不能替代独立正式验证。正式选步的时间和有效结果见 P92_generation_results.md。",
           "", "[P89 主报告](../../P89_fixedcoverage_multiseed_validation/reports/P89_final_decision.md) · [P92 主报告](P92_final_decision.md)。"]
    (TOP/"reports/P92_P89_integration.md").write_text("\n".join(body)+"\n")
    dump(TOP/"manifests/integration.json",dict(p89=fixed["decision"],p92=p92["decision"],candidates=top,compare_main=main_f,
         eq_dev=eq,questions=q,prior_verdict_frozen=True))
if __name__=="__main__":
    main()
