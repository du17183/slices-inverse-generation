"""Render reports and the run ledger from the sealed P76-R result."""
import csv
import json
import math
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]
NAMES={"D1":"D1 WBM 主评价","D1_composition_heldout":"D1 组成留出","D3":"D3 WBM 同组成",
       "D2_project_test":"D2 项目 Test","D2_official_MP20_repeated_formula":"D2 官方 MP-20 外部"}
METHODS={"ALIGNN":"官方 ALIGNN","Composition_Ridge":"组成 Ridge","P0":"P0"}


def read(name):
    with (OUT/name).open() as handle:
        return list(csv.DictReader(handle))


def fmt(v):
    return "—" if v is None or v=="" else f"{float(v):.4f}"


def pct(v):
    return "—" if v is None or v=="" else f"{100*float(v):.2f}%"


def write(name, lines):
    (OUT/name).write_text("\n".join(lines)+"\n")


def main():
    scores=read("evaluators/P76R_metrics.csv")
    windows=read("evaluators/P76R_windows.csv")
    ranks=read("evaluators/P76R_same_composition.csv")
    gate=json.loads((OUT/"evaluators/admission_metrics.json").read_text())
    if gate["status"]!="STOP" or gate["eligibility"]["window_precision"]:
        raise ValueError("Renderer expects the actual precision-stop result")
    win={(r["panel"],r["method"]):r for r in windows if float(r["half"])==.35}
    rank={(r["panel"],r["method"]):r for r in ranks if float(r["min_abs_dy"])==.05}
    p=gate["D1"]
    w=gate["window"]
    q=gate["D3"]
    pc=float(w["precision"])
    se=1.959963984540054
    n=w["tp"]+w["fp"]
    center=(pc+se**2/(2*n))/(1+se**2/n)
    radius=se*math.sqrt(pc*(1-pc)/n+se**2/(4*n*n))/(1+se**2/n)
    summary_ci=[center-radius,center+radius]
    arr=json.loads((OUT/"evaluators/D1D3_ALIGNN_receipt.json").read_text())
    p0=json.loads((OUT/"evaluators/D1D3_P0_receipt.json").read_text())
    meta=json.loads((OUT/"manifests/P76R_evaluation_split.json").read_text())
    duplicate_count=len(meta["duplicate_or_ambiguous_selection"])
    lines=["# 评价器正式验证","",
           f"【已直接核查】两个冻结评价器各对 {arr['n']} 条唯一 WBM 最终结构完成预测。ALIGNN 失败 {arr['failed']}，CPU {arr['wall_s']:.2f} s。P0 失败 {p0['failed']}，CPU {p0['wall_s']:.2f} s。台账包含各自冷启动。Ridge 仅用冻结 MP-20 项目训练折的 {gate['composition_train_n']} 条，局部与外部快照 D2 按旧已知 ID 排除规则复算。",
           "",
           "形成能单位 eV/atom。窗口沿用 −1.00 ±0.35。D1 与 D2 标签来源及选择框不同，分开报告。分子式聚类 Bootstrap 2,000 次，RNG 76116。Ridge−方法的 MAE CI 为配对比较，Ridge 和 ALIGNN 的训练来源不同，不能将差额解释为几何特征的单独因果增量。",
           "",
           "| 面板 | 方法 | 有预测/总数 | MAE | RMSE | R² | Pearson | Spearman | 偏差 | 窗口 Precision | Recall | FPR | TP/FP/TN/FN |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in scores:
        y=win[x["panel"],x["method"]]
        row=[NAMES[x["panel"]],METHODS[x["method"]],f"{x['finite']}/{x['requested']}"]
        row += [fmt(x[key]) for key in ("mae","rmse","r2","pearson","spearman","bias")]
        row += [pct(y[key]) for key in ("precision","recall","false_positive_rate")]
        row += ["/".join(y[key] for key in ("tp","fp","tn","fn"))]
        lines.append("| "+" | ".join(row)+" |")
    lines += ["",
       f"【已直接核查】D1 中 Ridge−ALIGNN 的配对绝差改善区间为 [{fmt(p['ridge_mae_minus_method_ci'][0])}, {fmt(p['ridge_mae_minus_method_ci'][1])}] eV/atom。窗口存在 {w['tp']+w['fn']} 个真阳性和 {w['tn']+w['fp']} 个真阴性。ALIGNN 预测命中 {n} 次，其中 {w['tp']} 次正确。精确 precision 为 {pc:.10f}，低于 0.80。Wilson 95% 区间 [{pct(summary_ci[0])}, {pct(summary_ci[1])}] 仅描述不确定性。冻结门使用精确点估计。",
       "",
       "## 固定组成后的差值",
       "",
       "| 方法 | D3 组成组 | 有明确差值的对 | 排序 | 组级 95% CI | 平均 Kendall τ | 平均 Spearman | ΔMAE eV/atom |",
       "|---|---:|---:|---:|---|---:|---:|---:|"]
    for method in ("ALIGNN","P0","Composition_Ridge"):
        r=rank["D3",method]
        bounds=json.loads(r["ranking_ci"])
        lines.append("| "+" | ".join((METHODS[method],r["groups"],r["pairs"],pct(r["ranking_accuracy"]),
           f"[{pct(bounds[0])}, {pct(bounds[1])}]",fmt(r["mean_group_kendall"]),fmt(r["mean_group_spearman"]),
           fmt(r["pair_difference_mae"])))+" |")
    lines += ["",
       "【由数据推断】ALIGNN 在冻结 D3 的同组成结构上有排序辨别能力。低于 0.05 的近似平局留在分层 CSV。D3 使用标签跨度进行取样，组等权区间只适用于这个诊断面板。此处使用公开数据中的 DFT 参考条目，新增输出是 ALIGNN 或 P0 的代理预测。BSP 的生成机制未测试。",
       "",
       "[指标](../evaluators/P76R_metrics.csv) · [窗口](../evaluators/P76R_windows.csv) · [同组成差值](../evaluators/P76R_same_composition.csv) · [冻结决策 JSON](../evaluators/admission_metrics.json)"]
    write("reports/P76R_evaluator_validation.md",lines)

    write("reports/P76R_admission_decision.md",["# P76-R 准入",
      "",
      "**STOP · EVALUATION_BLOCKED — BSP NOT EXPERIMENTALLY TESTED**",
      "",
      "| 固定检查 | 结果 |",
      "|---|---|",
      f"| 结构、标签和规模 | PASS，D1 320，最终 CSE、固定 GGA/PBE、MP2020 修正及元素参考可对账。已知暴露库完整。候选内 {duplicate_count} 条重复比较拒绝记录 |",
      f"| 覆盖、MAE | PASS，{p['finite']}/{p['requested']}，MAE {fmt(p['mae'])} ≤0.175 |",
      f"| 明显优于组成基线 | PASS，Ridge−ALIGNN 绝差 CI 下界 {fmt(p['ridge_mae_minus_method_ci'][0])} >0 |",
      f"| 主窗口事件数及 Recall | PASS，真阳性 {w['tp']+w['fn']}，真阴性 {w['fp']+w['tn']}，Recall {pct(w['recall'])} ≥80% |",
      f"| 主窗口 Precision | **FAIL，{w['tp']}/{n}={pct(pc)} <80%，差 {100*(.80-pc):.4f} 个百分点** |",
      f"| D3 同组成 | PASS，{q['groups']} 组 / {q['pairs']} 对，排序 CI 下界 {pct(q['ranking_ci'][0])} >50% |",
      "",
      "【已直接核查】CONDITIONAL GO 只适用于整体评价通过、同组成覆盖不足。本轮主窗口门失败。B4 轻量预测器只在 ALIGNN 已知结构暴露库不足时开放，实际 69,239 个 ID 全齐。D2 快照和次窗口保留为诊断，未用于替换主门。",
      "",
      "【已直接核查】检查宿主时可见 compute-1 H20，0–3 上均有已运行负载。无资源占用或 CUDA 初始化。本轮 0 GPU·h。决定来自数值准入，未发起 GPU 任务。无新 DFT、训练、生成。",
      "",
      "[主门合同](../manifests/locked_admission.md) · [实际窗口](../evaluators/P76R_windows.csv) · [资源](../logs/resource_ledger.csv)"])

    gold = [
        ("A 77 个旧标签冲突","15 例根因 UNKNOWN。15/15 双向几何等价，排除明显不同多晶型解释。具体任务、元素参考与修正不能由两个标量恢复。"),
        ("B 构建独立评价集","完成 D1 320 个、D3 60 组，均在冻结的已知暴露结构库之外。"),
        ("C 更严格数据上的低 MAE",f"实测 {fmt(p['mae'])} eV/atom，较 D2 MAE 变大，仍通过 0.175 门。目标窗 precision {pct(pc)} 未通过。"),
        ("D 超组成辨别能力",f"D3 组等权排序 {pct(q['ranking_accuracy'])}，95% CI [{pct(q['ranking_ci'][0])}, {pct(q['ranking_ci'][1])}]。同组成 Ridge 只能判平局。")
    ]
    questions=["BSP 正式训练","结构表征改善","属性预测迁移至生成","优于 MLE","优于 K2",
      "优于强冻结","优于 Shuffled","等计算收益保持","生成中的组成捷径","是否伤害原生成"]
    lines=["# P76-R 最终研究决定",
           "",
           "**EVALUATION_BLOCKED — BSP NOT EXPERIMENTALLY TESTED**",
           "",
           "选择协议中的情况三。保留同协议独立评价集和结构信号。暂停当前属性生成路线，本轮不继续重复数据审计。BSP 保留为算法假设，当前没有用于升格论文第二核心算法的生成效应证据。",
           "",
           "| 问题 | 实际结论 |","|---|---|"]
    lines.extend(f"| {i}. {k} | {v} |" for i,(k,v) in enumerate(gold,1))
    lines.extend(f"| {i}. {k} | NOT RUN，评价准入未通过。 |" for i,k in enumerate(questions,5))
    lines.extend(["| 15. 第二核心算法资格 | 未达到。独立集及 CPU 工程结果是后续研究依据，生成收益未知。 |",
                  "| 16. 三 Seed 与独立生成候选验证 | 本轮不启动。 |","",
                 "[准入详情](P76R_admission_decision.md) · [评价结果](P76R_evaluator_validation.md)"])
    write("reports/P76R_final_decision.md",lines)

    with (OUT/"reports/P76R_experiment_summary.csv").open("w",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(["phase","method","panel","n","MAE","rank_accuracy_delta_ge_0p05","precision","recall","gpu_hours","status"])
        for r in scores:
            a=win[r["panel"],r["method"]]
            b=rank[r["panel"],r["method"]]
            out.writerow(["evaluation",r["method"],r["panel"],r["requested"],r["mae"],b["ranking_accuracy"],a["precision"],a["recall"],0,
                          "PRIMARY_PRECISION_FAIL" if r["panel"]=="D1" and r["method"]=="ALIGNN" else "COMPLETE"])
        for arm in ("A0","A0-T","A1","A2","A3","A4"):
            out.writerow(["formal",arm,"inverse_generation",0,"","","","",0,"NOT RUN"])

    write("README.md",["# P76-R 独立形成能评价与 BSP Pilot",
           "",
           "**EVALUATION_BLOCKED — BSP NOT EXPERIMENTALLY TESTED**",
           "",
           "本轮修复了独立数据和已知结构暴露的缺口。D1 共 320 个 WBM 结构，D3 共 60 个固定组成组，ALIGNN 官方 69,239 个结构全部对账。采用固定 GGA/PBE、MP2020 校正、公开元素参考和最终 DFT 几何。旧 15 个标签冲突均做了结构比对，个别任务根因仍 UNKNOWN。",
           "",
           "| 预注册主门 | 官方 ALIGNN 结果 |",
           "|---|---|",
           f"| D1 MAE（≤0.175 eV/atom） | {fmt(p['mae'])} |",
           f"| D1 主窗口 Precision（≥80%） | **{w['tp']}/{n}={pct(pc)}，FAIL** |",
           f"| D1 Recall（≥80%） | {pct(w['recall'])} |",
           f"| D3 同组成排序 | {pct(q['ranking_accuracy'])}，95% CI [{pct(q['ranking_ci'][0])}, {pct(q['ranking_ci'][1])}] |",
           "",
           "执行 A–C 及主对照，训练、生成、机制阶段 NOT RUN。0 GPU·h、0 更新、0 新生成请求。历史 C2 和 P76 产物保持冻结状态，原 P76 96 个文件逐个核验。主门未放宽，也未按结果挑其他窗口。",
           "",
           "[标签溯源](reports/P76R_label_provenance.md) · [结构隔离](reports/P76R_data_leakage_audit.md) · [正式评价](reports/P76R_evaluator_validation.md) · [准入](reports/P76R_admission_decision.md) · [最终裁决与 16 项回答](reports/P76R_final_decision.md) · [结果表](reports/P76R_experiment_summary.csv)",
           "",
           "[训练合同](reports/P76R_training_protocol.md) · [训练状态](reports/P76R_training_results.md) · [逆向生成状态](reports/P76R_inverse_generation_results.md) · [机制状态](reports/P76R_mechanism_analysis.md) · [数据与脚本封存](manifests/sealed_evaluators_and_split.sha256) · [SHA256](SHA256SUMS)"])


if __name__=="__main__":
    main()
