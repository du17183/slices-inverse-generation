"""Render the locked P76 evaluation tables from the completed inference tape."""
import json

from benchmark import OUT, read

LOCAL = "project_test"
EXTERNAL = "official_MP20_repeated_formula"
UNSEEN = "_alignn_exact_id_absent"
NAMES = {LOCAL:"本地 Test", "project_validation":"本地 Val",EXTERNAL:"外部同组成子集",
         LOCAL+UNSEEN:"本地 Test · ALIGNN 清单无同材料 ID",
         EXTERNAL+UNSEEN:"外部子集 · ALIGNN 清单无同材料 ID"}
METHODS = ("Composition_Ridge","P65_B1","P0","ALIGNN_eform")


def file_data(name):
    return read(OUT / "evaluators" / name)


def fmt(v):
    return "—" if v in ("", None) else f"{float(v):.4f}"


def write(name, text):
    (OUT / "reports" / name).write_text("\n".join(text) + "\n")


def main():
    met = file_data("alignn_same_CIF_metrics.csv")
    windows = file_data("alignn_same_CIF_windows.csv")
    all_rank = file_data("alignn_same_CIF_rank.csv")
    timing = json.loads((OUT / "evaluators/alignn_timing.json").read_text())
    exposure = json.loads((OUT / "evaluators/alignn_exposure_summary.json").read_text())["ALIGNN_eform"]
    gap = file_data("alignn_gap_diagnostics.csv")
    target_window = {(r["panel"],r["method"]):r for r in windows if float(r["half"])==.35}
    byname = {(r["panel"],r["method"]):r for r in met}
    lines = ["# 独立结构属性评价器与目标窗",
      "",
      f"【已直接核查】 CPU 在同一 CIF 配对面板上对 {timing['rows']:,} 条结构运行官方两个 ALIGNN，计时 {timing['wall_s']:.2f} 秒。使用 MP18/MEGNet 的 e_form 和 gap pbe，四层 ALIGNN、四层 GCN、8 Å 初始邻域和至多 12 近邻，元素特征为 CGCNN。archive、权重、配置和训练 ID 的 SHA 见运行身份。官方 Figshare 两个文件直接从公共下载域取得。供应商镜像的 ZIP 摘要不同，未使用镜像。初始 weights_only 拒绝含调度器的 checkpoint，随后按双归档锁定的 Pytorch 容器边界只读 model 张量并严格加载。全程 CPU。",
      "",
      "形成能误差单位 eV/atom。Composition_Ridge 为局部 Train 1,847 条、元素比例与锁定 alpha=1。P65_B1 为前期冻结的较强组成 ExtraTrees。P0 复用同 CIF 的冻结结果。窗口为 −1.00 ±0.35 eV/atom，其他窗口详见 CSV。表中的误判数按完整样本分母保留。区间是 Ridge MAE 减各评价器 MAE，按约分化学式重抽 2,000 次。",
      "",
      "| 队列 | 方法 | 覆盖 | MAE | RMSE | R² | Spearman | Pearson | 偏差 | 窗口 TP/FP/TN/FN | Precision / Recall | 准确率 | Ridge−该法 95% CI |",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for panel in NAMES:
        for method in METHODS:
            r = byname.get((panel,method))
            if r is None:
                continue
            ws = target_window[panel,method]
            ci = json.loads(r["ridge_mae_minus_method_ci"])
            row = [NAMES[panel],method,f"{r['finite']}/{r['requested']}"] + [fmt(r[k]) for k in
                   ("mae","rmse","r2","spearman","pearson","bias")]
            row += ["/".join(ws[k] for k in ("tp","fp","tn","fn")),
                    fmt(ws["precision"])+" / "+fmt(ws["recall"]),fmt(ws["accuracy"]),
                    f"[{fmt(ci[0])}, {fmt(ci[1])}]"]
            lines.append("| "+" | ".join(row)+" |")
    lines += ["","## 训练暴露与标签对账","",
      "| 队列 | 同 ID train / val / test | 完全无同 ID | 官方测试标签同 ID 对账 | 差值中位数 | 差值 >0.10 |",
      "|---|---:|---:|---:|---:|---:|"]
    for panel,r in exposure.items():
        e=r["exposure"]
        counts="/".join(str(e.get("id_"+k,0)) for k in ("train","val","test"))
        lines.append(f"| {NAMES[panel]} | {counts} | {e.get('absent_exact_id',0)} | {r['labels_joined']} | {fmt(r['difference_median'])} | {r['exceeding_0_10']} |")
    lines += ["",
      "【已直接核查】 官方公开测试表含材料 ID 和标量。交集显示标签并非可简单拼接。训练 CSV 未提供逐行材料 ID，未将它按位置强行拼接。清单外只表示没有同名材料号，未证明没有几何等价体、旧 ID 或近似结构。未证明协议相同的标签不能用于同组成因果结论。",
      "",
      "【由数据推断】 形成能科学门失败。即便某一快照分层的预测误差达标，逐任务一致性与训练暴露仍是单独前提。P0 与 ALIGNN 共享材料数据库的部分统计结构，预测一致不能代替真实形成能。带隙不用于本轮放行。",
      "",
      "## 带隙旁证",
      "",
      "| 层 | 覆盖 | 真实零带隙 | MAE eV | Spearman |",
      "|---|---:|---:|---:|---:|"]
    for q in gap:
        if q["panel"] in NAMES:
            lines.append(f"| {NAMES[q['panel']]} | {q['n_finite']}/{q['n_requested']} | {q['zero_label']} | {fmt(q['mae'])} | {fmt(q['spearman'])} |")
    lines += ["",
      "没有将 HTS 旧带隙代理与这一 MP18 版本混用。既有 QE PBE 三例作为单独技术对照，见数据报告。其他独立模型的形成能未获可比元素参考与任务来源，故没有补入形成能结果。",
      "",
      "[逐 CIF 推理结果](../evaluators/alignn_rows.jsonl) · [模型身份](../evaluators/alignn_runtime_identity.json) · [完整配对指标](../evaluators/alignn_same_CIF_metrics.csv) · [目标窗](../evaluators/alignn_same_CIF_windows.csv) · [误差分层](../evaluators/alignn_subgroups.csv) · [带隙](../evaluators/alignn_gap_diagnostics.csv)"]
    write("P76_independent_evaluator.md", lines)

    lines = ["# 同组成结构属性测试","",
      "【已直接核查】 沿用 P65 双向三维等价筛除与固定容差，按约分组成聚类，在对应同一 CIF 的快照标签上比较。相同组成的 Ridge 本身恒定。排除零差，平局计 0.5，按组等权，组 bootstrap 2,000 次。下表给出该档案中的排序信号。",
      "",
      "| 面板 | 评价器 | 最小标签绝差 eV/atom | 组成组 | 对数 | 准确率 | 95% CI | Kendall τ | Spearman | 差值 MAE |",
      "|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for q in all_rank:
        if q["panel"] not in (LOCAL,EXTERNAL,EXTERNAL+UNSEEN) or q["method"] not in ("Composition_Ridge","P0","ALIGNN_eform"):
            continue
        ci = json.loads(q["ranking_ci"]) if q["ranking_ci"] else None
        row=[NAMES[q["panel"]],q["method"],q["min_abs_dy"],q["groups"],q["pairs"],fmt(q["ranking_accuracy"]),
             f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "—",
             fmt(q["mean_group_kendall"]),fmt(q["mean_group_spearman"]),fmt(q["pair_difference_mae"])]
        lines.append("| "+" | ".join(row)+" |")
    lines += ["","【由数据推断】 某些同组成不同 CIF 的快照差值具备可预测性。参考态、+U、能量校正或结构对应未核实，不能将观察值归因给真实同组成相对形成能，更不能把排序测试当作生成器可控性证据。满足预设严格标签合同的组为零，A4 因此阻塞。",
              "",
              "[全门槛与全模型](../evaluators/alignn_same_CIF_rank.csv) · [P65 等价筛除](../../P65_evaluation_reliability_audit/p0_validation/holdout_admission.csv) · [原始对照](../../P65_evaluation_reliability_audit/reports/P65_same_composition_ranking.md)"]
    write("P76_same_composition_property_test.md", lines)

    experiments = [dict(stage="P76-A",arm=r["method"],panel=r["panel"],status="SNAPSHOT_DIAGNOSTIC",n=r["requested"],finite=r["finite"],
                        metric="formation_energy_MAE_eV_atom",value=r["mae"],gpu_h=0) for r in met]
    experiments.append(dict(stage="P76-B",arm="BSP_CPU",panel="native_v4.0.2_synthetic_and_static",status="PASS",n=16,finite=16,
                            metric="contract_tests",value=16,gpu_h=0))
    experiments.extend(dict(stage="P76-D/E",arm=p,panel="formal_run",status="A_STOP_OR_CONDITIONAL_ARM_LOCKED",n=0,finite=0,
                            metric="no_formal_metric",value=None,gpu_h=0) for p in ("A0","A0_T108","A1","A2","A3","A3_Shuffled","A4"))
    from benchmark import write_table
    write_table("reports/P76_experiment_summary.csv", experiments)


if __name__ == "__main__":
    main()
