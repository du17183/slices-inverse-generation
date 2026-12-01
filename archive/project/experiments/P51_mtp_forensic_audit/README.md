# P51 MTP 数值与等时专项复核

2026 年 11 月 25 日。统计复核在 compute-2 使用 CPU 完成。P50 封存判定为 STOP。

|方向|P51 决定|依据|
|---|---|---|
|TOP|CONDITIONAL GO，仅建议一次固定窗口、精度单变量 Pilot|训练集 251,575/267,455 个首分并列全部来自 FP16。FP32 恢复整数距离的排序。历史模型的排序头 logits 缺失，尚不能判断修复会不会改善生成。|
|MuToR R5_clock|STOP，暂不扩展独立训练 Seed|第 839 步近似等时。相对 W3，C0/C2 合理唯一 +0.8/+2.6 pp，均低于冻结的 +3 pp 门槛。C2 的代理误差退化在共同覆盖分析中仍存在。|
|LightMTP-C|归档|历史非坍塌检查通过，但等时 L4 的 H1 和 C2 新颖性未通过护栏。|

28 个固定权重评估单元共 14,000 条历史请求，每单元 500 条，保留 50 个配对请求组及全部失败记录。请求级置信区间只适用于训练 Seed 42。属性结果来自冻结形成能代理。没有新训练、生成请求、DFT 或 GPU 工作。

## 报告

- TOP 的[精度审计](reports/P51_TOP_precision_audit.md)、[分层并列](reports/P51_TOP_tie_analysis.md)、[目标信息量](reports/P51_TOP_target_information.md)与[作者实现对照](reports/P51_TOP_implementation_difference.md)。
- MuToR 的[计时分解](reports/P51_MuToR_training_clock_audit.md)、[R5_clock 结果](reports/P51_MuToR_R5_clock_reaudit.md)、[形成能代理](reports/P51_MuToR_property_audit.md)与[训练外结构和信息通路](reports/P51_MuToR_novelty_audit.md)。
- [LightMTP](reports/P51_LightMTP_reaudit.md)、[多维 Pareto](reports/P51_cross_method_pareto_analysis.md)、[统一结果 CSV](reports/P51_unified_experiment_summary.csv)、[未来机制与准入](reports/P51_next_research_decision.md)、[25 问最终判定](reports/P51_decision.md)。

## 数据与复算

- [P51 任务原文](data/protocol.txt)。输入身份分列于 [TOP 输入](data/inputs_top.csv)、[复算输入](data/inputs_reassessment.csv)和[报告输入](data/inputs_reports.csv)。P50 清单中涵盖的已消费文件逐项核验。上游其他档案记录本次读入 SHA，加载权重另对照原始身份。
- [V0/V1/V2 张量定义](data/TOP_target_archive.md)、[训练目标](data/TOP_A_train_targets.npz)、[验证目标](data/TOP_A_val_targets.npz)、[ListNet 数值测试](data/listnet_numeric_test.json)。距离、角色和窗口分表位于同一目录。
- [逐请求结果](data/P50_request_rows_verified.jsonl.gz)、[身份检查](data/identity_checks.json)、[计时账本](data/active_clock.csv)、[训练配置和硬件档案](data/P50_execution_inputs.json)、[重抽差值与区间](data/r5_contrasts.json)、[共同覆盖代理](data/common_support_property.csv)、[组成与晶系分层](data/property_strata.csv)。统一表的 `status_failures` 指未达到合理结构条件的请求总数，包含结构出来但被排除的情况。
- [Pareto PDF](figures/P51_generation_pareto.pdf)、[SVG](figures/P51_generation_pareto.svg)、[PNG](figures/P51_generation_pareto.png)、[TIFF](figures/P51_generation_pareto.tiff)和[支配关系](data/pareto.json)。图只编码 C0/C2 的合理唯一结构率，完整目标及未记录墙钟的处理见 Pareto 报告。
- [SHA256 清单](SHA256SUMS)。清单不含运行器生成的临时缓存。

compute-2 预检可读取冻结归档。主机有 180 个逻辑 CPU，本次科学计算限制线程为 1。启动记录显示可用内存约 1.2 TiB，共享挂载可用约 964 TiB。根分区无可用空间，脚本将临时文件与依赖缓存留在 P51 输出树。spglib 检索有内部诊断输出，已存端点的最终类别未出现未知项，见 [CPU 日志](logs/reassessment.log) 和身份检查。

在 compute-2 上从 P51 目录复算时，先执行 `source src/env.sh`，然后运行以下入口。这些入口会重写 P51 内的对应派生数据。

```bash
"$P51_PY" src/top_precision.py
"$P51_PY" src/target_loss51.py
bash src/remote_cpu.sh
PYTHONPATH="$P51/src/figure_qa:$PYTHONPATH" "$P51_PY" src/pareto51.py
"$P51_PY" src/reports51.py
```
