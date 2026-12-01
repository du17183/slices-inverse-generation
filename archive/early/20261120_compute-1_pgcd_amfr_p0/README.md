# SLICES / MatterGPT P0｜compute-1 GPU3、GPU4

**PGCD 前缀安全 PASS、正式生成 BLOCKED。AMFR 完成 500 输入，当前规则 STOP。** AMFR 在 400 个验证样本中保持 390 个合格端点，但总工作量比原生完整臂增加了 0.57%。GPU4 保守记账 0.5500 GPU·h，退出后确认释放。GPU3 未初始化 CUDA。

- [PGCD P0 报告](reports/PGCD_P0_Report.md) · [逐前缀及分臂结果](pgcd/results/prefix_gate.json) · [作者权重与本地资产身份](audit/checkpoint_manifest.json)
- [AMFR P0 报告](reports/AMFR_P0_Report.md) · [逐材料配对 CSV](amfr/results/endpoint_pairs.csv) · [500 输入及全部返回、失败和异常](amfr/profiling/full_det_stage3.jsonl) · [资源台账](amfr/results/decision.json)
- [综合分析与八项问题](reports/Combined_Analysis.md) · [GO / STOP](reports/GO_STOP_Decision.md)
- [GPU 环境](audit/gpu_inventory.json) · [Python 与固定源码](audit/environment.json) · [输入数据](audit/dataset_manifest.json) · [复现与失败记录](audit/reproduce.md) · [SHA256 清单](FILES_SHA256SUMS)

原始项目为 SLICES v4.0.2，提交 94ef8e079b69c37138159805e3c701b8df87a5d7。训练、DFT 和联合实验未执行。首次 GPU 冒烟、CPU 补充分项测量的首次启动失败及首次报表列名错误均留档。
