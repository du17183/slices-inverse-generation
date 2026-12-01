# P12 四结构 CPU DFT 技术试跑

**CONDITIONAL GO。** Si、NaCl、BaS 技术合同通过，AgS 尚未通过。先保留三个结果，需单独审计 AgS。 四案中有 3/4 个结构通过本轮合同。完整作业计时实测 **10.9344 CPU·h**（37 个作业），另有超时作业采样下界 1.9815 CPU·h，作业墙钟合计 101.07 分钟。GPU 使用为 0。

- [环境与赝势](reports/P12_Environment_Report.md)
- [四案结果与 AgS](reports/P12_Technical_Pilot_Report.md)
- [数值收敛](reports/P12_Convergence_Report.md)
- [CPU 成本与 A20/354 场景](reports/P12_Cost_Report.md)
- [GO/STOP 与后续计划](reports/P12_GO_STOP_Decision.md)
- [逐案 DFT](results/DFT_Results.csv) · [历史代理比对](results/MLIP_DFT_Comparison.csv) · [逐任务核时](results/CPU_Cost.csv)
- [P11 完整性复核](audit/P11_protection.post.sha256check) · [P12 文件 SHA256](FILES_SHA256SUMS)

复现使用冻结的 [计算合同](audit/technical_contract.md)、[软件包清单](audit/package_lock.tsv)、[六套 UPF 身份](audit/pseudos.json) 和四个原始 CIF。入口是 [并行测试](src/benchmark.py) 与 [四案例脚本](src/workflow.py)，按 [CPU 环境设定](src/qe_env.sh) 固定本机 MPI。新复跑须使用一个独立目录与新的证据账本。每个目录保留 QE 实际输入、输入几何、原始 stdout/stderr、GNU time、XML 与 JSON 状态。
