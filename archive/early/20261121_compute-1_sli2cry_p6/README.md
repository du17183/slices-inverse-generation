# P6 · SLI2Cry Stage 2 几何优化

**CONDITIONAL GO。** 解析梯度显著减少了 Stage 2 的 CPU 求值次数，48 对样本的结构匹配保持，但有一个超过预设目标退化门槛的端点。保留 CPU 原型，暂不替换原生实现，也不进入 GPU 实验。[最终判定](reports/P6_GO_STOP_Decision.md)

- **500 个原生样本。** 498 到达 Stage 2 交接，495 进入求解器。GFN-FF helper 占 Stage 1+2 **50.28%**，L-BFGS-B 占 **43.10%**。额外差分目标执行占 L-BFGS-B **94.80%**。[基线 CSV](profiling/P6_Profiling_Baseline.csv) · [剖析](reports/P6_Profiling_Report.md)
- **48 对、六臂。** 解析梯度的求解和端点构造配对加速中位 **52.89×**。含 GFN-FF 的 Stage 1+2 重跑中位配对加速 **1.27× [1.13, 1.54]**。两臂原生端点匹配 48/48，参考 CIF 匹配均为 35/48。`mp-998786` 目标恶化 12.7%。[逐对结果](optimization/convergence.csv) · [整段计时](optimization/integrated_b0_b2.csv) · [质量分析](reports/P6_Optimization_Report.md)
- **正确性。** 解析、PyTorch AD 和混合各通过 190 个光滑点。另两个位置跨支路并单独留档。AD/混合低于手写解析速度，固定对角预条件多出一条原生端点不匹配。[梯度报告](reports/P6_Gradient_Report.md) · [推导](gradients/analytic_derivation.md)

源码入口在 [src](src/)，包括原生测量包装、解析/AD 实现、同起点试验、全段复跑、资源记录和汇总。按 [CPU 环境](configs/cpu_env.sh) 及 [预先写定的配置](configs/protocol.json) 复查时使用独立输出副本，原数据文件仅作输入。 [源码审计](audit/source_audit.md) · [输入身份](audit/git_manifest.json) · [SHA256](FILES_SHA256SUMS)

