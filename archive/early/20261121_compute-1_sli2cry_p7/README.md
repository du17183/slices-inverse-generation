# P7 · SGAL

**STOP 本版 SGAL。** 解析梯度的数学核查通过，P6 异常被定位为可行鞍点。带质量和硬截断保护的版本在困难结构上需要过多原生回退，整段典型加速消失。[最终判定](reports/P7_GO_STOP_Decision.md)

- **根因。** 原生、解析、独立数值各复跑 5 次。解析与独立数值都到 34.43739，高于原生 30.55250，存在可行负曲率约 −6.21。全部原轨迹未检测到 LJ 截断跨界。[根因](reports/P7_Root_Cause_Report.md)
- **保护。** 保存鞍点附近的负曲率逃逸能改善原目标，但从原 x0 的完整护栏臂未达到收敛，B5 通过付费原生回退恢复。40 个独立困难结构的 80 个光滑梯度验证通过。[梯度](reports/P7_Gradient_Report.md) · [六臂质量](reports/P7_Geometry_Quality_Report.md)
- **成本。** B5 回退 15/48 与 27/40。真实 Stage 1+2 配对中位 1.034× 与 0.999×。保存全部失败、标签、最短周期接触、键长/角残差、原生和参考匹配。[速度](reports/P7_Performance_Report.md)

全程只用 compute-1 CPU，未进入 Stage 3 势优化。未开展 200–500 个结构的扩展队列。[P6 审计](audit/P6_Reproduction.md) · [环境](audit/environment.json) · [算法](sgal/algorithm.md) · [锁与阈值](calibration/threshold_lock.json) · [SHA256](FILES_SHA256SUMS)

复查从 [CPU 配置](sgal/configs/cpu_env.sh) 加载现有解释器。根因入口为 [root_cause.py](sgal/src/root_cause.py)，六臂入口为 [evaluate_arms.py](sgal/src/evaluate_arms.py)，整段复跑为 [integrated.py](sgal/src/integrated.py)，[assessment.py](sgal/src/assessment.py) 由冻结原始日志生成表格。以上入口使用独立输出目录，复制运行时应改用新目录以保留本次证据。

