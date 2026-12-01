# 复现阻塞与处理边界

- 【已直接核查】FlowLLM 全流程未找到具备可认证公开下载入口的作者 LLM 和对应流权重，另需 LLaMA 许可。FlowMM 检查的公开 release 中未核验可用权重。两者状态 BLOCKED，不能用其他加权模型替换。
- 【已直接核查】现有隔离 Python 3.10 / torch 2.9.0+cu128，在 CPU 使用。首轮 Geoopt 0.5.0 与现有 SciPy 线搜索导入冲突。Geoopt 0.5.1 小范围隔离补齐后，官方 FlowMM 包仍缺 `igl`。对作者数学函数用精确源码定义执行，没有修改上游或共享环境。 
- 【已直接核查】CrystalFlow 初次拒绝 PyTorch 默认 weights-only 未认可的 metadata 全局和 CPU 依赖。按已验证 checkpoint 对七个已知数据类型做局部 allowlist，保留 weights-only，严格加载收到的 state_dict。补齐 PyXtal 和小依赖后官方 CPU 最小示例完成。所有导入失败与下载超时原样留存。
- 【已直接核查】官方两种 CSP 配置未提供任意周期整数边的固定入口。作者几何小例即使正常也不能满足这个门。
- 【无法核查】FlowLLM/FlowMM 论文尺度结果、原始训练环境的完整重建、下载权重的独立再分发许可等未确认。现有几何基准不存在同起点固定图学习对照。

[官方失败证据 001](../logs/official_cpu_attempt_001.log) · [FlowMM 数值导入日志](../logs/official_math_attempt_002.log) · [CrystalFlow CPU 结果](../data_audit/crystalflow_cpu_allowlist_v2.json) · [权重身份](P59_license_and_checkpoint_audit.md)
