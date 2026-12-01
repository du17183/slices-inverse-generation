# 因果性、初始化、原生十字对照

四个原型使用同一原始权重，每个原始张量逐位一致。关闭模块回到原始函数。PRA 程序初始化只混入约 4.54e−5 的指针概率，其他三个新增投影初始化输出为零。训练走 BF16 autocast，概率混合和 CE 运算使用 FP32。

- [CPU PRA](../manifests/cpu_PRA.json) · [CPU HET](../manifests/cpu_HET.json) · [CPU FEPT](../manifests/cpu_FEPT.json) · [CPU PSCT](../manifests/cpu_PSCT.json)。
- [CUDA PRA](../manifests/cuda_PRA.json) · [CUDA HET](../manifests/cuda_HET.json) · [CUDA FEPT](../manifests/cuda_FEPT.json)。
- [真实模型 415 位置](../manifests/actual_415_contract.json)覆盖相同长度下的非零模块、数值与事件写入。四臂 CPU full–KV 最大误差小于 9×10⁻⁶。三个实际 GPU 臂另用真实前缀后缀替换、全长 KV 静态合同和混合精度反传。
- 已见前缀的节点数、事件边界和端点阶段与原生 State 比较。原始 C2 生成使用冻结 decoder，并与 C0 各自留痕。C2 合法概率在留出前缀计算，模型不生成或消费外部合法集。
- 预备 CPU 测试首次因导入不存在的 GPTConfig 名称失败，保留源和日志。修订测试使用官方 MatterGPTConfig 并显式选择原 SDPA。未修改历史模型或解析器。
