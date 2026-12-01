# P12 环境报告

compute-1 已在 P12 独立目录加载开源 Quantum ESPRESSO 6.7 和 Open MPI 4.1.2。MPI 本机回环计算与六元素 SSSP Precision 1.3.0 PBE 赝势通过工程实测。检查点来自 P11 原始输入。使用 8 个同插槽不同物理核，MPI 之外每进程线程数限制为 1。P12 无 GPU 计算、MatterGPT 运行或新增 MLIP 预测，系统环境保持隔离。

[环境审计](../audit/DFT_Environment_Audit.md) · [并行测试](../audit/CPU_Parallel_Audit.md) · [赝势审计](../audit/Pseudopotential_Audit.md) · [结构身份](../audit/Source_Structure_Audit.md) · [阈值与哈希](../audit/technical_contract.sha256)
