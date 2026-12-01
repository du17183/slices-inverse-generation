# compute-1 环境和设备合同

按用户后续指定，在 `@PROJECT_ROOT@` 建立独立项目。compute-1 有 8 张 H20（每张 97,871 MiB），驱动 580.178.04。主机 180 个逻辑 CPU，检查时可用内存约 1.4 TiB，数据盘约 966 TiB。系统 Python 3.10.12，pip 22.0.2，环境 PATH 没有 nvcc。CUDA 运算由 Torch 自带 12.8 runtime 提供。

使用项目自己的 `environment/.venv` 与 `environment/.alignn` 两个 Python 环境。它们通过本地只读依赖路径复用 ALM 和 Env-A 的库文件，解释器、输入缓存、脚本运行和输出路径在本项目内隔离。现有环境不需要改装。训练框架为 Torch 2.9.0+cu128，ASE 3.29.0，NequIP 0.17.1，pymatgen 2025.6.14。ALIGNN 保留既有 CPU 的 Torch 2.2.1、ALIGNN 2024.12.12 依赖组合。

物理 3、4 卡各进程单卡可见。每次开始记录 UUID、显存、使用进程，按固定 split 和模型源 SHA 启动。工程过拟合 FP32、正式训练原生 FP16 AMP 和 FP32 checkpoint，TF32 关闭。采样走同一原生自回归数学，CPU 重构单线程工人从本地 OAM 权重缓存读取。正式结果包含逐次环境、开始结束、运行参数和 PyTorch 显存峰值。

[包与解释器记录](../environment/versions.json) · [阶段启动器](../scripts/gpu_run.sh) · [逐作业资源快照](../logs/) · [本地权重与输入身份](../configs/inputs.sha256)
