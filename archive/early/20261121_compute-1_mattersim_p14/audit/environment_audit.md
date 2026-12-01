# P14 运行环境

compute-1 的物理 GPU 3 为 NVIDIA H20，UUID `GPU-REDACTED`，驱动 580.178.04，显存 97,871 MiB。启动前 GPU 3 与 GPU 4 均为 0 MiB、0% 利用率，无已列计算进程。GPU 4 只做启动前管理面状态查询。P14 CUDA 作业只暴露 GPU 3，设备内索引为 cuda:0。每次 GPU 工作检查物理 UUID 和进程表，CPU 工作屏蔽 CUDA。

主机在线逻辑 CPU 180，任务启动后 CPU 亲和性 180。预检时内存可用约 1.4 TiB，磁盘可用约 966 TiB。CPU 正式弛豫为 4 个低优先级进程，每进程 1 线程，保存进程 RSS、CPU 时间和主机可用内存。

主解释器为 `@WORKSPACE@/alm/.venv/bin/python`，Python 3.10.12、MatterSim 1.2.3、Torch 2.9.0+cu128、torch-geometric 2.8.0.post1、ASE 3.29.0、NequIP 0.17.1、pymatgen 2025.6.14、NumPy 2.2.6。ALIGNN 复用 P13 的 Env-A CPU 解释器。ALM HEAD 为 `a7cb7f67708ce321b4d2127a81ab58f84cb7bab4`，历史 SLICES 源码身份 `94ef8e079b69c37138159805e3c701b8df87a5d7`。P14 独立源文件使用 SHA 锁定。

[主机和板卡预检](resource_preflight.log) · [包版本](environment_versions.json) · [运行源锁](formal_source_lock.sha256) · [正式 GPU 预检](1m_gpu_preflight.json) · [CPU 进程监控](../performance)
