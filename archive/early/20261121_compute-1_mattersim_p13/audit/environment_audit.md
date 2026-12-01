# 执行环境

宿主 compute-1，180 个可见逻辑 CPU，审计时系统内存可用约 1.4 TiB、共享盘可用约 966 TiB。常规沙箱缺少 GPU 设备文件。校验 GPU 3 资源及执行四结构 GPU 任务使用同主机的宿主执行上下文。GPU 3 是 NVIDIA H20、UUID `GPU-REDACTED`、总显存 97871 MiB。物理编号 3 映射为进程内 cuda:0，CUDA 编译版本 12.8、驱动 580.178.04、compute capability [9, 0]。预检无其他计算进程，GPU 3 的采样记录和退出快照均已保存。

实际包版本 `{'mattersim': '1.2.3', 'torch': '2.9.0+cu128', 'ase': '3.29.0', 'numpy': '2.2.6', 'scipy': '1.15.3', 'pymatgen': '2025.6.14', 'spglib': '2.7.0', 'psutil': '7.2.2', 'nequip': '0.17.1'}`。MatterSim 公开 ASE Adapter 的应力接口保留原始梯度。模型用 FP32、TF32 关闭、无 autocast、batch=1。系数缓冲区证明以本机 MatterSim 1.2.3 与 1.1.2 真实安装源码为准。NequIP 和 ALIGNN 各用现有 CPU 路径，编译元数据显示两套 OAM 权重均为 float32。线程为一。缓存配置写入 P13 的运行目录。

安装包代码的可复核身份由版本和 SHA 记录。微软发布仓库提交是权重出处。与 ALM 或 SLICES 仓库的 commit 分别登记。附件 P12 名称与实际目录不同，本轮根据原报告和哈希清单恢复 `20261121_compute-1_mattergpt_p12`。P12 清单 16,621 个普通文件复核通过，P11 已复核；P6–P8 已读的覆盖说明另存于来源清单。

[环境 JSON](versions.json) · [GPU preflight](formal_gpu_preflight.json) · [GPU 释放](gpu_release_snapshot.csv) · [来源清单](source_manifest.json) · [固定协议](protocol.json)
