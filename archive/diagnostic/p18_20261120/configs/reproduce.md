# P1.8 执行与身份

从本目录在 compute-2 使用冻结的依赖版本，执行 A、B、CD、finalize。所有入口屏蔽 CUDA，假定本目录是空的科研结果目录，拒绝覆盖端点数据。正式封存目录用于复核。前三个入口与最终报告前处理如下。

    bash configs/run_A.sh
    bash configs/run_B.sh
    bash configs/run_CD.sh
    bash configs/run_finalize.sh

A 用固定的原始及 Reserve 归档，Python 在原生目标拟合之前截取调用参数后退出。全部 B0/T0 的 S1 从归档读取。B/D 的新算法仅对现有 S0 做 CPU 拟合和 NequIP 单点。分别用 10、12 个单线程 worker。B 与 D 的 12 条工程先导属于原锁定样本，全部保留。B 另外在 12 个适用样本运行早/晚两种探索日程，其中 6 个为生成样本。C 使用 12/4/4 个独立划分的原始 CIF。附加 120 个旧 S0 的覆盖检查不补入任何拟合结果。

P1.7 的权重与配置 SHA 见 checkpoints.sha256，引导/边函数、势资产、源码 SHA 见 dependencies.sha256。实际 Git HEAD 94ef8e079b69c37138159805e3c701b8df87a5d7。本轮未加载生成 checkpoint，只读验哈希。依赖沿用 @WORKSPACE@/alm/.venv，不做新安装。环境与缓存隔离配置在 env.sh。

最终校验覆盖 120 个 S0/S1、29 个轨道见证、744 条 B 分配、720 条 D 分配、原始 20 个 CIF 及已知失败。已生成的 SHA256 清单在目录内可用 sha256sum -c --quiet FILES_SHA256SUMS 核对。可重建运行时缓存不归入研究结果。
