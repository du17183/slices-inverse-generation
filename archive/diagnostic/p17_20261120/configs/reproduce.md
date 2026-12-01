# 执行入口与保护范围

上游 SLICES 4.0.2，commit 94ef8e079b69c37138159805e3c701b8df87a5d7。实际读取 P1.6 的晶格基返回码独立补丁路径，原生 GFN-FF 数学未改。检查点只读取种子 43/44/45 的既有 FP32 权重。环境为共享可读取的 ALM .venv，Python 3.10.12、torch 2.9.0+cu128、SciPy 1.15.3、NumPy 2.2.6、pymatgen 2025.6.14、spglib 2.7.0、ASE 3.29.0。不安装新依赖。

在 compute-2 本目录依次执行下面三个入口。A 的 CPU 解码和 B–E 自动等待前置完成。入口默认要求新输出目录并留存状态，封存后的产物不直接覆盖。

    bash configs/run_A_gpu.sh
    bash configs/run_A_cpu.sh
    bash configs/run_geometry.sh

A 启用 GPU0 的固定 UUID。两臂采用相同的 P1.6 因果缓存，逐模型 80 条 token 路径通过原生对照。解码 CPU 多进程限制每进程单线程。B–E 用 CPU，CUDA 不可见。B 重用 44 个档案快照，单点补齐物理读数。C/E 只运行有新需求的原生局部拟合作业和候选求解。P1.6 不被重新解码。

正式判定读 configs/decision_rules.md，C–E 的技术合同见 configs/pilot_rules.md。原始 SLICES/目标、全部请求、样本筛选、中间结构和失败路径保存在 results/p17。设备证据和调度回执保存在 logs。可运行 SHA256 校验和 src/test_geometry_contract.py。

实际运行中，首次几何入口在 B 输出前出错。修复后用 configs/run_geometry_resume_B.sh 只继续 B–E。G3 的包装器参数错误经 CPU 回归验证后，用 configs/run_G3_repair.sh 仅重跑 G3。A 及 G0/G1/G2/T0–T3 原结果保留。详见 [恢复记录](recovery_note.md)。

最终核验用 src/complete_delivery.py。在新分析中使用 logs 和 results 下的原始数据，FILES_SHA256SUMS 可以直接由项目目录用 sha256sum -c --quiet 校验。散列覆盖科研输入锁、结果、代码、日志和报告。可重建缓存不作为结果归档。
