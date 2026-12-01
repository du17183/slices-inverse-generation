# P1.9 执行与复验

固定 SLICES 4.0.2 / 94ef8e079b69c37138159805e3c701b8df87a5d7。CPU 使用 ALM 现有 .venv。锁定 spglib 2.7.0、pymatgen 2025.6.14、SciPy 1.15.3、NumPy 2.2.6、networkx 3.4.2。不需要模型前向、生成或训练。运行脚本在 compute-2；部分复核和补充映射可用相同环境 CPU。

在使用同层级冻结资产的新结果目录内依次调用下列入口，并运行补充脚本。结果目录保持独占，已有证据不直接重跑覆盖。

    bash configs/run_A_dataset.sh
    bash configs/run_A_compare.sh
    bash configs/run_B.sh
    source configs/env.sh
    "$PY" -Bu src/extra_orbit_evidence.py
    "$PY" -Bu src/analyze_perturbation.py
    "$PY" -Bu src/create_reports.py
    "$PY" -Bu src/verify_delivery.py

归档的 decode spanning-tree 镜像标签必须在边级判分前校正。首次尝试的源文件、位集、逐边数据与日志在 results/p19/B_attempt_001_unaligned，最终科学结果只用当前 run_B 的修复入口。参数及种子封存见 preregistered.md。可逐条用 raw 位集和 RNG 复验。S2 缺少目标镜像映射，整图和边级口径已经分开登记。

SRC and data 哈希包括 input.sha256、B_source.sha256、protocol.sha256 与完整 FILES_SHA256SUMS。P1.6–P1.8 冻结结果重核清单在 logs/previous_archive_verify.log。正式目录用 sha256sum -c --quiet FILES_SHA256SUMS 复核。仅略去可重建的运行时缓存。
