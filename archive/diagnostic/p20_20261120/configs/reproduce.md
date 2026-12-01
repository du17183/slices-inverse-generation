# 复现与身份

本阶段 A/B/C 和证书复验均在 compute-2 CPU 完成。解释材料和冻结归档的哈希核对可从共享路径读取，不需 CUDA。科学配置、输入 SHA、并行运行的日志和返回码都在同一交付树。

1. 将 P2.0 的 `configs/` 与 `src/` 复制到同一父项目下的**新目录**，在新目录创建 `logs/` 和 `results/p20/`。已有归档结果目录留作原始证据。
2. 使用已存在的 ALM CPU Python 和 P1.6 数据读取工作副本。核对上游 SLICES commit `94ef8e079b69c37138159805e3c701b8df87a5d7`。工作副本和版本见 [历史归档核验](../logs/previous_archive_verify.log) 和 [运行环境](../logs/runtime_identity.log)。脚本不加载 NequIP 模型。
3. 从新目录依次运行 `bash configs/run_A.sh > logs/A_cpu.log 2>&1`、`bash configs/run_B.sh > logs/B_cpu.log 2>&1` 和 `bash configs/run_C.sh > logs/C_cpu.log 2>&1`。各步在先验和输入核验失败时停止。
4. 执行 `source configs/env.sh`，再执行 `"$PY" -B src/verify_delivery.py`。它复验本地落盘 CIF、图证书、数据分割和新轨道分层表。
5. 有界的图同构搜索会以时间耗尽或候选数耗尽报告未判定。复现时保留这种差异，不能当作新等价证书。CIF 写出和 gzip 容器的文本头、时间字段可能产生字节差异，文件 SHA 用来识别本次证据，而证书及输入 CIF SHA 用来核验实质。

[完整协议](user_protocol.md) · [锁定配置](preregistered.md) · [输入 SHA](input.sha256) · [B 搜索规则](B_search_contract.md) · [C 构造规则](constructive_protocol.md)

根 SHA 清单覆盖报告、科学产物、日志、配置和源码。可重建的 runtime 缓存独立于交付。
