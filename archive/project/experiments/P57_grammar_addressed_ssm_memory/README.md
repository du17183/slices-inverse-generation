# GA-SRM · P57-A

**GO。H20 工程门通过，可以申请 P57-B 单 Seed Pilot。** compute-2 物理 GPU 0，UUID `GPU-REDACTED`，4 次累计持卡 107.25 秒，0.029791 GPU·h。

CPU 检查了 P46 原有的 1500 条 C2 Token 轨迹。关闭时原模型逐位相同。SSM、Node Memory、事务、不同长度的批内隔离和因果验证详见决策表。H20 正确性 PASS，硬性能门 PASS。P50 单步开销增加 10.5%–14.8%（相对同缓存路径）。本轮无训练、无新 SLICES、无重构和 DFT。

[判定详情](reports/P57A_decision.md) · [合同](configs/contract_basis.md) · [输入 SHA](manifests/frozen_inputs.json) · [CPU 结果](data/cpu_tests.json) · [GPU 日志](logs/gpu_attempt_003.log) · [SHA256 清单](SHA256SUMS)

## 完整交付

- [P57A_interface_audit.md](reports/P57A_interface_audit.md)
- [P57A_node_memory_protocol.md](reports/P57A_node_memory_protocol.md)
- [P57A_architecture_implementation.md](reports/P57A_architecture_implementation.md)
- [P57A_module_unit_tests.md](reports/P57A_module_unit_tests.md)
- [P57A_baseline_identity.md](reports/P57A_baseline_identity.md)
- [P57A_memory_read_write_audit.md](reports/P57A_memory_read_write_audit.md)
- [P57A_reference_distance_coverage.md](reports/P57A_reference_distance_coverage.md)
- [P57A_ssm_cache_equivalence.md](reports/P57A_ssm_cache_equivalence.md)
- [P57A_memory_incremental_equivalence.md](reports/P57A_memory_incremental_equivalence.md)
- [P57A_c2_branch_rollback.md](reports/P57A_c2_branch_rollback.md)
- [P57A_batch_isolation.md](reports/P57A_batch_isolation.md)
- [P57A_eos_reset_audit.md](reports/P57A_eos_reset_audit.md)
- [P57A_h20_kernel_benchmark.md](reports/P57A_h20_kernel_benchmark.md)
- [P57A_latency_analysis.md](reports/P57A_latency_analysis.md)
- [P57A_memory_cost.md](reports/P57A_memory_cost.md)
- [P57A_causal_information_audit.md](reports/P57A_causal_information_audit.md)
- [P57A_parameter_accounting.md](reports/P57A_parameter_accounting.md)
- [P57A_memory_scaling.md](reports/P57A_memory_scaling.md)
- [P57B_training_preregister.md](reports/P57B_training_preregister.md)
- [P57A_decision.md](reports/P57A_decision.md)
- [P57A_experiment_summary.csv](reports/P57A_experiment_summary.csv)

## 复跑边界

CPU 在 compute-2 使用既有环境、`source src/env.sh`、`CUDA_VISIBLE_DEVICES='' "$P57_PY" tests/contracts.py`。GPU 脚本 `src/run_h20.sh` 核验 CPU 锁后仅可选择已授权的 0/5 中一张，历史已有消费后拒绝直接覆写复跑。补充取证或训练均需先确认原协议适用范围。失败回执、CPU/CUDA 快照及 stage-local Triton 缓存一并记录 SHA256。
