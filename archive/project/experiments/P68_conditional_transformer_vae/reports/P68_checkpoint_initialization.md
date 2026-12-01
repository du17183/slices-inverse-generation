# Checkpoint 严格初始化

| 身份 | 文件 | SHA256 |
| --- | --- | --- |
| 训练共用 P17 | @PROJECT_ROOT@/experiments/P17_cross_attention/runs/eform/42/M1/model.pt | ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e |
| A0 | @PROJECT_ROOT@/experiments/baseline_eform_seed42/baseline.pt | 9ad96e171646421ddf61bed23ec85a90f61217054cc565aa5773df33901858ab |
| A5 | @PROJECT_ROOT@/experiments/baseline_eform_seed42/baseline.pt | 9ad96e171646421ddf61bed23ec85a90f61217054cc565aa5773df33901858ab |
| A4 | @PROJECT_ROOT@/experiments/P46_mtp_k2_replication/runs/seed_42/M3/step_2000/model.pt | 255ba6b7ba3f53b73b5db9fbc19ef11fea4a2b3b129eef31a4ddbae8d65cd22c |
| W3 | @PROJECT_ROOT@/experiments/P48_mtp_auxiliary_task_optimization/runs/W3/step_2000/model.pt | a5c2bef09cf528c8785bbcbe902fb553ef374f213d1d5df29146348f575b7ad4 |

所有 decoder 逐张量 strict load。A0/A5 历史 Frozen 与共同训练起点的张量不全相等，[运行前更正](../manifests/prelaunch_correction.md)。A4/W3 保留各自 K2 架构身份；在冻结 C0/C2 上用 next-token 解码。

三个训练方法的 Step0 和五个里程碑各自保存模型完整 state dict、SHA256 与验证读数。外部权重只读。
