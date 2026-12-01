# 历史 Checkpoint 核对

【已直接核查】P46 同曝光 MLE=M1 与 K=2=M3，使用 Seed 42/43/44 各自的固定终点 step 2000。三对共享同一 P17 初始化 `ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e`，同一 Seed 的数据顺序 SHA、初始 H1 NLL、训练 RNG 及 NTP Token 曝光一致。训练参数来自 `train46.py`、`train45.py`、正式配置与每步更新日志。固定 AdamW fused，学习率 0.0001，β=[0.9, 0.95]，矩阵 decay=0.1，全局裁剪 1.0，batch 32，2000 步，BF16 autocast。无 warmup 或调度器。保持 183 词表、415 窗口、one-hot 晶系和形成能条件。统一检查点按先定步数选取，近似等活跃运行时间 M3T 不参与 P55 配对。

| Seed | 臂 | 最终权重 SHA256 | 参数数 | 训练 RNG | H2 初始化 RNG | NTP Token | H2 Token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | M1 | 8fe1aac809b2990b5c3f6b685f1273e26d44f30207d9f5be6a364012cb7f3f58 | 51370496 | 45042 | None | 9266069 | 0 |
| 42 | M3 | 255ba6b7ba3f53b73b5db9fbc19ef11fea4a2b3b129eef31a4ddbae8d65cd22c | 54522880 | 45042 | 450423 | 9266069 | 9202069 |
| 43 | M1 | d091b5a2a4465ae6e4da1173d1a55ebb53f695b53790d7f9ccd6d12103a0dbf3 | 51370496 | 46051 | None | 9269183 | 0 |
| 43 | M3 | 3548f8ae98f80abb353a995e05cddfa3c9063fe336486cc2159fc0a7287b67f8 | 54522880 | 46051 | 451432 | 9269183 | 9205183 |
| 44 | M1 | ffb016a7114f82f7ffa1ebc8a20835bb4c2a7ab755ae98d54e4625e716e09d7f | 51370496 | 47060 | None | 9266706 | 0 |
| 44 | M3 | cbba403cc4670aa67b4ebeec74da91de6de38a9820faed4baf29d7b47c2c0659 | 54522880 | 47060 | 452441 | 9266706 | 9202706 |

H2 有独立 causal Block，使用冻结共享 LM 读出，但 H1 不调用 H2。M3 新增头及其 dropout 消耗改变训练后续 RNG 状态。共同起点与同曝光可比，冻结训练对估计的是完整的标准 K=2 训练干预，不能从冻结 Checkpoint 单独归因优化路径或随机性各自贡献。

| Seed | 臂 | P46 BF16 NLL | P55 CPU FP32 NLL | FP32−BF16 |
| --- | --- | --- | --- | --- |
| 42 | M1 | 1.949309 | 1.949082 | -0.000227 |
| 42 | M3 | 1.643720 | 1.643610 | -0.000110 |
| 43 | M1 | 1.932863 | 1.932939 | 0.000076 |
| 43 | M3 | 1.629765 | 1.629526 | -0.000239 |
| 44 | M1 | 1.933719 | 1.933583 | -0.000136 |
| 44 | M3 | 1.632901 | 1.632898 | -0.000003 |

原 P46 Checkpoint 不变。P55 由完整冻结前缀前向恢复的 FP32 logits 和历史 BF16 NLL 单独列出，绝不改写旧 NLL。

[逐权重 CSV](../data/historical_checkpoint_sha256.csv) · [P46 训练设计](../../P46_mtp_k2_replication/reports/P46_training_design.md) · [P46 训练入口](../../P46_mtp_k2_replication/src/train46.py)
