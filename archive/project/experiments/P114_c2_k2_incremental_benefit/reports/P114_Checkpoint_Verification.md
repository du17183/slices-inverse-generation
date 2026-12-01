# P114 检查点核验

**PASS。** 12 个权重文件重新计算 SHA256，与 P93 原档案、P113 锁和推理账本逐个一致。各 seed 的四臂共享初始化主干在 P113 step 0 测试中已逐位核验。训练输入冻结为 D20000，所有比较同 seed 共用 tape、数据划分、更新数、优化器及主任务曝光。C2、语法、词表和 P113 运行入口文件一并绑定。历史 GPU 以 B2、FP32 运行，width 20、window 415、T=.9、k=50、p=.9；缓存等价探针最大误差 5.72e-06。[权重与配置](../data/checkpoint_verification.csv) · [P113 起点审计](../../P113_pra_k2_d4_triple_combination/manifests/historical_initialization_check.json)。

| 训练 seed | 模型 | 步数 | 主 Token | 辅 Token | P113 候选 | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 9301 | MLE | 2000 | 9203010 | 0 | 832 | `f3714a035ae043cdc678cd1d0579df5e3428f235eb08acc64dcdc170bb14d191` |
| 9301 | K2 | 2000 | 9203010 | 9139010 | 832 | `93525ac4bc3f22f909c1a7ed14b3e93499d82c7268896c64c194ccdc177b5bfe` |
| 9301 | PRA | 2000 | 9203010 | 0 | 832 | `644721cd2f6084b2e53aed3474131804c552965b371cae4e23008a2b50f8fe08` |
| 9301 | PRA-K2 | 2000 | 9203010 | 9139010 | 832 | `3c17b16caa0ac80f3149f0f40f0db08996dbff062a9475fbdf600fb069395baa` |
| 9302 | MLE | 2000 | 9201316 | 0 | 832 | `1b95d126190f9a5f8b417def2bcb6c4367aaffbaaef0caf708b0fee2bd4ab5aa` |
| 9302 | K2 | 2000 | 9201316 | 9137316 | 832 | `017a68ee57d6dc4cd2d72c123015a2b1d73c0310b2e9a4ad15388084c714f586` |
| 9302 | PRA | 2000 | 9201316 | 0 | 832 | `e3d98973039385f4266b2753bb0092b9fe2fc6b85441323f58105488bbbab204` |
| 9302 | PRA-K2 | 2000 | 9201316 | 9137316 | 832 | `50f58aabac3cb39d231405b6e5c2d16a11e639b38b87d0c1e3833cc60523b93f` |
| 9303 | MLE | 2000 | 9202382 | 0 | 832 | `3cadb0e96d8c769139e777bc3e955784bce8b60dfb31bcf50eaa6ccbe33d877c` |
| 9303 | K2 | 2000 | 9202382 | 9138382 | 832 | `3d552157e29cdc3c3c069524de86df9fabf7da7bb71aece7a8735db23dbc8df5` |
| 9303 | PRA | 2000 | 9202382 | 0 | 832 | `776147ef8274ec4ff9652ef1e48fca888326cda339026739f1b5322866100389` |
| 9303 | PRA-K2 | 2000 | 9202382 | 9138382 | 832 | `f2d1daf197a312d36d2990df0d09fff80de5e4cf0cc6921584f6ad2c23256841` |

[源文件 SHA 锁](../manifests/source_identities.json) · [C2 端点回放](../manifests/replay_verification.json)。
