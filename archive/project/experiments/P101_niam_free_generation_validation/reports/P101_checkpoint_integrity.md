# P101 权重、源码与约束核验

三 Seed 的六份 P93 权重及九份 P100 已封存权重均经 SHA256 核对和 strict load。每个训练 Seed 内四个 PRA 衍生/原始臂共享同一 PRA-MLE 底座，三个训练 Seed 使用独立底座。P100 的 B0、NIAM 和同参数对照训练顺序 SHA、320 次更新与起始 Q/K 读取路径一致。K2 保持原生主头。

已验证 183 词表、原生连续形成能输入、固定晶系 one-hot、冻结 C2 和 P96 后端。15 个单元均通过独立完整前缀和 KV 路径对照，最大绝对 logits 差 9.54e-06，阈值 1e-4。用于流式推理的元素 ID、声明位置与 P100 归档约定一致。每条序列独有 20×96 槽数组，每次新声明写入对应槽，当前查询只能看到已声明节点。用修改未来 Token 的前缀回放检查因果隔离。保留原 Gate 参数、词表融合函数、采样温度和 C2。运行未训练任何模型。

| Seed | K2 完整 SHA256 | 共同 PRA 底座 SHA256 | B0 SHA256 | NIAM SHA256 | 同参数 SHA256 |
|---|---|---|---|---|---|
| 9301 | `93525ac4bc3f22f909c1a7ed14b3e93499d82c7268896c64c194ccdc177b5bfe` | `644721cd2f6084b2e53aed3474131804c552965b371cae4e23008a2b50f8fe08` | `970a9ea7ca181c90bd44007db0690880aa10d0c7c4ae569c3dcdaae4edf607c3` | `c4b83f8e39cc201736be15d51f6858f1e2a5f75a9617ee2475fc1824e5c33f50` | `ed2b12a168ac3a461efbeddf86196249641fcd28a407cc6b4317fdc2b1560127` |
| 9302 | `017a68ee57d6dc4cd2d72c123015a2b1d73c0310b2e9a4ad15388084c714f586` | `e3d98973039385f4266b2753bb0092b9fe2fc6b85441323f58105488bbbab204` | `a623d9180bcbe4d2ec867ff36cced564241fd64ad7b01811f5acadf12f082ace` | `34dd987e66a0b8c05dadf704f0f3f425639908080327b9d16cd3ef5c5cde7d25` | `83ccb2218856f563b79a22934039b021186028014845249dfb2d66da03fc2978` |
| 9303 | `3d552157e29cdc3c3c069524de86df9fabf7da7bb71aece7a8735db23dbc8df5` | `776147ef8274ec4ff9652ef1e48fca888326cda339026739f1b5322866100389` | `eb34ab93cde5d10073296c5003d12a7d43055f5a044838aac8ea5d0861a4eb6a` | `e1af006bec7c8c6219d29a555766e75cacf97418551b9b99df7f7bb3b820052d` | `bcfa40b5aeaeacd36c0b922098cb998aafb77f632c80694b4ab5dd709dc44e9f` |

[权重清单](../manifests/P101_checkpoint_manifest.csv) · [源码及历史 SHA](../manifests/historical.sha256) · [独立冒烟](../manifests/smoke_acceptance.json)
