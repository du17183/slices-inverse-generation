# 数据与共同起点

| 划分 | K=2 认证组 | SHA256 | 文件 |
|---|---:|---|---|
| train | 1847 | ea1b1997eab9ec44fb68c548bbeadd713e2bff3f1bcef3fa7a4195ee6fc00ca1 | [train](@PROJECT_ROOT@/experiments/P62_serialization_marginal_likelihood/equivalent_views/train.json) |
| val | 238 | cbd3a93b724fec5735d822d31ff4bc86c66a34c371d62cdd0813b1aa622bad68 | [val](@PROJECT_ROOT@/experiments/P62_serialization_marginal_likelihood/equivalent_views/val.json) |
| test | 238 | a1d0fe79830449d270d6424111bf58a789913962734a18a9b57d4602a314848e | [test](@PROJECT_ROOT@/experiments/P62_serialization_marginal_likelihood/equivalent_views/test.json) |

逐组比对元素、周期边、图证书和轨道。两视图不同、长度相同、末端有且仅有一个 EOS、位置范围合法。训练、验证、测试间的图轨道没有重叠。P62 两份 SHA 清单全部通过。[回放证据](../logs/preflight_cpu_v3.log) · [输入锁](../manifests/input_lock.json)。

冻结 A0 使用和 A1–A6 共同的 P17 M1 起点，SHA256 为 ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e。P62 额外的 FROZEN 是 P14 外部起点，两个身份分别记录。A6 只加入 P46 默认 K=2 头，初始化后主干推理头仍与起点一致。[起始权重](@PROJECT_ROOT@/experiments/P17_cross_attention/runs/eform/42/M1/model.pt)。

使用 101、102、103。扫描历史 experiments 中训练 seed、配置、锁和预注册字段。唯一粗筛命中来自 P56 摘录的 101/128 结构计数。可核查记录内没有这三个训练 Seed。生成 block RNG 独立派生并与 P62 以及本轮其他面板交叉验重。材料数据划分仍固定。[历史扫描路径](../logs/historical_seed_scanned_paths.txt) · [命中原文](../logs/historical_seed_matches.txt)。
