# 结构去重与多样性

结构统一做 Niggli 约化和元素排序，使用原 matcher 参数 .2/.3/5° 和 primitive-cell 口径。每 task×seed×模型×解码器独立去重。跨 seed 总数为分别去重后的和。唯一代表对冻结 1,903 个训练结构匹配后给新颖数。同时给出组成和实际晶系频数。晶系采用 symprec .01 Å、角度 5°。

几何指纹拼接 d/(V/N)^(1/3) 的周期成对距离 16 箱平方根归一化直方图、Niggli 胞边/体积立方根的对数排序及角度排序除以 180。邻居截止为归一化 2.5。对全部合理结构计算欧氏两两平均距离，重复候选也进分母。它只检查此几何表示下的分散程度。结构新颖性只针对冻结训练集。

| 任务 | 解码 | 臂 | 合理 | 唯一合理 | 训练集外唯一 | 几何指纹均距 | 指纹覆盖 | 不同约化组成数 | 实际晶系分布 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eform | C0 | M0 | 110 | 109 | 105 | 0.701 | 110 | 109 | cubic:30, monoclinic:1, triclinic:78, trigonal:1 |
| eform | C0 | M1 | 140 | 140 | 136 | 0.677 | 140 | 136 | cubic:35, monoclinic:5, tetragonal:1, triclinic:99 |
| eform | C0 | M2 | 141 | 141 | 137 | 0.685 | 141 | 137 | cubic:35, monoclinic:5, tetragonal:1, triclinic:100 |
| eform | C0 | M3 | 141 | 141 | 137 | 0.679 | 141 | 137 | cubic:35, monoclinic:5, tetragonal:1, triclinic:100 |
| eform | C2 | M0 | 255 | 254 | 250 | 0.598 | 255 | 249 | cubic:30, monoclinic:3, orthorhombic:2, triclinic:219, trigonal:1 |
| eform | C2 | M1 | 274 | 274 | 269 | 0.605 | 274 | 266 | cubic:36, monoclinic:5, tetragonal:1, triclinic:232 |
| eform | C2 | M2 | 273 | 273 | 268 | 0.608 | 273 | 265 | cubic:36, monoclinic:5, tetragonal:1, triclinic:231 |
| eform | C2 | M3 | 273 | 273 | 268 | 0.602 | 273 | 265 | cubic:36, monoclinic:5, tetragonal:1, triclinic:231 |
| bandgap | C0 | M0 | 92 | 92 | 88 | 0.566 | 92 | 92 | cubic:5, monoclinic:3, orthorhombic:1, tetragonal:7, triclinic:76 |
| bandgap | C0 | M1 | 160 | 160 | 151 | 0.550 | 160 | 154 | cubic:5, hexagonal:1, monoclinic:8, tetragonal:15, triclinic:130, trigonal:1 |
| bandgap | C0 | M2 | 161 | 161 | 152 | 0.556 | 161 | 154 | cubic:5, hexagonal:1, monoclinic:8, tetragonal:15, triclinic:131, trigonal:1 |
| bandgap | C0 | M3 | 160 | 160 | 151 | 0.555 | 160 | 153 | cubic:5, hexagonal:1, monoclinic:8, tetragonal:15, triclinic:130, trigonal:1 |
| bandgap | C2 | M0 | 249 | 249 | 245 | 0.482 | 249 | 240 | cubic:5, monoclinic:3, orthorhombic:1, tetragonal:7, triclinic:233 |
| bandgap | C2 | M1 | 273 | 273 | 264 | 0.514 | 273 | 261 | cubic:5, hexagonal:1, monoclinic:8, tetragonal:15, triclinic:243, trigonal:1 |
| bandgap | C2 | M2 | 272 | 272 | 263 | 0.518 | 272 | 259 | cubic:5, hexagonal:1, monoclinic:8, tetragonal:15, triclinic:242, trigonal:1 |
| bandgap | C2 | M3 | 271 | 271 | 262 | 0.519 | 271 | 258 | cubic:5, hexagonal:1, monoclinic:8, tetragonal:15, triclinic:241, trigonal:1 |
| joint | C0 | M0 | 93 | 93 | 91 | 0.553 | 93 | 91 | cubic:6, monoclinic:2, tetragonal:8, triclinic:77 |
| joint | C0 | M1 | 139 | 139 | 136 | 0.512 | 139 | 130 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:115, trigonal:3 |
| joint | C0 | M2 | 137 | 137 | 134 | 0.508 | 137 | 128 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:113, trigonal:3 |
| joint | C0 | M3 | 137 | 137 | 134 | 0.512 | 137 | 128 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:113, trigonal:3 |
| joint | C0 | M4 | 133 | 133 | 130 | 0.509 | 133 | 126 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:109, trigonal:3 |
| joint | C2 | M0 | 251 | 251 | 249 | 0.498 | 251 | 241 | cubic:7, monoclinic:3, tetragonal:8, triclinic:233 |
| joint | C2 | M1 | 255 | 255 | 251 | 0.476 | 255 | 235 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:230, trigonal:4 |
| joint | C2 | M2 | 255 | 255 | 251 | 0.470 | 255 | 235 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:230, trigonal:4 |
| joint | C2 | M3 | 257 | 257 | 253 | 0.477 | 257 | 237 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:232, trigonal:4 |
| joint | C2 | M4 | 250 | 250 | 246 | 0.477 | 250 | 232 | cubic:10, monoclinic:5, orthorhombic:1, tetragonal:5, triclinic:225, trigonal:4 |

[CSV 含完整组成频数](P17_experiment_summary.csv) · [每个端点的指纹、结构路径与失败](../data/P17_per_request.csv)
