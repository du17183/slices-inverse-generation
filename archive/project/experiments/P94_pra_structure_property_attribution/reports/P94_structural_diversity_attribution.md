# P94 结构多样性归因

| 方法 | CIF原子 | SLICES节点 | 去重边 | 均度 | 最大度 | 电压分量轴覆盖 | 节点+边事件 | 一/二/三/多元请求 | E2类/Seed | E3类/Seed | 几何描述符距离 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 10.93 | 10.93 | 48.50 | 9.59 | 13.16 | 3.00 | 59.43 | 2/529/721/112 | 448.00 | 447.00 | 0.3895 |
| K2 | 11.53 | 11.53 | 48.39 | 9.06 | 12.94 | 3.00 | 59.92 | 2/609/671/113 | 457.67 | 456.67 | 0.3925 |
| PRA-MLE | 11.12 | 11.12 | 47.46 | 9.36 | 12.29 | 3.00 | 58.57 | 1/555/741/121 | 465.00 | 464.33 | 0.3847 |
| PRA-K2 | 11.63 | 11.63 | 46.93 | 8.81 | 11.93 | 3.00 | 58.56 | 2/636/690/111 | 473.00 | 472.67 | 0.3879 |

【已直接核查】在配对请求由不计唯一转为合理唯一的记录中，PRA-MLE−MLE 的净增 52 个里，≥9 原子 **+55**、5–8 **+2**、≤4 **−5**。PRA-K2−K2 的 48 个是 **+42、+3、+3**。两路基线产出本来就偏向大结构。这个结果定位增量发生在哪些结构中，无法识别以节点数为干预变量的收益。D20000 未出现的约化组成净增 **+55 / +39**，训练只出现 1–4 次的组成 **−3 / +10**，低频优势未在两路复现。

【已直接核查】用原 P10 电压图等价验证与冻结 P65 双向 E3 匹配逐 Seed 查见证。E3 的非传递容差关系以直接见证和最大一对一匹配同时报告。不同 SLICES 但匹配到同一三维结构的条目已分开。这里的「另一臂未见组成」与「D20000 未见组成」是两个基线。边和度来自归一化图。轴覆盖为输入电压分量的记述统计，基变换下不作为等价证据。几何距离是已封存的标准化描述符距离。

| 轮次 | Seed | 配对 | 侧 | E3共有一对一 | E2共有一对一 | 同串E3 | 异串E3 | 另臂无组成 | 可证域新E2+E3 | 已知E2新E3 | E2未决 | E2缺失 | E3未决 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 92 | 9201 | PRA-MLE−MLE | 候选 | 57 | 54 | 49 | 8 | 95 | 136 | 0 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 对照 | 57 | 54 | 49 | 8 | 77 | 136 | 0 | 0 | 0 | 0 |
| 92 | 9201 | K2−MLE | 候选 | 12 | 10 | 8 | 4 | 219 | 42 | 0 | 0 | 0 | 0 |
| 92 | 9201 | K2−MLE | 对照 | 12 | 10 | 8 | 4 | 221 | 37 | 0 | 0 | 0 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 候选 | 123 | 115 | 107 | 16 | 128 | 200 | 0 | 1 | 0 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 对照 | 123 | 115 | 107 | 16 | 114 | 201 | 0 | 1 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 候选 | 117 | 109 | 104 | 13 | 89 | 265 | 0 | 1 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 对照 | 117 | 109 | 104 | 13 | 68 | 263 | 0 | 1 | 0 | 0 |
| 93 | 9301 | K2−MLE | 候选 | 39 | 36 | 22 | 17 | 343 | 66 | 0 | 1 | 0 | 0 |
| 93 | 9301 | K2−MLE | 对照 | 39 | 36 | 22 | 17 | 338 | 61 | 0 | 1 | 0 | 0 |
| 93 | 9301 | PRA-K2−PRA-MLE | 候选 | 38 | 35 | 21 | 17 | 352 | 81 | 0 | 1 | 0 | 0 |
| 93 | 9301 | PRA-K2−PRA-MLE | 对照 | 38 | 35 | 21 | 17 | 337 | 76 | 0 | 1 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 候选 | 93 | 87 | 77 | 16 | 114 | 270 | 0 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 对照 | 93 | 87 | 77 | 16 | 104 | 264 | 0 | 0 | 0 | 0 |
| 93 | 9302 | PRA-K2−K2 | 候选 | 93 | 90 | 88 | 5 | 91 | 294 | 0 | 0 | 0 | 0 |
| 93 | 9302 | PRA-K2−K2 | 对照 | 93 | 90 | 88 | 5 | 85 | 289 | 0 | 0 | 0 | 0 |
| 93 | 9302 | K2−MLE | 候选 | 21 | 16 | 10 | 11 | 370 | 75 | 0 | 0 | 0 | 1 |
| 93 | 9302 | K2−MLE | 对照 | 21 | 16 | 10 | 11 | 370 | 69 | 0 | 0 | 0 | 1 |
| 93 | 9302 | PRA-K2−PRA-MLE | 候选 | 21 | 15 | 8 | 13 | 373 | 83 | 0 | 0 | 0 | 1 |
| 93 | 9302 | PRA-K2−PRA-MLE | 对照 | 21 | 15 | 8 | 13 | 375 | 80 | 0 | 0 | 0 | 1 |
| 93 | 9303 | PRA-MLE−MLE | 候选 | 106 | 100 | 93 | 13 | 133 | 224 | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 对照 | 106 | 100 | 93 | 13 | 108 | 227 | 0 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 候选 | 92 | 88 | 82 | 10 | 95 | 281 | 0 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 对照 | 92 | 88 | 82 | 10 | 81 | 281 | 0 | 0 | 0 | 0 |
| 93 | 9303 | K2−MLE | 候选 | 33 | 27 | 22 | 11 | 350 | 71 | 0 | 0 | 0 | 0 |
| 93 | 9303 | K2−MLE | 对照 | 33 | 27 | 22 | 11 | 338 | 70 | 0 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−PRA-MLE | 候选 | 31 | 28 | 23 | 8 | 354 | 83 | 0 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−PRA-MLE | 对照 | 31 | 28 | 23 | 8 | 354 | 78 | 1 | 0 | 0 | 0 |

【由数据推断】PRA 两路在 E2/E3 类数上增加。几何平均距离从 MLE 的 0.3895 到 PRA-MLE 的 0.3847，从 K2 的 0.3925 到 PRA-K2 的 0.3879。覆盖类更多与平均几何差异扩大是不同命题。同一 Seed 内的跨臂无见证只描述这两个生成目录，不代表在所有历史结构库中全局新颖。

## 按配对请求翻转分层

| 轮次 | Seed | 配对 | 阶段 | 维度 | 分层 | 新增 | 损失 | 净增 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 92 | 9201 | PRA-MLE−MLE | 合理 | size_bin | ≤4 | 1 | 0 | 1 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | size_bin | 5–8 | 2 | 0 | 2 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | size_bin | ≥9 | 23 | 7 | 16 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | train_formula_bin | 0 | 23 | 7 | 16 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | train_formula_bin | 1–4 | 3 | 0 | 3 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | arity_bin | 1 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | arity_bin | 2 | 10 | 1 | 9 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | arity_bin | 3 | 14 | 4 | 10 |
| 92 | 9201 | PRA-MLE−MLE | 合理 | arity_bin | 4+ | 2 | 2 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | size_bin | ≤4 | 1 | 1 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | size_bin | 5–8 | 2 | 0 | 2 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | size_bin | ≥9 | 23 | 7 | 16 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 0 | 23 | 7 | 16 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 1–4 | 3 | 1 | 2 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | arity_bin | 2 | 10 | 2 | 8 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | arity_bin | 3 | 14 | 4 | 10 |
| 92 | 9201 | PRA-MLE−MLE | 合理唯一 | arity_bin | 4+ | 2 | 2 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≤4 | 1 | 0 | 1 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | 5–8 | 2 | 1 | 1 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≥9 | 23 | 7 | 16 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 0 | 24 | 8 | 16 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 1–4 | 2 | 0 | 2 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 2 | 9 | 1 | 8 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 3 | 15 | 5 | 10 |
| 92 | 9201 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 4+ | 2 | 2 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | size_bin | ≤4 | 1 | 2 | -1 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | size_bin | 5–8 | 4 | 6 | -2 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | size_bin | ≥9 | 36 | 19 | 17 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | train_formula_bin | 0 | 37 | 20 | 17 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | train_formula_bin | 1–4 | 4 | 7 | -3 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | arity_bin | 1 | 0 | 1 | -1 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | arity_bin | 2 | 15 | 11 | 4 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | arity_bin | 3 | 23 | 11 | 12 |
| 93 | 9301 | PRA-MLE−MLE | 合理 | arity_bin | 4+ | 3 | 4 | -1 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | size_bin | ≤4 | 2 | 4 | -2 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | size_bin | 5–8 | 4 | 6 | -2 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | size_bin | ≥9 | 36 | 19 | 17 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 0 | 38 | 22 | 16 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 1–4 | 4 | 7 | -3 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | arity_bin | 1 | 0 | 1 | -1 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | arity_bin | 2 | 15 | 13 | 2 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | arity_bin | 3 | 24 | 11 | 13 |
| 93 | 9301 | PRA-MLE−MLE | 合理唯一 | arity_bin | 4+ | 3 | 4 | -1 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≤4 | 4 | 5 | -1 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | 5–8 | 5 | 7 | -2 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≥9 | 38 | 20 | 18 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 0 | 40 | 25 | 15 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 1–4 | 7 | 7 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 1 | 1 | 1 | 0 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 2 | 17 | 13 | 4 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 3 | 26 | 14 | 12 |
| 93 | 9301 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 4+ | 3 | 4 | -1 |
| 93 | 9301 | PRA-K2−K2 | 合理 | size_bin | ≤4 | 2 | 0 | 2 |
| 93 | 9301 | PRA-K2−K2 | 合理 | size_bin | 5–8 | 9 | 4 | 5 |
| 93 | 9301 | PRA-K2−K2 | 合理 | size_bin | ≥9 | 20 | 5 | 15 |
| 93 | 9301 | PRA-K2−K2 | 合理 | train_formula_bin | 0 | 24 | 8 | 16 |
| 93 | 9301 | PRA-K2−K2 | 合理 | train_formula_bin | 1–4 | 7 | 1 | 6 |
| 93 | 9301 | PRA-K2−K2 | 合理 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 合理 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 合理 | arity_bin | 2 | 19 | 2 | 17 |
| 93 | 9301 | PRA-K2−K2 | 合理 | arity_bin | 3 | 11 | 6 | 5 |
| 93 | 9301 | PRA-K2−K2 | 合理 | arity_bin | 4+ | 1 | 1 | 0 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | size_bin | ≤4 | 4 | 1 | 3 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | size_bin | 5–8 | 9 | 4 | 5 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | size_bin | ≥9 | 20 | 5 | 15 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | train_formula_bin | 0 | 25 | 9 | 16 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | train_formula_bin | 1–4 | 8 | 1 | 7 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | arity_bin | 2 | 21 | 3 | 18 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | arity_bin | 3 | 11 | 6 | 5 |
| 93 | 9301 | PRA-K2−K2 | 合理唯一 | arity_bin | 4+ | 1 | 1 | 0 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | ≤4 | 6 | 2 | 4 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | 5–8 | 8 | 4 | 4 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | ≥9 | 21 | 6 | 15 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | 0 | 26 | 10 | 16 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | 1–4 | 9 | 2 | 7 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 2 | 21 | 5 | 16 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 3 | 13 | 6 | 7 |
| 93 | 9301 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 4+ | 1 | 1 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | size_bin | ≤4 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | size_bin | 5–8 | 3 | 1 | 2 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | size_bin | ≥9 | 23 | 6 | 17 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | train_formula_bin | 0 | 25 | 6 | 19 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | train_formula_bin | 1–4 | 1 | 1 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | arity_bin | 2 | 14 | 2 | 12 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | arity_bin | 3 | 10 | 4 | 6 |
| 93 | 9302 | PRA-MLE−MLE | 合理 | arity_bin | 4+ | 2 | 1 | 1 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | size_bin | ≤4 | 0 | 3 | -3 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | size_bin | 5–8 | 3 | 1 | 2 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | size_bin | ≥9 | 23 | 6 | 17 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 0 | 25 | 7 | 18 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 1–4 | 1 | 3 | -2 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | arity_bin | 2 | 14 | 5 | 9 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | arity_bin | 3 | 10 | 4 | 6 |
| 93 | 9302 | PRA-MLE−MLE | 合理唯一 | arity_bin | 4+ | 2 | 1 | 1 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≤4 | 2 | 2 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | 5–8 | 6 | 2 | 4 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≥9 | 24 | 7 | 17 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 0 | 28 | 7 | 21 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 1–4 | 4 | 4 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 2 | 17 | 4 | 13 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 3 | 13 | 6 | 7 |
| 93 | 9302 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 4+ | 2 | 1 | 1 |
| 93 | 9302 | PRA-K2−K2 | 合理 | size_bin | ≤4 | 0 | 1 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理 | size_bin | 5–8 | 1 | 2 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理 | size_bin | ≥9 | 18 | 5 | 13 |
| 93 | 9302 | PRA-K2−K2 | 合理 | train_formula_bin | 0 | 16 | 4 | 12 |
| 93 | 9302 | PRA-K2−K2 | 合理 | train_formula_bin | 1–4 | 3 | 3 | 0 |
| 93 | 9302 | PRA-K2−K2 | 合理 | train_formula_bin | ≥5 | 0 | 1 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9302 | PRA-K2−K2 | 合理 | arity_bin | 2 | 13 | 3 | 10 |
| 93 | 9302 | PRA-K2−K2 | 合理 | arity_bin | 3 | 4 | 5 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理 | arity_bin | 4+ | 2 | 0 | 2 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | size_bin | ≤4 | 0 | 1 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | size_bin | 5–8 | 1 | 2 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | size_bin | ≥9 | 18 | 5 | 13 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | train_formula_bin | 0 | 16 | 4 | 12 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | train_formula_bin | 1–4 | 3 | 3 | 0 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | train_formula_bin | ≥5 | 0 | 1 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | arity_bin | 2 | 13 | 3 | 10 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | arity_bin | 3 | 4 | 5 | -1 |
| 93 | 9302 | PRA-K2−K2 | 合理唯一 | arity_bin | 4+ | 2 | 0 | 2 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | ≤4 | 0 | 1 | -1 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | 5–8 | 4 | 2 | 2 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | ≥9 | 18 | 5 | 13 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | 0 | 17 | 4 | 13 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | 1–4 | 5 | 3 | 2 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 1 | -1 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 2 | 15 | 3 | 12 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 3 | 5 | 5 | 0 |
| 93 | 9302 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 4+ | 2 | 0 | 2 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | size_bin | ≤4 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | size_bin | 5–8 | 8 | 7 | 1 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | size_bin | ≥9 | 32 | 12 | 20 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | train_formula_bin | 0 | 35 | 15 | 20 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | train_formula_bin | 1–4 | 5 | 4 | 1 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | arity_bin | 2 | 16 | 11 | 5 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | arity_bin | 3 | 22 | 7 | 15 |
| 93 | 9303 | PRA-MLE−MLE | 合理 | arity_bin | 4+ | 2 | 1 | 1 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | size_bin | ≤4 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | size_bin | 5–8 | 9 | 7 | 2 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | size_bin | ≥9 | 33 | 12 | 21 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 0 | 36 | 15 | 21 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | 1–4 | 6 | 4 | 2 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | arity_bin | 2 | 16 | 11 | 5 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | arity_bin | 3 | 24 | 7 | 17 |
| 93 | 9303 | PRA-MLE−MLE | 合理唯一 | arity_bin | 4+ | 2 | 1 | 1 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≤4 | 0 | 1 | -1 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | 5–8 | 10 | 8 | 2 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | size_bin | ≥9 | 35 | 12 | 23 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 0 | 40 | 17 | 23 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | 1–4 | 5 | 4 | 1 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 2 | 16 | 11 | 5 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 3 | 25 | 9 | 16 |
| 93 | 9303 | PRA-MLE−MLE | 共同库外合理唯一 | arity_bin | 4+ | 4 | 1 | 3 |
| 93 | 9303 | PRA-K2−K2 | 合理 | size_bin | ≤4 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 合理 | size_bin | 5–8 | 2 | 3 | -1 |
| 93 | 9303 | PRA-K2−K2 | 合理 | size_bin | ≥9 | 23 | 11 | 12 |
| 93 | 9303 | PRA-K2−K2 | 合理 | train_formula_bin | 0 | 22 | 12 | 10 |
| 93 | 9303 | PRA-K2−K2 | 合理 | train_formula_bin | 1–4 | 3 | 2 | 1 |
| 93 | 9303 | PRA-K2−K2 | 合理 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 合理 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 合理 | arity_bin | 2 | 8 | 7 | 1 |
| 93 | 9303 | PRA-K2−K2 | 合理 | arity_bin | 3 | 13 | 3 | 10 |
| 93 | 9303 | PRA-K2−K2 | 合理 | arity_bin | 4+ | 4 | 4 | 0 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | size_bin | ≤4 | 1 | 0 | 1 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | size_bin | 5–8 | 2 | 3 | -1 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | size_bin | ≥9 | 25 | 11 | 14 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | train_formula_bin | 0 | 23 | 12 | 11 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | train_formula_bin | 1–4 | 5 | 2 | 3 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | arity_bin | 2 | 10 | 7 | 3 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | arity_bin | 3 | 14 | 3 | 11 |
| 93 | 9303 | PRA-K2−K2 | 合理唯一 | arity_bin | 4+ | 4 | 4 | 0 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | ≤4 | 1 | 1 | 0 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | 5–8 | 5 | 3 | 2 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | size_bin | ≥9 | 27 | 12 | 15 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | 0 | 25 | 14 | 11 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | 1–4 | 8 | 2 | 6 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | train_formula_bin | ≥5 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 1 | 0 | 0 | 0 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 2 | 13 | 7 | 6 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 3 | 16 | 4 | 12 |
| 93 | 9303 | PRA-K2−K2 | 共同库外合理唯一 | arity_bin | 4+ | 4 | 5 | -1 |

[全量结构分层](P94_structure_stratification.csv) · [跨臂逐代表 E2/E3 证书](../manifests/structure_certificates.json) · [新增和损失的逐 Request ID](../manifests/aggregation.json)
