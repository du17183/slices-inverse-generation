# P15-C 原生 SLICES v4.0.2 语法与约束审计

固定提交 94ef8e079b69c37138159805e3c701b8df87a5d7。Strategy 4 通过首个元素找到原子声明段，首个十进制端点结束该段。节点编号是元素声明的零基下标。后续边序列为 u、v、平移三字符，-／o／+ 表示 −1／0／+1。原生反向归一在 u>v 时交换并取反。重复边在 P14 默认模式去重，dupli_check=True 单独拒绝。编号相同的自边在原生图输入中允许。当前未施加全局连通、强制秩 3 或禁止重复边。

原生图校验还依次检查商图循环数、全部节点入边覆盖、三个轴支持和部分支持集差，以及 Eon 晶格／余圈基构造。图校验成功后才走拓扑嵌入、GFN-FF 代表几何和 BFGS/NequIP CPU 精化。输出三阶段、几何护栏与优化收敛独立记录。源码定位为 core.py 的 from_SLICES（202–321 行）、check_SLICES（471–559 行，节点覆盖在 505–511 行）、to_structures（1770 行起）。

324 条历史原生通过样本的商图均为单分量。两个人工双分量 Na 自边组都返回原生接受，并输出余圈基诊断，说明该布尔入口不能当作严格连通性或重构成功证明。约束保留这一原生接受范围。 [连通性对照](../logs/connectivity_controls.log)

| 人工例 | 独立词法和范围 | 原裸 parser | P14 原生校验 | 拒绝重复模式 |
| --- | --- | --- | --- | --- |
| native_positive | True | True | True | True |
| isolated_appended_atom | True | True | False | False |
| reversed_duplicate | True | True | True | False |
| incomplete_triplet | False | True | True | True |
| long_image | False | True | True | True |
| negative_endpoint | False | True | False | False |
| past_maximum_endpoint | False | False | False | False |
| zero_self_edge | True | True | True | True |

孤立节点被正确拒绝。裸 parser 对不完整尾三元组、超过三字符的平移标签和负编号存在宽松读取。独立生成与审计层按固定词表检查整三元组、索引非负和标签长度。P14 正式 396 条均逐边匹配并通过这些形式检查，宽松读取欠严未造成该批未覆盖拒绝。原冻结源码和结果保持独立归档。

C1 仅在词法可识别且仍有未覆盖节点时屏蔽 EOS。C2 加入元素声明、端点、平移状态与下界，声明节点数上限由 20 个索引 token 决定。若还有 m 个待覆盖节点，至少需要 ⌈m/2⌉ 条完整边。部分边已选端点先抵扣覆盖，可自由选的另一个端点最多抵扣 1，剩余平移和端点词仍需留足预算。C3 保留同一增量周期边状态，并在完整边界允许 EOS 前调用原生 checker。EOS 后 C2/C3 吸收到 PAD，遇空候选采取显式 DEAD_END。所有策略保留同一 415 步 horizon，终点失败原样记入分母。

| 真序列回放 | 样本 | 原生接受 | 误剪 | 逐 token 步 |
| --- | --- | --- | --- | --- |
| dataset | 2379 | 2379 | 0 | 341656 |
| p14_native_pass | 324 | 324 | 0 | 46846 |

有限回放覆盖开发 train/val/test 和 P14 原生通过图。下界是节点覆盖的必要条件，原生图终止与真实三维重构仍分别核查。比较前的测试固定了空后继、最后一个 token 完成平移标签和第 21 个不可寻址节点边界。

[真实源码](../../repositories/SLICES-v4.0.2/src/slices/core.py) · [周期头映射](../../repositories/SLICES-v4.0.2/src/slices/utils_wyckoff.py) · [CPU 测试](../data/grammar_tests.json) · [约束实现](../src/constraints.py)
