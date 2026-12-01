# Strategy 4 周期关系与源码

本地 SLICES v4.0.2 固定到 94ef8e079b69c37138159805e3c701b8df87a5d7。官方主仓另有 fe955afc2f5e782dcdff7ae47781ad3fd2a2b3ce 的本地归档。任务的 183 词表与 415 上下文来自冻结本地实验，具体兼容以该版本为准。

- `from_SLICES` 先识别首元素前的空间群头，再读取元素声明，按位置赋予从 0 开始的节点 ID。遇第一数字后按 `u v n` 三元组处理，三个 `-o+` 字符分别映射到 −1、0、1。内部为 `atom_symbols`、`edge_indices`、`to_jimages` 数组。仅空间群头解码不会重排节点。本次显式检查词尾整除、标签长度和上下界，再调用原生解码，防止原生向下取整将尾部丢掉。用 `fix_duplicate_edge=False` 保留输入重数。自环和异电压平行边都保留；等对称反向键仅作为无向边比较约定。
- 以当前晶胞列基 A、分数列坐标 x 表示，三元组 (u,v,n) 连接第 0 胞的 u 和第 n 胞的 v，物理位移为 A(xᵥ−xᵤ+n)。`get_nbf_blist` 对源胞 OFFSET 和 to_jimage 求和后找邻胞，因此符号对应目标胞。pymatgen 对外给行基，代入公式前转置。
- CIF 使用 Pymatgen 读取原有坐标，以 v4.0.2 的 primitive-if-smaller、EconNN 到 `StructureGraph` 提取节点和 to_jimage；原胞选择可减少站点，不能照搬原 CIF 的编号。空间群经 SpacegroupAnalyzer 得到。SLICES 图缺少原始长度、角度和完整几何。重构函数先建 Net，用周期回路及 cocycle 求嵌入，再经过几何优化与可选松弛。此次只调用 CIF 构图和文本解析，几何认证取自历史双向 StructureMatcher。
- 官方 `get_canonical_SLICES` 主要按元素出现顺序、端点、符号及列统计排序。相同元素可有多种映射，列统计也不定义整数基的一般等价类。P53 采用保留电压的节点同构证书。
- MatterGPT 官方本地代码在 be8eadeb0aad99aab587d87bdc53402f5ad7b68e。GPT 用因果 attention、Token 和条件 embedding 做离散文本生成，生成模型本身不会把 token 解释成几何。SLICES-PLUS 本地 d4dfb743dc413e0d292b04e2ce1e8af4c314b470 的 `invcryrep.py` 应按其配置使用，含独立空间对称编码与模型脚本。其三元组解析和增强函数对照用于区分变体，P53 数据仍用冻结 v4.0.2。

[原生解析与去重](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L278) · [CIF 构图](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L869) · [周期图重构](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1770) · [MatterGPT GPT](../../../repositories/MatterGPT/MatterGPT/1_train_generate/model.py#L190) · [SLICES-PLUS 解析](../../../repositories/SLICES-PLUS/invcryrep/invcryrep.py#L178) · [官方 SLICES](https://github.com/xiaohang007/SLICES) · [官方 MatterGPT](https://github.com/YuanNang/MatterGPT) · [官方 SLICES-PLUS](https://github.com/wbnbb/SLICES-PLUS)
