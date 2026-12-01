# SLICES 多视图的等价层级

## 官方实现与本轮检查

【已直接核查】SLICES v4.0.2 的本地锁定源码为 `94ef8e079b69c37138159805e3c701b8df87a5d7`。固定 EconNN 邻居图。原胞减少站点数且保留约化式才优先采用，编码异常有原胞回退。Strategy 4 将可选空间群头、元素列表以及 `端点 端点 三轴平移符号` 序列化。

- `structure2randomSLICES` 先编码一次，再在同一份图上重新编号、换边顺序和翻边。异种符号按照新位置重新分配，重复元素按其出现次序匹配，故一次洗牌不等同于在同标签节点间均匀采样。输出由 set 去重，然后随机排序。固定 `PYTHONHASHSEED`、按结构派生 PRNG。官方默认目标 50，本轮固定 5 个，`batch_multiplier=10`。
- `get_canonical_SLICES` 依次按元素、端点、坐标列权重及边排序。重复元素映射和轴排序为实现的一部分。保留该字符串统计，不把字符串相同当作普遍周期图同构证明。
- `from_SLICES` 读取空间群头与三词周期边。图见证使用 `fix_duplicate_edge=False` 保留边多重集，实际重构沿用官方的去重复规则。在同一已编号图上，`(u,v,t)` 反向为 `(v,u,−t)`，节点双射同时映射元素标签和两个端点。用方向规范化后的整数周期边多重集验证见证，空间群字段需相同。
- 全局实空间平移、旋转、换基及引入超胞未作为随机增强。若分数坐标代表点从 $r_u$ 换为 $r_u+n_u$，保留有向边位移会要求 $t'_{uv}=t_{uv}+n_u-n_v$。对列向量晶胞 $A'=AU$（$U\in GL(3,\mathbb{Z})$）则 $t'=U^{-1}t$。某些换基后整数分量超出 `−1,0,+1`，Strategy 4 符号字典不足以表达。增强范围限于官方同胞重编号与边序列化。
- 字符串通过图见证只建立拓扑对应。有效的三维训练视图还需走 SLI2Cry：周期网嵌入、GFN‑FF 辅助及非线性几何优化、NequIP‑OAM‑S CPU 精化与 OAM‑L 单点评分。用 P14 的结构匹配容差 ltol=.2、stol=.3、angle_tol=5°，启用双向匹配，并保留原生算法失败和非匹配。通过源 CIF 比对的多个视图之间还逐对 StructureMatcher 检查。用于正样本的集合要求其中任意两视图匹配，避免容差相似性非传递。

[固定预注册](../configs/preregistered.md) · [原胞与增强源码](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L672) · [规范化](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L583) · [CPU 重构](../src/reconstruct.py) · [官方表示论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10622439/) · [v4.0.2 发布页](https://github.com/xiaohang007/SLICES/releases/tag/v4.0.2)

边翻转后的整数符号损坏构成明确反例，图见证拒绝。编辑距离的位运算实现与独立动态规划在 100 个桩上一致。图等价、原始 CIF 恢复及不同重构端点间匹配均留存记录。这里的通过表明在当前容差与后端下重建相符，结构细节和独立势属性不在等价证书内。 [工程测试日志](../logs/edit_test.log)
