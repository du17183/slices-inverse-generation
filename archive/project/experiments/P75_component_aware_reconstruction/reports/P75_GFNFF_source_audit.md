# GFN-FF 原始路径和错误写入

【已直接核查】`get_nbf_blist` 从归一商图生成 GFN-FF 分子邻居表和原弧槽。旧 `get_inner_p_target` 在 1173 行写长度平方。角记录的两个有方向 GFN-FF 端点对单独映射到旧弧槽，1201 行沿这两个槽写入角内积。

三个历史报错都找到早于报错的写入者。角记录三个超胞节点编号相同，两个端点对因此落到同一弧槽。三个槽都是零电压自环，几何位移严格为零，而旧 GFN-FF 径向目标要求正长度。旧代码把带符号的角内积写进该槽的径向对角线，值变负。随后的角组合读取该对角元素并开方，抛出 ValueError。错误由原函数打印并返回 None，外层重构解包失败，尚未进入弧乘法。

[NBF 构建](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L933) · [径向和角项](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1155) · [冻结调用](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1816) · [本轮追踪](../gfnff_patch/summary.json)
