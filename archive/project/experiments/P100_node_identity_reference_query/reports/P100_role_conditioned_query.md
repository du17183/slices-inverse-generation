# P100-D RCRQ 角色查询

以原 PRA 的 q₀=W_q h_t 为起点。加入可归零的角色和边上下文项：

```text
q_t = W_q h_t + 0.25 E_role(r_t) + 0.25 W_anchor a_t
a_t = 0                           for U
a_t = h_decl(u)                   for V, where u is parsed from the causal prefix
s_j = q_t · k_j / sqrt(96)         for visible legal nodes only
```

角色从原生 C2 前缀状态读取：expect second 是 V，atoms 或 edge 阶段的端点竞争是 U。首个 U 可以与声明元素同时合法，因为这份诊断限定在真实端点，所以角色表示指「端点候选的当前位置」而非未来 token 已知。U 尚无本条边的第一端点，故锚点项为零。V 仅读之前已消费 U 的声明表示，不读未来 V、周期标签或下一条边。角色、边上下文单项以及两者组合都与原 Q/K 重校准独立比较。

RCRQ_Control 使用参数数目一致的两个表和投影，输入取当前查询隐藏态的通道与全向量。这样可以区分额外网络容量和显式语法输入。完全重合的隐藏状态并不排除主干本已隐式编码角色，显式角色的效应仍以数据判定。

[模型源码](../src/reference100.py) · [因果前缀提取](../src/capture100.py) · [角色切片](P100_reference_query_results.csv)
