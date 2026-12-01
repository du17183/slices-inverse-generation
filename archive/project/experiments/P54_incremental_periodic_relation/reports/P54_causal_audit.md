# 前缀因果复查

沿用 P53 中 P18 PrefixGraph 与 P30 增量 C2 parser 双校验。只以指定 Token 截断构建状态，输入中没有终态节点映射。真实保存 39,154 个观察前缀。312,868 次扰动，差异 0。分别有 replacement 39,154、truncation 39,154、randomization 39,154、partial_edge 39,154、eos 39,154、padding 39,154、partial_observed_second 38,972、partial_observed_image 38,972。六类干预的读取边界固定，不把已观测 Token 的改变当泄漏。对真实后缀有完整下一边时，也分别停在已见第一端点、已见第二端点，验证已提交关系不变化，进一步扰动未观测部分保持该半边状态不变。五个合成 fixture 直接核验下游特征随不可见尾部无变化。没有 Transformer 前向，结论限于输入合同。

| 变换 | 节点对特征 | 域内 typed 特征 | 候选出域 | 目标实例 | 目标出域 |
| --- | --- | --- | --- | --- | --- |
| signed_axes | 4842 | 121088 | 0 | 2236 | 0 |
| basis_and_wrap | 4842 | 43220 | 77868 | 2236 | 1291 |

对 64 个真实第 8 条边部分图施加节点置换、边重排、方向变化与相应周期图表操作。节点对特征等同。signed-axis 干预下 typed 特征全部对应。一般换基和包裹时，只比域内共同候选的观测电压相对量，原生图像非零轴数不作 GL 不变量。所有目标通过反向运输，多重边重数保存。出域是真实表示限制。

[前缀测试](../data/causality.json) · [合同结果](../data/contract_results.json)
