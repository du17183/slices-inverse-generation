# 有限认证视图上的概率目标

设不同合法字符串为 $s_k$，完整序列负对数似然记作 `ell_k = -sum_t log p(s_kt | s_k,<t, c)`，包含实际 EOS。均匀多视图 MLE 取 mean(ell)，EML 取 `-tau logmeanexp(-ell/tau)`。τ=1 的 LogMeanExp 和有限集合 event mass 的负对数只差与 θ 无关的 log K。τ≠1 是温度化目标，趋于 τ→∞ 时变为均匀 MLE。梯度系数是 softmax(-ell/τ)，按组求导后才以有效 Token 总量统一归一化。

枚举未覆盖的观点、图自同构和排序提议会改变全等价类概率。P62 避免重复字符串导致的质量重复计数，K=1 回退相同字符串 MLE。固定视图概率和只描述这组认证字符串。温度倍率基于初始化 checkpoint 在开发集上的完整 NLL 差，而所有生成采样设置独立冻结。

[损失源码](../src/loss62.py) · [概率合同](../reports/P62_preregistered_analysis.md)
