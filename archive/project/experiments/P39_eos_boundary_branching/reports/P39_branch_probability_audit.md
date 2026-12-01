# P39 条件分支概率

【已直接核查】全部 128 个前缀从已存 Token 独立复算 C2 parser 状态、合法 mask 与官方覆盖。原生 q 使用 T=.9→动态 mask→top-k/top-p→softmax。资料保存了每个原始 EOS logit、EOS 概率、非 EOS 质量、合法 ID 与 q 的完整非零项。

\[
q_{\mathrm{cont}}(v) = \mathbf{1}[v
e EOS] q(v) / \sum_{w
e EOS}q(w).
\]

CONTINUE 的分布从独立复现的 prefill q 生成。完整条件分布通过已存父 q 复算，路径实际抽中的概率也在 raw 中单列，两者最大差 3.04e-06。首个抽中词满足非 EOS 和真实支持；下一决策恢复原 C2。STOP 首词强制 EOS，没有后缀抽样流。B1 的两个独立 RNG 流和 B2 的继续对应槽使用相同的另一路流以进行配对，B0/B3 使用独立流。四臂 1,024 个序列均核验首 EOS 与输入身份。

【由数据推断】同前缀时 B1 每个输出的停止概率为 q(EOS)，B2 两个输出中恰为一个停止。B2 的相同权重候选混合为 .5 STOP + .5 CONTINUE，父模型原生的混合权重为 q(EOS) 和 1−q(EOS)。因此原生 C2 概率或投机采样等价声明不成立，本试验统计固定候选预算的搜索产出，无重要性校正。[完整概率](../data/pilot_v1_s42_probability_audit.json) · [核对](../data/pilot_v1_s42_generate_audit.json) · [实现](../src/generate39.py)
