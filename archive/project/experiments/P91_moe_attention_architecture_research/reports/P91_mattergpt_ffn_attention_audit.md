# 原始 MatterGPT 与 P90 DenseExperts 审计

原始检查点严格加载后共有 **51,370,496** 个参数。两个独立 8 层条件流共享 512 维 Token、类型、绝对位置表。形成能和 7 维晶系分别作为两条流的首位置。最终拼合经 1024→512 投影及 LayerNorm，进入 183 类不与输入矩阵绑定的无偏置读出。主序列最长 415，加条件位时缓存 416。

注意力为分别带偏置的 Q/K/V 和输出投影，8 头 × 64，原生因果 SDPA 按 \(\mathrm{softmax}(QK^\top/\sqrt{64})V\)，注意力和投影 dropout 均 0.1。原模型有 Pre-LN 和残差，QK 归一化、跨头混合与附加门控均未见。FFN 512→2048→512，GELU、加偏置和输出 dropout，占参数 **33,595,392/51,370,496 = 65.40%**。双流每个标准块线性 FLOPs/位置为 FFN 4,194,304 和注意力投影 2,097,152，点积及值汇聚另随序列长度变化。两组 FFN GEMM 占标准注意力投影＋FFN 矩阵量的 2/3，计入因果点积、融合头和条件投影后比例下降。

P90 DenseExperts 在两个流各自最后一块，用四个完整 512→2048→512 的原 FFN 副本替换该 FFN。四个专家均计算，线性路由 \(r=W_rz\)，\(F(z)=\sum_{i=1}^4\mathrm{softmax}(r)_iF_i(z)\)，公共 dropout 随后执行。每个原 FFN 2,099,712 参数，矩阵路由为 512×4。总参数 \(51,370,496+2(3\times2,099,712+2,048)=63,972,864\)，每 token 活跃同为 **63,972,864**。CPU 对真实 Seed 9001 Step1500 严格加载并注册专家 hook，验证了两个流的 8 个专家均处理全部 7 个输入位置。参数统计含条件和 LM Head，并与权重回执核对。

P90 估计矩阵量增加约 23.4%。直接原因是两个最后块从每 token 一个 FFN 变为四个，增加六个等宽 FFN 以及两个路由投影。专家路由等非 GEMM 开销另算。P90 封存裁决为 PILOT STOP，且等主任务 Token 比 MLE 低 2.00 pp。单凭该队列不足以把结果归于容量、输入相关加权或其优化路径。P91 以同 Seed 的稀疏/全激活和固定宽度对照分开比较。

[参数分块](P91_parameter_and_compute_breakdown.csv) · [模型源码](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py) · [原始权重、层身份与调用回执](../manifests/P91_parameter_identities.json) · [历史 SHA](../manifests/historical_identity.json) · [P90 实际实现与数据](../../P90_beyond_mtp_transformer_component_search/reports/P90_final_decision.md)。
