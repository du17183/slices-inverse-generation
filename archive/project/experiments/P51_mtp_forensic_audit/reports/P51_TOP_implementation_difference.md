# TOP 论文、作者训练实现与 P50 迁移契约

|比较处|论文 §4 / Alg. 1|作者正式训练路径|P50|P51 实施|
|---|---|---|---|---|
|距离及窗口|按首次出现距离，数学中省略统一平移后的差值|输入左移，d=0 枚举紧邻词，0≤d<W，默认 4096|沿正式 kernel 约定，每条 SLICES 独立|`first_distances` 从历史 IDs 独立恢复；保留窗口|
|缺席和 pad|缺席分值 −∞|忽略指定 PAD、非法 ID，Triton 输出 −∞|y pad=-100、EOS 只出现于有效真实尾部|不重复 EOS 作为标签，空目标零权重|
|实际精度|目标分布公式无 FP16 要求|整数 W−d 后写 FP16 输出张量|NumPy FP16 目标后 FP32 softmax|V0 等值，V1 FP32，V2 减去公共偏移再 logsumexp|
|目标和预测归一化|ListNet 对 p、预测 log-softmax 的交叉熵|fused loss 的两侧 logsumexp 以 FP32 表示；目标先被 FP16 量化|FP32 softmax/log-softmax|同一目标公式；V2 在数值合理范围和 V1 一致|
|损失分母|在定义内有效位置求平均|fused 默认分母为展平的 N（含空行时与按有效位略异）|按有效位置求均值；保留独立序列边界|不改 P50 有效位契约|

【已直接核查】作者训练 fork 的 `seq_to_top.py` L49–60、L88–92 可见精度，`fused_linear_listnet_loss.py` L60–78、L134–171 界定归一化。落地仓库用于教学的 `seq_to_top_naive.py` 用 ≤W，极端 sentinel 边界不同；生产 fork 和 P50 使用 <W。论文用当前未左移 token 的相对距离表述，和已左移实现相差一个公共平移；有限位置和概率定义在一致索引约定下对应。本队列上下文远短于 W，两种代码的窗口边缘无实测影响。

【已直接核查】P50 的 FP16 是作者训练路径的相同写入精度，P50 迁移差异主要是独立晶体边界、padding 有效分母和 PyTorch 代替融合 kernel。没有证据把首分并列归因到迁移独有错误。修复只纠正目标表达的舍入，相同数学目标、窗口和 token 布局；与已有 FP16 运行的实际数值监督不同。

[论文](https://arxiv.org/html/2508.19228v2#S4) · [作者落地仓库](https://github.com/zaydzuhri/token-order-prediction) · [固定作者训练源 9ae8c4cb](https://raw.githubusercontent.com/zaydzuhri/flash-linear-attention/9ae8c4cb092268592eb2f7034875b9bbbe8e626a/fla/modules/seq_to_top.py)
