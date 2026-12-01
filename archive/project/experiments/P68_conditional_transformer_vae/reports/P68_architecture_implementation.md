# 实现与机制

[模型](../src/latent68.py) 包含三个独立接口。Encoder 复制原 token、位置嵌入与 property stream 前两层 Q/K/V、LN、MLP 权重，改为双向 SDPA。编码序列是去掉 BOS、保留 EOS 的目标 Token，padding 从键和值以及 pooling 中排除。结构 pooled 向量与训练标准化条件拼接，给出 posterior Gaussian。Prior 只有条件输入与 256 隐藏单元，两 ML P head 分别预测位置和尺度。MatterGPT 因果两流 Decoder 不变。训练和所有模型落盘均在 P68。

[初始化](../src/gpu68.py)先 strict-load 整个原 MatterGPT，逐张量比对，再创建后验拷贝及 prior heads。A2/A3 标称参数量相同，A2 的两个尺度头不参与前后向，具体数值见训练配置。旧 Tokenizer 的 183 项、415 positions、pad/EOS 行为均保留。
