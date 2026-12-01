# 独立扩散词表和 EOS

原 SLICES 183 个 ID 保持逐项不变。P60 PAD=183、MASK=184，外部 416 槽包括 BOS。原 MatterGPT 只有生成原 415 词的接口。模型 clean head 有原 183 + PAD，MASK 不在 clean head。训练 valid positions 包括原 BOS 与 EOS，padding 不参与 attention key、腐蚀或 loss；局部 inpaint 对可写边位置禁 BOS、EOS、PAD，EOS 固定位置和语义不变。写出的 raw ids 使用冻结解码读取协议，首 EOS 后只作原历史读回填充，单独保存原 Token tape。断言最终无 MASK，不改变原词表、C0/C2 和历史权重。

[兼容词表](../manifests/vocab_extended.json) · [原词表收据](../manifests/data_receipt.json) · [测试](../tests/test_contract.py)
