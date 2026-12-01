# P29 随机等价序列增强实现

【已直接核查】A0 固定 canonical。A1 按训练 seed 和晶体 ID 从准入列表一次均匀取一个视图。A2 按 seed、晶体 ID 和 epoch 哈希，每次曝光重选。A3 按同一组的轮次循环进行确定性随机排列，每完成一轮排列即重洗。在任一曝光前缀，各视图计数差至多 1。四臂的每个晶体每轮各出现一次。

【已直接核查】用原生自回归损失和原 Transformer。Tokenizer 183 词、生成时窗 415，形成能标准化沿用 P27 的 A-train 统计。模型配置为每栈 8 层、8 heads、512 隐维、7 维晶系输入，模型 51,370,496 参数。逐一 strict-load 的 P14、P17 M1、P27 各训练与干净初始化权重附 SHA。Pilot 全部选用 P27 Seed 42 干净初始权重 `2b5a7ceb2cf8c66e93392aa2a2b1146e295188dfc8b302d6338d103bdf930dcd`，六轮，AdamW，LR 0.00033。P27 自监督预训练权重只核查未用。

【已直接核查】替代视图严格保持 canonical 有效目标 token 长度。动态 packing 每批至多 24 条和 4,600 个真实目标 token，最后一批也计入。每臂 463 updates、11,082 晶体曝光、1,604,730 监督 token（含首 EOS），padding 不计。四臂批次指纹完全相同。A2 有 1,732 组实际看到多个视图，A3 有 1,734 组。每轮逐组种子、视图和 token 数均保留。

[实现](../src/method29.py) · [CPU 合同](../data/cpu_contract.json) · [预设配置](../config/pilot.json) · [种子 42 训练证据](../runs/42)
