# 事件编解码

直接使用 P43 `read_events/serialized`。BOS，占独立输入位置。晶系 header、隐式节点声明、完整 EDGE（U、V、整数周期词三个槽）、固定 EOS。每事件记录 Event ID、角色、半开跨度 [start,end)、U/V、周期词与三向整数平移、原始 Token ID。事件覆盖以真实 parser 的词元划分为准。本轮四个数据子集执行全量无损 Token 回环与每 101 行 P18 角色/原生事件重放，共 249 次。边宽集合均为 {3}，包括编号大于 9 的端点。一枚周期词编码三个平移分量的整数符号，序列不重排、不删边。

模型训练独立 token 腐蚀，事件角色不作为隐藏条件。推理可从已知初始序列计算事件集合。供模型的张量只有遮蔽后的普通 Token、固定长度 padding、条件属性；原被遮蔽的真实 ID、事件端点、参考 CIF 和编辑质量均不传入模型。

[解析器](../../P43_structured_sequence_research/scripts/event43.py) · [训练/序列数据核验](../src/data60.py) · [编辑实现](../src/edit60.py)
