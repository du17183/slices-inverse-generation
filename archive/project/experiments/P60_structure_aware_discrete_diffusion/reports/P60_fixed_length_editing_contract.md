# 固定长编辑合同

从原始序列按 P43 schema 构造边的精确 Token span。节点/元素组成、header、节点编号空间和 EOS 均硬冻结。编辑槽始终为原始 slot 位置，扩散结束后逐 Token 比较、验证无 MASK/额外 EOS、再核对事件类型与跨度。无法解析或不匹配任一前置要求保留为 paired ineligible，未向模型传入真实被遮蔽的端点。模型不做额外填补边、节点增删或结构级后验候选替换。

[实现](../src/edit60.py) · [正式硬保持检查](../metrics/paired_mask_audit.json)
