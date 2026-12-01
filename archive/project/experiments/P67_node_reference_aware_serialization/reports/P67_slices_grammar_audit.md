# 实际 SLICES Strategy-4 和合法节点范围

1. tokenizer 对空格分隔的原子符号、数字端点、平移标签逐个映射到固定词表。一个原子元素为一个 declaration token，多位端点编号也是一个 token。
2. BOS 为 >。先读晶系/空间群 header，再依声明顺序以 0 开始隐式编号，词表端点连续 0–19。C2 仅允许已声明的编号。
3. 每个边事件恰为 U、V、三轴周期平移三元组，在原 Parser 中各一 Token，U/V 表明边方向。单元格的周期轴方向及偏移在本任务保留，未交换方向。若把 U/V 对调，原生约定要求翻转电压向量。
4. 多重边、自环和完全重复边在审计记录中保留；原生解析的 fix_duplicate_edge=False 验证完整多重集。开启原生去重时，比对原规则归一化后的集合。
5. EOS 为 <，历史模型训练及批处理可以继续用该 token 补齐，真正序列在首个 EOS 截断；P43 回环输入不含尾部 padding。C2 的剩余位置检查包括端点覆盖下界，每新增完整边可覆盖至多两节点。

[词表](../../baseline_eform_seed42/vocab.json) · [P43 语法](../../P43_structured_sequence_research/scripts/event43.py#L29) · [原 C2](../../P30_constrained_curriculum/src/mask30.py#L22) · [SLICES 原生解析](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L202) · [Tokenizer](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py#L42)
