# P27 初始化与权重兼容性

**PASS。P27 新建并封存了同架构、未训练的 seed 42 初始化。** 没有在项目已登记的 P14/P17 检查点和初始化命名文件中找到可认证的旧未训练 checkpoint。查找使用项目 checkpoints、experiments 中的 baseline.pt/model.pt 以及 *init*.pt、*initial*.pth、*epoch_0*.pt。未找到旧初始化时，按原始 MatterGPT 构造函数生成一份干净权重作为本轮共同起点。该权重没有梯度更新，CPU 同种子第二次初始化逐张量一致，回读 strict-load 通过。seed 42 所有新对照共用其身份。旧权重都只读。

| 核对项 | 结果 |
| --- | --- |
| P14 单属性 42／43／44 | 看到了正式监督训练曲线和冻结词表。三份权重 strict-load 均通过，均与新未训练权重不同。P17 M0 直接解析到同一 P14 baseline.pt。 |
| P17 同任务 M1 42／43／44 | 三份监督续训权重 strict-load 均通过，不作为 P27 起点。 |
| 原生接口 | 双流各 8 层、hidden 512、8 头、183 词、415 个目标位置、共 51,370,496 参数。原样使用 upstream 模型及参数名。 |
| 属性和晶系 | 原 forward 的 prop_nn 与 sym_nn 分别把连续标量和七维晶系 one-hot 投影成两个分支的前缀。两个 forward 路径都调用条件投影，prop=None 不能直接运行。 |
| 无条件接入 | B loader 根本不读取属性或晶系字段。临时在两个已有 Linear 的输出边界取各自 bias 的独立副本，切断数据相关线性项，保留前缀占位、类型向量、参数形状和原生因果注意力。输入占位值变更不影响 projection 输出。预训练后移除临时钩子，微调能读回完全相同架构。 |
| CPU 证据 | 条件值/晶系改变时，无条件 logits 逐位相同。原生条件路径有响应。输入系数权重无梯度，bias 有梯度。原生 BOS/首 EOS 对齐、尾部 PAD 更改不改变 loss、未来 token 不影响过去 logits。 |
| 可训练参数 | T0/T1 51,370,496。T2 严格仅 prop_nn、sym_nn，共 5,120。T3 原有条件投影、双流最后各 2 层、fusion、layer norm、LM head，共 13,234,176。CPU backward 只在允许的参数得到梯度。 |

首次 CPU 钩子检查捕获到原生 forward 对投影输出原位加类型向量，已改成先克隆展开后的既有 bias，避免影响参数。第一次生成导入还捕获到训练目录 slices.py 遮蔽原生 SLICES package 的问题，已在新入口调整查找顺序。两项都保留失败日志与复查结果。原始权重及源码没有变化。

[初始化锁、状态 SHA 和历史权重逐项核对](../data_manifest/initialization_lock.json) · [CPU 回执](../logs/initialization_audit.log) · [冻结模型源码](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268) · [生成导入复查](../logs/execution_import_check.log)
