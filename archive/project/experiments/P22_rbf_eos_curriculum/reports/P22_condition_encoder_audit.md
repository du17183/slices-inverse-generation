# 条件链、冻结权重与非零带隙数据

MatterGPT v4.0.2 的 `prop_nn` 是原始数值到 512 维的仿射映射。单属性带隙列保留 eV 数值。CSV 到 `SliceDataset` 到 `forward` 未见中心化或标准化，新增残差的内部标准化只依赖训练集。属性类型 embedding 与仿射映射相加成为第一支的前置向量。另一支使用独立的七晶系条件。两个栈均保持因果，读出沿特征融合、最终 LayerNorm 与原生 LM Head。属性前缀无词表 ID。三种 M0/M1 均按原配置严格载入并核对 183 词、415 窗口。512→183 的无偏置 LM Head 与词嵌入存储独立。

[原始模型条件层](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L180) · [前向位置](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268) · [Dataset 原始属性](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py#L47)

冻结数据中，训练带隙非零 680/1,903、零 1,223 个。验证非零 105/238、零 133 个。这里的零指原标签等于 0 eV，不对金属标签作额外推断。P21 的训练支持与局部条件网格直接复用，非零主比较含 103 个有可用邻近替代的留出晶体。训练数值尺度取这 680 个非零组，均值 2.18217 eV、标准差 1.69863 eV。形成能只留 P21 独立参照，未混入本轮带隙适配。

锁定 P14 seed 42/43/44 各自 M0，以及 P17 同任务同种子 M1。M1 是历史 500 步继续训练后的检查点。本轮从相同 M1 独立适配 A0L、A1、A2，均为 100 步，旧 M0/M1 的训练预算不与该预算直接等同。因果变量是残差基函数。各任务身份和 SHA 保存在逐种子回执，冻结主干在适配前后内存状态 SHA 相同。

[原冻结 P14 数据](../../../reports/dataset_audit.md) · [原 P14 模型](../../../reports/baseline_report.md) · [P21 正/零带隙响应](../../P21_condition_curriculum/reports/P21_condition_response.md) · [严格加载](../src/models.py) · [CPU 执行门](../data/adapter_cpu_gate.json)
