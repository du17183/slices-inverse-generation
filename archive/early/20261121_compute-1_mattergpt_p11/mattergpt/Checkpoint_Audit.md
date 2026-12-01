# 四份固定分割权重

【已直接核查】P1.5 seed 42、P1.6 seeds 43/44/45 的 checkpoint/config/vocab 重新计算 SHA，全部匹配 P9 封存。词表与原 183 字符 ID 映射逐项一致，ASCII 空格分词，415-token 上下文，51,371,008 参数。输入顺序 formation_energy_per_atom → band_gap，联合数值条件投影和独立 7 类晶系嵌入均在原模型源码。固定三折 1903/238/238。每份历史训练均为 20 epochs、batch 36、AdamW 系列原训练器，执行记录 lr=3.3×10⁻⁴。P9 的 CPU strict-load 证据复用，P11 未进行前向。 [检查点和 SHA](Checkpoints.csv) · [数据 SHA](dataset_identity.json) · [上游数值条件](https://github.com/xiaohang007/SLICES/blob/94ef8e079b69c37138159805e3c701b8df87a5d7/MatterGPT/1_train_generate/model.py#L190)

【已直接核查】P3 停在秩门、无正式新训练。当前 P11 的 373 条有双代理的 Legacy 候选属于原 formal checkpoint，它与四份 fixed-fold 权重不同。P1.6/P1.7 的证据属于 seeds 43/44/45，采用独立模型行与解码臂，未当同一个模型合并。seed 42 是可用对照资产，未冒充该两队列的生成模型。 [P3 决策](../../20261121_compute-1_pgcd_p3/reports/GO_STOP_Decision.md) · [逐条件逐模型](Historical_Condition_Results.csv)

【已直接核查】P9 三折常规匹配未找到 train/test 重合，宽松检查有 3 个近重复；旧 Legacy 分割还有自己的训练成员，P11 主账本明确自身模型的训练重合。不能因此保证训练数据与全部外部数据库独立。匹配到训练材料可作已知相的校准分析，不能作为新材料成功证据。 [P9 结构泄漏](../../20261121_compute-1_mattergpt_p9/audit/Leakage_Audit.md) · [P11 训练对照](../structures/Novelty_Classification.csv)
