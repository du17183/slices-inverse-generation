# P26 三类数据清单

| 数据集 | 规模与状态 | 用途 |
| --- | --- | --- |
| A，冻结 MP-20 开发版本 | **2,379** 个工程级可信结构—双属性快照配对，train／val／test **1,903／238／238**。逐标签任务、理论及能量修正已完全核查的样本 **0**。 | 冻结开发评价。P26 工程微调入口限 1,847 个通过额外筛查的 train 结构。正式标签方法复验另设门。 |
| B，MP-20 无标签 | **24,668** 条，全部训练，按当前结构等价合同每个合格组件一条。与 A train 重合 **1,847**，新增结构组件 **22,821**。 | 无条件 SLICES 预训练，具有来源、CIF SHA 和组成员，清单不含属性。 |
| C，隔离 | **284,473** 条审计记录。280,033 旧 Alex、4,315 外源 MP-20 train 排除项、56 冻结 train 在 B 的排除项、5 个 P20 端点、64 个 Alexandria 探针。 | 保留身份、冲突原因和来源定位，禁止进入本轮训练。 |

A 由冻结前 2,383 个 CIF、v4.0.2 mini 和源 MP-20 逐条桥接。2,383/2,383 各得到一个源 ID，四对等价 CIF 继续按既有分组保留代表。清单保存 CIF、CIF SHA、SLICES、组成、两个属性、晶系、源 ID、方法状态、数据版本、Group ID 和旧 split。冻结训练中的 52 条触及原 MP-20 留出，4 条存在匹配歧义。56 条原样保留于 A 快照供历史查验，并在前瞻训练入口排除。新工程微调最多使用通过额外筛查的 1,847 个训练组。两个标签继承同一固定 Git 快照，未进行新旧源物性拼接。

B 以同约化组成为索引，对外部 45,229 行及冻结 CIF 做双向 StructureMatcher。预写 ltol=.2、stol=.3、angle_tol=5°、primitive_cell=True、scale=True、关闭额外超胞尝试。双向匹配合入连通组件，单向或异常关联组件隔离。候选只从外部 MP-20 发布 train 与冻结 train 提取。外部发布 val/test 和项目冻结 val/test 均受保护。相同序列跨组件及命中项目留出文本均另设防护。B 的 CIF 通过 Source_CIF_Path、0 起算行号和 Source_CIF_SHA256 可复验。

固定 SLICES v4.0.2、strategy 4、EconNN 编码。读取原始整数偏移，避免大于 1 的周期像经序列化截断。再校验固定词表、窗口、可寻址覆盖和原生图。未调用 MLIP 或弛豫。所核查 CIF 解析失败为 0。外源 train 图门 PASS 26,337，原生图拒绝 732，词表或长度不兼容 64，不可表示周期像 3。原生图门不测三维重构成功率。

C 的 4,371 个本地候选排除中，499 触及项目冻结留出，765 触及外部原始留出，69 身份歧义，2,265 为已归组重复，59 词表或长度不合，711 原生图不合，3 周期像不合。统计按最终唯一主原因。冲突组及 43 个告警行已包含在旧 Alex 的 280,033 分母中。历史 P20 增强数据未导入 A／B。Alexandria 待固定发行、参考和任务身份闭合。

【已直接核查】MP-20 有 382 个合法 mvc- ID。本轮首个 CPU 脚本只认 mp- 而提前失败，已保留日志。放开已确认命名后完成全量核查，其余准入门保持不变。

[数据 A](P26_dataset_A_manifest.csv) · [数据 B](P26_dataset_B_manifest.csv) · [数据 C](P26_dataset_C_manifest.csv) · [预写合同](../data/admission_contract.json) · [来源桥接](../data/development_to_mp20.csv) · [工程训练组准入](../data/p26_legacy_training_screen.csv) · [编码回执](../data/local_encoding.csv) · [机器统计](../data/local_dataset_summary.json) · [C 汇总](../data/quarantine_summary.json)
