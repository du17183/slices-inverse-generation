# P26 数据重建与训练任务审计

**CPU 审计完成。B 有 24,668 条可信无标签序列，A 有 2,379 个可追溯冻结结构—属性配对。** A 的逐标签 DFT 方法和任务记录稽核仍未闭合。完整作者 Alex-20 当前 BLOCKED。无条件预训练及单属性迁移已具备工程设计基础，双属性主任务暂缓。未训练、未生成、未使用 GPU。

旧 Alex 的 9,213 个同文本异标签组全部保留为未定。43 条与冻结 Test 图正文匹配的旧 Alex 行已隔离。P20 另有同一父组产生的 5 个历史重建端点，经双向结构匹配对应同一 Test 晶体。五个端点已单独列入 C，历史文件保留原样。

## 交付

| 文件 | 内容 |
| --- | --- |
| [来源审计](reports/P26_data_provenance.md) · [来源 CSV](reports/P26_data_provenance.csv) | 数据身份、路径、校验和、访问证据及替代来源。 |
| [数据重建](reports/P26_dataset_reconstruction.md) | A/B/C 的筛选、去重、划分与统计。 |
| [A 清单](reports/P26_dataset_A_manifest.csv) · [B 清单](reports/P26_dataset_B_manifest.csv) · [C 清单](reports/P26_dataset_C_manifest.csv) | 三类数据和逐行来源回查。 |
| [带隙冲突](reports/P26_bandgap_conflict_analysis.md) · [测试集审计](reports/P26_test_leakage_audit.md) | 9,213 组、43 行以及多视图端点。 |
| [属性分布](reports/P26_property_distribution.md) · [任务定义](reports/P26_training_task_reconstruction.md) | 属性覆盖、目标函数及评价分母。 |
| [训练对照设计](reports/P26_pretraining_finetuning_design.md) · [算法排序](reports/P26_algorithm_recommendations.md) | T0–T3、双解码和等预算比较。 |
| [十问与裁决](reports/P26_decision.md) | GO / BLOCKED 范围与研究顺序。 |

[预写合同与原 SHA](data/admission_contract.sha256) · [冻结资料后核对](logs/frozen_postflight.txt) · [全产物 SHA256](SHA256SUMS) · [CPU 审计代码](src/)

源路径在表内采用项目相对路径。源原始 CSV 的可回查行号标注 0 起算或 1 起算。A、B、C 分别为训练身份声明、无标签训练清单及审计隔离清单。冻结 A 清单保留历史快照，C 对应的 56 个旧 train 组在新训练入口屏蔽。前瞻工程微调限制为通过额外筛查的 1,847 组。[工程入口清单](data/p26_legacy_training_screen.csv)源码审计入口通过本目录 src/env.sh 指向既有 CPU 依赖，固定图测试 RNG，目录内留存日志。网络日志的失败回执与不完整分片保留供复核，不能用作数据源。
