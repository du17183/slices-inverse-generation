# P42 数据来源与身份

【已直接核查】冻结 P26 A 有 2,379 个可追溯工程快照，原分割为 1,903/238/238。P42 的逐条审计使用 P27 隔离后的 **1,847 Train 和 238 Validation**。原 Test 238 与已排除 Train 56 保留身份、CIF SHA 及历史冻结状态；没有用它们的标签、组成分布或排序决定训练、规则与结论。 [P26 数据重建](../../P26_dataset_reconstruction/reports/P26_dataset_reconstruction.md) · [隔离记录](../../P26_dataset_reconstruction/reports/P26_test_leakage_audit.md) · [P27 固定分割](../../P27_pretrain_transfer/data_manifest/data_lock.json)

| 已认证级别 | Train+Validation 行数 | 验证方法 |
|---|---:|---|
| 可追溯快照 | 2,085 | P26 Structure ID/Group ID、项目 CIF SHA、原始出处表中的 mini 与官方 MP-20 行；原始材料 ID 和源 CIF SHA 一致，形成能值逐行对账 |
| 有逐属性原始计算 task ID | 0 | 来源表没有任务 ID |
| 已闭合方法、参考能、修正及最终结构对应 | 0 | P26 冻结方法为 TASK_METHOD_UNVERIFIED |
| 快照链数值冲突 | 0 | 以 1e−10 eV/atom 浮点复读误差为身份检查 |
| 同等价晶体的多形成能标签冲突 | 0 | 同约分组成内用 P26 StructureMatcher 双向核对，31 对均被区分；当前并未取得可比重复任务 |

一个源 MP ID 和一个快照版本可以追到静态值及结构，不能假定每条属性的 exchange–correlation、U、修正、参考能、任务时间和弛豫计算过程相同。两个镜像中的相同快照也只算一个源。P28 NequIP 代理只作背景，P42 没有重跑或使用该代理当标签。 [逐条来源与原文件行](../data/property_provenance_manifest.csv) · [P26 版本](../../P26_dataset_reconstruction/reports/P26_data_provenance.md) · [P28 代理限制](../../P28_fudge_mbr/reports/P28_property_predictor_audit.md)

**三种身份如下。** 晶体由 P26 口径 StructureMatcher 匹配的独立 3D 结构类表示。比较时使用 ltol=.2、stol=.3、angle_tol=5°、primitive_cell=true、scale=true、attempt_supercell=false，双向认可才合并。组成是 CIF 中有序结构的整数元素数约分后的排序键，保留 pymatgen 显示式、原式、元素比例与原子数，并与 SLICES 元素声明核对。字符串身份是统一空格后的 SLICES SHA，与三维等价另记。空冲突表有明确定义的字段。 [结构类](../data/crystal_group_manifest.csv) · [匹配对](../data/structure_matcher_pairs.csv) · [等价标签冲突](../data/label_conflicts.csv) · [源数值冲突](../data/source_label_conflicts.csv)

旧 Alex 的 9,213 个同文本异带隙组属历史独立 C 队列，继续隔离。未并入快照及模型，没有平均或挑选标签。该旧冲突不归因为本轮同组成形成能差值。 [原冲突证据](../../P26_dataset_reconstruction/reports/P26_bandgap_conflict_analysis.md)

首次 CPU 溯源脚本错误地取同标签候选的最后一行。已改为冻结来源记录指向的原 MP ID 和源 CIF SHA 联合定位，重跑后 2,085 行全部对账；旧日志保留。25 个输入文件的历史 SHA 已锁。 [历史 SHA](../data/frozen_sources_sha.json) · [初次日志](../logs/audit_initial_source_candidate_error.log)
