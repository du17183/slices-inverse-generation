# 缺失证据与边界

- 【已直接核查】283 条原串严格解析失败。201 条边索引越界，32 条边三元组缺失或不完整，21 条位移符号非法，19 条索引未用十进制，10 条空间群前缀无法识别。原始行和失败理由齐全。 [逐条失败](audit/failed_checks.csv)
- 【已直接核查】1,368 条请求无完整 Stage 3 CIF。部分重建的文件仍在账本。 [阶段路径](audit/request_stage_paths.csv)
- 【已直接核查】3,832 条有 B 类 NequIP 形成能代理，其中 373 条也有 C 类 JARVIS ALIGNN 带隙和 P9 已保存的组成预测。P9 汇总表仅收录 Legacy 的两个旧代理，本轮从 P1.6/P1.7 底层收据补齐 B 类形成能。A 类 DFT 标签为 0，D 类未知数值未用于填缺。形成能由势能扣固定元素参考而来，E-hull 和相稳定性仍缺。 [形成能实现](../../slices_baseline_diagnostic_20261120/scripts/decode_candidates.py#L196) · [带隙预测实现](../../slices_baseline_diagnostic_20261120/scripts/bandgap_proxy.py)
- 【已直接核查】各请求有分摊的生成壁钟和批种子，1,290 条无可计费的解码收据壁钟。逐请求绝对开始时间、进程 CPU core-seconds 与真实模型调用次数无法核查。Legacy 保存了逐 token 列表，P1.6/P1.7 此次核验了保存出的原始 SLICES。 [映射](Request_Endpoint_Mapping.csv)
- 【未核查】逐阶段内部数组的逐位可交换性，GFN-FF 能量/目标内部数组，MLIP 物理前向次数，跨设备或跨版本的重建等价，以及不同 E2 类之间的非字节 E3 匹配。真实的合格唯一材料率无法从现有资产得到。
