# 训练暴露与数据划分

【已直接核查】ALIGNN 官方 MP18 训练 60,000、验证 5,000、测试 4,239。NIST 结构归档的 69,239 个 ID 与三分割并集完全一致。使用结构原子的约分化学式分桶，并逐对做排序坐标/晶格哈希和双向 StructureMatcher，原胞、容差及缩放沿 P65/P71。与 1,222 个 WBM 候选具有相同组成的已知参照有 NIST 148 个及本地 6 个，相关结构读取零失败。41 个候选因异 ID 结构等价被排除。42 条匹配见证包括官方 train 35、val 1、test 4、本地 train 2，个别候选可有多条见证。库成员覆盖与候选内的对照均保留完整证据。

| 评价集 | 规模 | 使用范围 |
|---|---|---|
| D1 WBM 同计算协议・结构排除 | 320 个 | 主准入。按预冻结随机哈希次序取得，未按预测、误差或主窗口调整 |
| D2 历史 ID 排除 | 119 个本地 Test＋1,228 个外部 MP-20 | 复算旧快照，异 ID 暴露及旧标签协议局限保留 |
| D3 WBM 同组成不同结构 | 60 组，146 个结构，88 对在 0.05 eV/atom 以上或等于 | 独立诊断固定组成关系，不并入 D1 总体指标。1 个 D1/D3 重复结构复用预测 |

【已直接核查】几何排除涵盖 NIST 官方三个分割及已知本地 Train、Val、Test。端点之间再次双向去重。图层采用同组成同商胞位点数的 CrystalNN 周期图、P10 电压图等价判据。实际比较 17 对、13 个评价材料，17 个 DIFFERENT、无提取失败。E2 同等与三维暴露是不同概念，跨晶胞粒度结构由冻结 E3 负责。新结构没有用于校准。延用原 MatterGPT 训练/验证和组成 Ridge 训练折，P0/ALIGNN 权重冻结。

【未核查】公开的其他 MatterGPT 预训练谱系及 P0 上游全部训练清单。D1 的“严格独立”只对应已完整核对的 ALIGNN 官方发布库和本地冻结结构库，不能扩大成对所有模型均未见。

[结构库覆盖](../provenance/alignn_exposure_bank_identity.json) · [逐候选匹配与拒绝](../provenance/wbm_candidate_geometry_ledger.json) · [E2 证据](../provenance/e2_exposure_summary.json) · [冻结划分](../manifests/P76R_evaluation_split.json) · [JARVIS 目录](https://pages.nist.gov/jarvis/databases/)
