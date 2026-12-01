# P111 历史审计

## 冻结基线与可复用后端

| 历史阶段 | 直接核查的记录 | 对 P111 的用途 |
|---|---|---|
| P16 | C2 244/300 合理结构，对 C0 101/300，配对 +47.7 pp [42.7,52.7]。C2 代理命中 30/300，旧混合任务与旧口径。C3 在原队列增益约 3 pp，额外耗时约 33%。C2 强诊断保留，旧联合门 INCONCLUSIVE | 保留 C2 有效性证据；不拿历史属性率与本轮相减 |
| P30-A | C0、C2、C3 合理 83/247/258（分别 300 请求）。C2 246 合理唯一。C2 的几何均距 0.3508 / C0 0.4512 = 77.7%，低于预置 90%；等量 83 个仍下降。元素距离保留 99.3%，差值集中于 RDF，原子数中位 10→14。A/B 历史裁决仍 STOP | 必须同时核查几何，而非只数输出；不改历史距离 |
| P109 B2 | 同锁 240 请求×三重复，1,440/1,440 配对端点一致。生成 25.810→20.925 秒，加入同 CPU 段端到端 98.959→103.113 合理唯一/min，+4.20% | B2 默认保留；原生入口无提示，用独立前缀接线扩展，固定 B0 回退留原处 |
| P110 | C2-Greedy 固定图状态两边序有 92/237 续写变、38/236 合格对几何不同。合理 236/237 vs 237/237，形成能命中 229/237 vs 228/237，主 CI 在 ±5 pp。次要 C0 采样命中 −6.75 pp、C2 采样 −2.95 pp。预注册裁决 STOP | 旧训练线关闭。P96/ALIGNN 两模型与属性容差复用。C0 只允许独立支线 |

[P16 验证](../../P16_constraint_validation/reports/P16_independent_validation.md) · [P16 原判定](../../P16_constraint_validation/reports/P16_decision.md) · [P30 结构](../../P30_constrained_curriculum/reports/P30_diversity_analysis.md) · [P30 原判定](../../P30_constrained_curriculum/reports/P30_decision.md) · [P109 GPU](../../P109_frozen_same_state_prediction/reports/P109_B2_GPU_Acceptance.md) · [P110 端点](../../P110_paired_free_completion/reports/P110_Material_Quality_Analysis.md) · [P110 原判定](../../P110_paired_free_completion/reports/P110_GO_STOP_Decision.md)。

## 历史重复、估计量与先例

- P30 同请求 ID 跨方法配对，不把 900 个臂内日志当 900 个独立目标。C2 247 合理中只有 246 个唯一，权重/口径按阶段分离。C2 能把原 C0 的失效请求转成新端点，这批端点彼此比原目录近。P70 共同成功 83 个端点的距离差约 −0.00135，新增 163 个唯一的内部均距 0.29689。结构大小标准化后效应缩小。因果来源还包括采样与可恢复子集组成，不能精确归因为某一掩码规则。
- P72 固定 492 个合理唯一端点比较，两臂皆有 492 个精确 E2。旧资料的同组成两臂各≥2 只在 5 层，几何覆盖效应识别力不足。P69 真实池已有 MMR/DPP/FPS，2000 个请求中 1727 个 E3 合理唯一，MMR 对最高似然的全局距离提高 .0253，严格同组成对照仅 3 层。P111 MMR/MaxMin 属已知算法对照，新增实证是**固定组成、独立质量代理、等池**的评价。
- P30 的原始几何源码对 primitive/reduced 后周期邻居 6 Å 的距离按 24 桶计数，元素原子数向量 118 维，两个向量各 L2 归一，体积每原子。距离 .75 RDF / .15 元素 / .10 体积。P38 附加局域角度。StructureMatcher 双向 ltol=.2、stol=.3、angle_tol=5。P111 主几何公式延续，另报全 R（含失败）与 E3 去重条件分母。这样可分别评估输出失败、重复和几何分离。
- P109 的 B2 配对 PKG 固定大窗 415、FP32、checkpoint 10401/MLE/625、温度 .9、k50、p.9 和请求级 PCG64DXSM。旧 P16、P30 含其他任务权重和目标，不能合并计数。P110 的形成能与晶系输入，不含带隙。当前 ALIGNN 形成能及带隙评价模型由 P76 冻结哈希和 P110 代码复核，P0 独立作为选择评分。P0 与几何松弛同属 NequIP 家族（L vs S），最终效应须以 ALIGNN 的结果为准。无生成晶体 DFT 标签。

[P70 根因与指标](../../P70_structural_diversity_root_cause/reports/P70_final_decision.md) · [P72 等有效预算](../../P72_fixed_budget_topology_coverage/reports/P72_final_decision.md) · [P69 同组成](../../P69_constraint_aware_diverse_decoding/reports/P69_same_composition_analysis.md) · [P28 指纹源码](../../P28_fudge_mbr/src/mbr28.py#L69) · [P38 角度与组合](../../P38_token_level_diversity_attribution/src/geometry38.py#L33) · [P65 匹配](../../P65_evaluation_reliability_audit/src/reference65.py#L19) · [P110 代理](../../P110_paired_free_completion/src/properties110.py)。

## 队列修复

首两次 CPU 组装未通过。P104 train 的结构绑定为 P81/官方 MP20 原始 CIF 行，旧 P26 开发 CIF 的哈希不能互换。根据源索引核对原始 CIF、标签、材料 ID、token SHA 后锁 Pilot，Val/Test 仍以原 P26 绑定。跨组约化组成和 CIF、材料 ID 均不交叠。没有修改预注册指标，修复发生于真实前向之前。由于同组成控制新增固定头及元素声明，本试验不能直接刻画原生无提示 C2 的构成分布。

[来源补充](../manifests/provenance_addendum_001.md) · [第一次失败](../logs/plan_cpu_attempt_001.log) · [计数诊断](../logs/plan_cpu_attempt_002.log) · [数据和模型锁](../manifests/identity.json)。
