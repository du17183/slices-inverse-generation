# P113 实现兼容性

P112 的历史数值核查后保持原样。B2 的 PCG64DXSM 用数值 rng 与 request_id 的 SHA 派生，每次根据该流当前位置采样，P112 的 request_id 含模型名称。P113 四个模型使用完全相同的服务请求 ID、数值 rng、完整 uniform tape SHA；唯一产物 ID 额外加模型前缀。各自拥有独立 B2 实例。严格比较预算因此重新生成四个池。[P112 请求定义](../../P112_algorithm_combination_reva_audit/src/comb112.py#L28) · [底层流](../../P107_c2_aware_active_row_scheduling/src/request_state_manager.py#L67) · [P113 确定性派生](../src/generate113.py#L31)。

复用 P112 槽位级 PRA 地址缓存，沿用 C2、415 窗口和 frozen B2。验证主头缓存 logits 与原始 dense 的 FP32 数值差 ≤1e-4、最优可选 Token 一致，D2/D4 四池八单元 selector 分支测试涵盖边界 .35、首锚点、MaxMin、选择不足及全失败。逐目标配对清单逐项验证 token prompt、属性、组成、随机流和同池来源。[CPU 接口验证](../manifests/cpu_gate.json) · [B2/PRA 实现](../../P112_algorithm_combination_reva_audit/src/scheduling112.py) · [选择规则与测试](../src/select113.py)。

P93 预测探针与候选生成分开计时。原生主头、t+2 词表 logits、指针后验和 gate 以诊断 NPZ 保存。每个训练 seed 的同一批参考前缀在四个模型间配对。自由生成轨迹按原始 B2 保存首块 logits，所有候选完整保存 Token 序列、随机流 SHA 及终止状态。自由生成不存在唯一标准后续边，地址测评使用已知的参考序列与严格前缀。

按 P112 正式请求原样重建 2,496 个随机区组，全部数值 seed 相同，跨模型实际 uniform SHA 相同组数为 0。这一限制针对历史跨模型配对随机流，P112 各模型 D4−D2 的共池事实与原数值保持原样。[历史随机流核验](../manifests/historical_B2_rng_pairing.json) · [旧交付 SHA 核验](../manifests/P112_reuse_boundary.json)。

表格中的 `seed` 为训练权重区组（沿用旧评价列 `sampling_seed`），抽样的真实数值输入记录为 `rng`，并存完整 tape 摘要。抽样以模型独立 scheduler、同一请求 ID 和同一时序索引完成，有效区组的所有候选与 CIF 按模型限定 ID 唯一绑定。
