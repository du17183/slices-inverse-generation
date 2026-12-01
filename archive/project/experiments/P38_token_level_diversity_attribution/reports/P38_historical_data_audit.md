# P38 历史端点与九个 Checkpoint

【已直接核查】以 P30-A 27 个抽样块、各臂 300 个请求为准。六臂共 1,800 条原始/结果逐条按 Sample ID、条件、晶系、模型 SHA 对账。每个原始批和结果文件的 SHA 与 P30 封存清单一致。P28 处理首个 EOS、不将 EOS 后续写作为结构文本，重算的字符串、EOS 下标与状态完全匹配。合法请求保持同一 183 个 Token ID、415 步、T=.9、top-k=50、top-p=.9。模型为 P14 原任务训练权重；同时核对了本地训练源提交和数据划分身份。[权重及源码锁](../data/historical_lock.json) · [逐请求身份](../data/request_manifest.jsonl.gz) · [P28](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md)

| 任务 | 训练 Seed | 冻结目录 | 权重 SHA256 | 输入属性 |
| --- | --- | --- | --- | --- |
| eform | 42 | baseline_eform_seed42 | 9ad96e171646421ddf61bed23ec85a90f61217054cc565aa5773df33901858ab | formation_energy_per_atom |
| eform | 43 | baseline_eform_seed43 | a59aff4646239c4a903ced93a7da4e9904de180537ac186208a739f035015fc8 | formation_energy_per_atom |
| eform | 44 | baseline_eform_seed44 | 0dab3a2be95145ef62619c00c0af12a51b2f06a9859c75b477254a1b771b68dc | formation_energy_per_atom |
| bandgap | 42 | baseline_bandgap_seed42 | ad409397ef4f64398c3563f45a7c92fb57647d6140e114232e1e59336f1754b3 | band_gap |
| bandgap | 43 | baseline_bandgap_seed43 | 7abb4be41104364ba40ada156f6c6ca4b167d407b34ebfe8003083ca16785a1d | band_gap |
| bandgap | 44 | baseline_bandgap_seed44 | 7815977f1dd78358bca83232c4e33a28913f6149cbc5a8ef2638ff1e6d0f0b87 | band_gap |
| joint | 42 | baseline_joint_seed42 | 0e754948f630b655ecb002632c8cb2c7b702cbfe0e5c3782b5f5bbb2b92ff0b2 | formation_energy_per_atom, band_gap |
| joint | 43 | baseline_joint_seed43 | e674bde478800ae2d7b3e759826c60aa148763f72ddf32f6d1cd2ffdd98aa29e | formation_energy_per_atom, band_gap |
| joint | 44 | baseline_joint_seed44 | 006e8c3d9bd48c9f2415039aa44a4a5af54c3f71e215481b6aa65c1a54254ee7 | formation_energy_per_atom, band_gap |

| 臂 | 请求 | 词法 | 解析 | 原生图 | 重构 | 合理 | 合理唯一 | 平均生成有效步 | 平均 EOS 下标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | 300 | 286 | 244 | 84 | 83 | 83 | 83 | 162.5 | 160.7 |
| C1 | 300 | 208 | 155 | 143 | 134 | 134 | 134 | 204.3 | 199.7 |
| N1 | 300 | 285 | 243 | 96 | 95 | 95 | 95 | 160.5 | 158.6 |
| N2 | 300 | 228 | 175 | 163 | 153 | 153 | 153 | 196.7 | 193.5 |
| C2 | 300 | 294 | 294 | 280 | 247 | 247 | 246 | 208.4 | 203.2 |
| C3 | 300 | 293 | 293 | 293 | 258 | 258 | 257 | 210.7 | 205.6 |

有效生成步含首 EOS；无 EOS 时按 415 计。平均 EOS 仅在有 EOS 时报告。GPU 原生每请求保存全部 415 步，展示的有效长度忽略其后序列。九权重与任务分层独立保留，C2 的多出结构来自另一解码策略。失败类型、任务与 Seed 级端点见以下数据。[历史回执](../data/historical_receipt.json) · [P30 六臂完整表](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P16 组件](../../P16_constraint_validation/reports/P16_component_ablation.md)
