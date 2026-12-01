# P114 历史数据与复用范围

【已核查】P113 八单元共用冻结 C2，四个模型各在 9301、9302、9303 的 step 2000 上生成。104 个不同组成条件，每目标每模型每训练 seed 有 8 条请求，按 D2 或 D4 保留 3 个槽。每个模型 2,496 个候选，每个选择单元 936 个槽。四模型共 9,984 个请求，重算 2,496 个跨模型随机 tape，模型之间提示、属性、晶系、组成与抽样位置一致。D2 与 D4 共享同一候选池。本轮不把其输出重复算作新增候选。原 P113 SHA256SUMS 为 `5e6f08d9969aca99031bb5e465d8db0c0321bc6340554ea64011949ee9066116`。[协议](../manifests/analysis_contract.md) · [训练身份及配置](../manifests/source_identities.json) · [配对回放](../manifests/replay_verification.json)。

【已核查】2,496 个选出块从原始池的 8 条重算，选择次序、E3、距离及质量指标和 P113 一致。17 个完整分母候选池效应的点估计和目标区间与 P113 一致。已逐字节核验 6,608 个原始独立 CIF 文件。9,409 条请求有候选 CIF 路径，16 条几何拒绝请求仅留原始散列。失败计入请求分母。[请求与 CIF 索引](../data/candidate_c2_replay_and_cif_index.csv) · [唯一文件索引](../data/unique_cif_asset_index.csv) · [重算验证](../manifests/statistics_verification.json)。

P113 的权重、端点指标、配对和 C2 配置均完整。现存数据足以复算全部主要生成与属性指标。这一固定 C2 设计给出 K2 在 C2 下的条件效应。要识别 C2×K2 交互，需要同队列 C2-off 臂。P46 历史上在另一任务和模型组中比较过 C0 与 C2，整体裁决 INCONCLUSIVE。P55 的约束压力交互在控制角色、难度等因素后未通过，不能代替 P113 的 C2-off 反事实。[P46 结论](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P55 约束交互](../../P55_constraint_triggered_mtp/reports/P55_decision.md)。

[原完整八组](../../P113_pra_k2_d4_triple_combination/README.md) · [P113 候选池](../../P113_pra_k2_d4_triple_combination/reports/P113_Candidate_Pool_Analysis.md) · [P113 因子结果](../../P113_pra_k2_d4_triple_combination/reports/P113_Factorial_Interaction_Analysis.md)。
