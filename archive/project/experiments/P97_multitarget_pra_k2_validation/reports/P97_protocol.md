# P97 冻结正式协议

【已直接核查】4 方法、3 训练 Seed、4 个固定形成能目标，每格 200 条已封存请求。同一 Seed 跨目标和实验臂共享相同位置 RNG、晶系和请求配对身份。固定 P93 早已选定的 2,000 步检查点。所有 T3 请求也为新请求。区间口径、阈值与正式主终点见封存件。

【已直接核查】主推理复用 P93 原生 C2 与缓存，形成能条件标量输入保持原物理单位。PRA 只查已声明节点。K2 辅助头只保留在原 checkpoint，不参与自回归。没有训练或额外的 GPU 角色归因推理。

【已直接核查】P96 代码与资产继续使用 Git 基础提交 94ef8e079b69c37138159805e3c701b8df87a5d7，执行 strategy4、econnn、原 L-BFGS-B、OAM-S 力精修、90 秒外部截止。使用冻结几何规则和唯一 CIF 状态合同。CIF、未四舍五入终态 JSON、代理输入均绑定 SHA。对同一终态既运行官方 P76R ALIGNN，也运行冻结 NequIP-OAM-L 减元素参考 P0。匹配使用双向 StructureMatcher，ltol=.2、stol=.3、angle_tol=5、primitive_cell=True、scale=True、attempt_supercell=False。各目标分别对同一共同参考 24,500 和名义扩展参考 23,583 匹配。

[预注册](../manifests/prereg.md) · [请求封存](../manifests/formal_requests.sha256) · [原 P96 验收](../../P96_component_aware_backend_repair/README.md) · [原统计协议](../../P82_large_scale_conditional_control_replication/reports/P82_protocol.md)
