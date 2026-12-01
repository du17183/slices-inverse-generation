# MatterGPT 检查点与条件接口

【已直接核查】P3 明确 STOP 在 rank budget 安全门，未产出训练权重。其他阶段有兼容的本地模型。P1.5 seed 42 与 P1.6 seeds 43、44、45 四份 `clean.pt` 绑定相同的固定 1903/238/238 划分。六个本地文件（含 Legacy 的 smoke 和 formal）重新计算 SHA 后，与固定全部 183 个 Token 字符和顺序逐项一致，配置为 415 窗、2 性质、7 类晶系、8 层 8 头、512 隐维、51,371,008 参数。使用本地 einops 和权重安全加载，`strict=True`、CPU tensor mmap、零缺键/多键，全部通过，CUDA 未初始化。未执行真实模型前向。 [P3 判定](../../20261121_compute-1_pgcd_p3/reports/GO_STOP_Decision.md) · [全部 SHA、配置与路径](local_checkpoints.json) · [首次依赖错误](archive_attempt01_missing_einops.log) · [终次日志](archive_run.log)

【已直接核查】上游 `model.py:190–203,268–313` 使用联合的 `Linear(2,512)` 投影性质向量，单独学习晶系条件嵌入和 token/type/位置嵌入。性质与晶系都进入输入 token 的条件融合。训练数据整理的顺序为 formation_energy_per_atom 后 band_gap，推理由历史脚本按此传入。CPU 检查确认的是张量架构身份，响应证据来自历史已跑的双条件生成。 [固定源码](https://github.com/xiaohang007/SLICES/blob/94ef8e079b69c37138159805e3c701b8df87a5d7/MatterGPT/1_train_generate/model.py#L190) · [P1.6 三种子记录](../../../slices_baseline_diagnostic_20261120/p16_20261120/reports/P16C_multiseed_validation.md)

【由数据推断】若后续获准比较，优先锁 P1.6 seed 43 作为共享工程基线，选择依据是已有封存 SHA 与可用原生臂记录，而非测试得分。全 SHA `a6cf30662333c84543444adb2f80a292ac71b1dac8e4a4fcc431ddcc7b41cbc7`。P1.6 的 44/45 可用作在已有训练复本上的外推。旧 Legacy 两 checkpoint 虽接口一致，原始 train/validation 与固定三折的关系不同，只用于追溯自己的历史产物。没有可认证的同配置作者权重，未尝试词表或位置迁移。 [P2 兼容性审计](../../20261121_compute-1_pgcd_p2/Tokenizer_Compatibility_Report.md)
