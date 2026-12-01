# P44 初始化与实现审计

**【已直接核查】CPU 合同通过。** 三臂都使用 P27 认证的上游 MatterGPT Seed 42 未训练权重 `experiments/P27_pretrain_transfer/init/seed42_untrained.pt`，SHA256 `2b5a7ceb2cf8c66e93392aa2a2b1146e295188dfc8b302d6338d103bdf930dcd`。CPU strict load 51,370,496 个参数，两个条件流各 8 层、8 heads、宽 512。原词嵌入与非绑定 LM Head 均为 183×512，学得位置表为 1×415×512。Causal Self Attention、EOS、PAD、条件层保持原样。首 BOS 为 `>`，首 EOS 为 `<`，尾部 PAD 同 EOS ID，用长度和 −100 赋义。

| 权重 | 来源和角色 | 是否用于三臂初始化 |
| --- | --- | --- |
| P27 seed42_untrained | upstream 同架构随机 Seed 42 冻结快照，无梯度更新 | 是 |
| P14 baseline_eform_seed42 / P17 M0 | 形成能监督开发权重；P43 meta 检查曾使用 | 否 |
| P17 M1 | 监督续训端点 | 否 |
| P27 runs/42/pretrain/model.pt | P27 已完成的无条件普通 MLE 权重，已看过 B | 否 |
| P43 CPU Probe | 传统分层词频表，P40 历史 logits 作额外审计 | 无 Transformer 初始化资产 |
| 官方发布 MatterGPT 权重 | 与当前 v4.0.2 工程数据契约须独立认证 | 否 |

【已直接核查】P43 75 项交付文件 SHA 均通过。三臂分别 strict 加载相同权重之后独立训练，A 微调从同臂固定 B 最终轮继续，优化器按同一配置重新初始化。CPU 逐条验证 P43 原 D2/D3 保存掩码和 `compat43.pack` 回填，21,680 B 训练及 1,141 B 验证每条的有效标签数和原始 ID 一致，D3 无半边遮蔽。独立复跑 P43 原 CPU 计数探针，两个留出分区与封存统计字典完全一致；该审计重建历史频数表，正式 P44 只训练 M0/M1/M2，没有 D5 模型训练或生成。已有 P27 时间与端点口径由 P28 首 EOS 复查纠正。P27 的预训练权重在等计算量真实生成对照中没有获稳定增量。

首次 CPU 预检引用的 P16 配置路径指错，修复路径后完整复核。首次 GPU 启动脚本在查询 GPU 后、任何 CUDA 初始化前因缺少 os 导入退出，未产生检查点、更新或结果。原日志和首轮校验散列保留，第二次使用同一 UUID 重过空闲门；首次 7.86 秒纳入保守计费。没有改变算法、预算、seed、数据及停止规则。[初始化证据](../../P27_pretrain_transfer/reports/P27_initialization_audit.md) · [P44 前置回执](../data/preflight.json) · [P43 复跑](../data/p43_cpu_replay.json) · [失败留证](../data/pre_cuda_attempt_001/) · [P28 读出复查](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md)。

GPU 结果保存后，第一次 CPU 重构的 spawn worker 把历史训练目录中的 `slices.py` 解析成 `slices`，掩盖了原生 `slices.core` 包；退出前无 CIF。按 P37 已验证方式在 P44 的 worker 入口显式优先导入原生包，并另用新运行目录重构相同 768 条原始 ID。该修复没有训练、补采样、改评价指标或增加 GPU 成本。[第一次 CPU 失败](../data/cpu_import_attempt_001/)。
