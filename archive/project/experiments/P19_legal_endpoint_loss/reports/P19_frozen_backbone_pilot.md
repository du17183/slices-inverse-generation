# Frozen-Backbone CPU Objective Pilot

## 历史接口和数据身份

P18 的归档包含图状态、端点标签和合法集合位图。其计算标签可复用并已回放核验。未在 P18 找到原生 M1 的完整 512 维状态或 183 词 logits。P18 的共享 C2 端点 probe 相对有限词法特征曾将 Top‑1 提高 2.84 pp，同时使合法 CE 增加 0.3344 nat。P17 Cross-Attention 结论为 STOP，联合任务的基础架构额外训练臂 M1 可复用。

[早期 P18 Probe](../../P18_graph_attention_cpu/reports/P18_graph_probe_results.md) · [P18 因果审计](../../P18_graph_attention_cpu/reports/P18_causality_audit.md) · [P18 架构建议](../../P18_graph_attention_cpu/reports/P18_architecture_proposal.md) · [P17 决策](../../P17_cross_attention/reports/P17_decision.md)

冻结原生联合属性、seed 42 M1 以 `weights_only=True` 在 CPU strict 加载，权重 SHA256 为 `54f6997e6c5c7b392b72c81826e5b1ad3c6e0e2fbeaca293e27e1fa3d9875ba1`。输入含形成能、带隙及各样本记录中的晶系条件，按原生联合任务管线编码。观测原生 LM Head 输入，使用模型本身的条件前缀对齐方式复现全部 750×415×183 个 logits，最大绝对差 0。头部无 bias，与输入 embedding 分别存储。缓存覆盖 20 个分片，逐位置保存状态、完整 logits、真值词 ID、合法位图、端点角色及 Group ID。用 Group ID 和位置 t 链接原始序列及可见图状态。

[缓存与 SHA](../data/cache_manifest.json) · [缓存提取](../src/cache_forward.py) · [模型](../../P17_cross_attention/runs/joint/42/M1/model.pt)

## 对照和选权

固定 256/256 个互不相交训练 Group ID，80 个独立调权组，两组各 79 个确认 Group ID。两个 panel 共享 M1 和调权划分，训练和确认样本分别独立。原测试集不参与。每组 9 个头，从同一原 LM Head 克隆 93,696 个参数，逐步使用相同的样本顺序。主干 eval 且冻结。各臂 FP32 AdamW 更新 120 次，batch 8，学习率 1e−4，β=(0.9,0.95)，weight decay 0.1。数据顺序留档，固定最后一步。初始 M1 额外作为零更新参考。

原生 L0 对所有 415 位置求均值，保留 EOS 和 PAD。L1/L2 对端点另取均值。分别在 80 个调权 Group ID 上比较 λ={0.25,0.5,1,2}，对 panel 等权取最小合法 CE。先封存 **L1=0.25、L2=2**，再输出确认预测。相同 λ 结果作为敏感性分析。所有头训练有限值通过。

确认区间按 Group ID 配对，先晶体内按角色平均，再按组等权，最后两个 panel 等权。按 panel 分层 bootstrap 10,000 次。主要估计限定候选数≥2 并单列含全部候选的结果。冻结主干、单个历史 Checkpoint 与两套结构划分限定了外推范围。

[预注册](../configs/preregistered.md) · [固定划分](../configs/panels.json) · [选权回执](../data/tuning_selection.json) · [头部训练代码](../src/head_pilot.py) · [训练顺序 1](../data/panel1_training_order.json) · [训练顺序 2](../data/panel2_training_order.json)
