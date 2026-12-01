# P34-B｜原始 GRPO、TRL 与 MatterGPT

【已直接核查，2026-11-22】DeepSeekMath §4.1 的 outcome GRPO 对同一问句从旧策略抽组，按组居中、用标准差缩放奖励，单条 completion 使用同一 advantage。对每个有效 token 求新旧策略比，使用带 clip 的 surrogate 并加固定参考的 \(e^\delta-\delta-1\) 惩罚（\(\delta=\log\pi_\mathrm{ref}-\log\pi_\theta\)）。原始目标先按有效 completion Token 平均，再等权按组平均。GRPO 用组相对基线取代 PPO 价值模型。RFT 仅最大化成功输出的似然；MRT 在候选集合内对重新归一化的序列概率取风险期望，均无此旧策略逐 Token 裁剪比。 [原论文 §4.1](https://arxiv.org/html/2402.03300)

【已直接核查，2026-11-22】TRL 的 GRPOTrainer 为 Transformers/生成引擎建立训练接口，当前版本还提供不同的 loss_type、token/sequence importance ratio、奖励缩放和截断处理选项。默认不必等于原论文；本轮复现 outcome 的按输出长度平均。项目 MatterGPT 是双流原生 nn.Module，属性、晶系走独立张量，C2 另有持续改变的语义 mask。直接套现有 GRPOTrainer 缺模型适配、生成/正向概率接口及分组读出合同。原生 PyTorch 实现保留每个生成位和旧/当前/参考概率，含首 EOS，清除其后填充。 [TRL 文档](https://huggingface.co/docs/trl/grpo_trainer) · [TRL 源码](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py)

【设计选择】先在冻结 C0/C2 top-k/p 下审核两组奖励。训练固定走 C0 全支持分布，温度 0.9 且不截断，避免更新改变支持后 reference/old 概率变零。第一轮在线队列再次闸门。old rollout 实测逐 Token log-prob 对 teacher-forcing 回放有独立容差。当前、old、ref 使用同一个全支持 C0 变换。组方差按用户公式使用总体标准差和 epsilon。固定 β=0.04、裁剪 ε=0.2、每轮同一 old 重用两次。结构级去重和留出隔离会选择性剔除样本，保留采样总体审计并明确这是适配。每轮当前 checkpoint 重新采样。最终 C0/C2 公平评估恢复共同冻结采样参数。 [原生目标](../src/grpo_math34.py) · [训练入口](../src/grpo_pilot34.py) · [CPU 数学验证](../data/grpo_math_cpu.json)
