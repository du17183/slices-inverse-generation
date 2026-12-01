# 结构重构 DPO Pilot 判定

**BLOCKED。** 101 个合格负例在两次独立 CPU 冻结后端任务中均复现，按同一 Checkpoint、属性目标、晶系、C2 与配对长度规则合成 56 对，训练 44、留出 12。预先锁定至少 60 对，数量未通过。未加载 CUDA、未训练 P1/P2/P3、未生成新候选。继续训练、RFT、DPO、三种子稳定性和多样性效应均无实测结果。

【已直接核查】标准 DPO 的 CPU 合同已通过。使用原 MatterGPT 的条件入口，teacher forcing 以 BOS 启动，所有正文 token 和首 EOS 都计入序列 logp，右侧 padding 与条件投影不上监督位置。DPO 取两个完整序列 logp 相对冻结 M1 的差，再施加 β 和 logsigmoid。CPU 参考与策略相同时损失为 ln2，梯度方向通过，四类非法正文被拒绝。本轮未采用按长度归一化的 DPO。生成源 Checkpoint 概率及冻结 P17 Seed 42 eform M1 参考概率分别保存。

如果以后获得满足同一门槛的新冻结语料，既定单种子 Pilot 各有 P0 原 M1、P1 原认证序列 MLE、P2 同 Winner RFT、P3 标准 DPO。学习率 1e−5、β=.1，80 updates。三臂使用等 token、更新数和实际行数的完整序列计划，由 CPU 预算构造器先验验证。P2 保留 P3 的全部 Winner 曝光，再从同一 Winner 池补齐 P3 所用的 Loser 预算。每臂共用初始权重和条件，并报告实耗 token 及 P1 的独立认证原始数据来源。验证保留 winner/loser logp、偏好准确率、margin、真实词表 KL 及 Validation NLL。无符合门槛的 P31 Pilot 成本或结构结果可报告。

[官方 DPO 论文](https://arxiv.org/abs/2305.18290) · [官方损失源码](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/trainers.py#L45) · [CPU 合同](../data/dpo_cpu_contract.json) · [预算器](../src/prep_dpo31.py) · [数据门](../data/preference_gate.json)
