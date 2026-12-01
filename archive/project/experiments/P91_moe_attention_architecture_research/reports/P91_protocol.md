# P91 Seed 9101 冻结合同

复用 P90 的 D20000、预训练、优化器、32 条训练批、2000 次更新、C2 及 −1.00±0.35 eV/atom 窗口。开发为每检查点 200 条，正式为每臂 300 条，独立源组和采样 RNG。选步最大化开发集联合产出，需在冻结 F0 库外率 −5 pp 之内，距合格最高值小于 1 pp 优先最早。固定正式首 100 条做 C0、等 200 万主 Token、实际更新 CUDA 60 秒及实际持卡 117–120 秒比较。相同总参数用 DenseExperts−SwitchMass，相同激活宽度用 MLE−SwitchMass/SharedResidual，宽 FFN 分离按输入混合的影响。保留 CPU/GPU FLOPs 估算和真实时间差。

历史相同 Switch、FineShared、QK-Norm 和 Talking-Heads 结果只读引用。DenseExperts 在 9101 重跑以实现用户指定的新 Seed 同队列容量配对。DenseWide 为固定混合权重控制。SwitchMass 使用活动专家概率相对固定迁移路由的校准，SharedResidual 用共享半宽与一个独立半宽路由。CausalSoft 是前缀槽适配，原版 SoftMoE 与 Expert Choice 因整序列未来依赖接受 CPU 验证。QKNormLate 仅最后两层，TalkPostLate 仅混合 softmax 后注意力图。第三 Attention 留空，避免重复。因果与 415/full-KV 合同、初始 logits、梯度、GPU 12 批及保存回检沿用 P90，并添加路由不变量。

请求组配对 Bootstrap 4000 次，Seed 910041。质量门为 ALIGNN 点差≥3 pp 且区间下界>0 或 P0≥2 pp 且区间下界>0，同时合理率和库外点差≥−2 pp、库外区间下界≥−2 pp、P0 区间上界≥0。效率门要求质量护栏、ALIGNN 请求级非劣界 −2 pp、实测训练或推理节省≥20%、容量或缓存节省≥10%。容量对照不参加晋级。最多两个 MoE、两个 Attention 进入独立复验。组合需要两组件先独立通过，实际组合仍受独立预算与复验结果约束。

仅 compute-2 GPU0、6 共享，合计硬上限 28,800 持卡秒。阶段上限优先约束全任务。未见 P89 复验产物，FixedCoverage 与组合单列。现有评价器为代理。
