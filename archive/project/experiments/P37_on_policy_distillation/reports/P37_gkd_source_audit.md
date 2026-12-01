# P37 GKD 源码与论文审计

核查日期为 2026-11-23。arXiv:2306.13649 的 ICLR 2024 论文标题为 *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*。GKD 是这篇论文提出的统一方法。它以 λ 混合固定数据和当前学生生成数据，并允许选择前向 KL、反向 KL 或广义 JSD。λ=1 表示全在线，λ=0 表示固定样本训练。采样轨迹不传播梯度，训练用固定轨迹的逐位置损失。MiniLLM 是独立论文 arXiv:2306.08543，v6 标题为 *MiniLLM: On-Policy Distillation of Large Language Models*。它用学生生成与逆向 KL，和本轮在线 JSD 不同。[GKD §2–3](https://arxiv.org/html/2306.13649) · [MiniLLM v6](https://arxiv.org/abs/2306.08543v6) · [MiniLLM 作者代码](https://github.com/microsoft/LMOps/tree/main/minillm)

审阅了 Hugging Face TRL 官方 main 的实验 GKDTrainer。以 p 表示学生、q 表示教师，代码的 β 是**教师权重**。当 0<β<1 时，混合分布 m=(1−β)p+βq，目标是 (1−β)KL(p∥m)+βKL(q∥m)。β=0 分支显式计算 KL(q∥p)，β=1 显式计算 KL(p∥q)。两个端点是代码定义的 KL 特例；把 β 直接带入内部 JSD 表达式只会得到零。用户协议的内部公式以 β 加权学生。P37 用 β=0.5，两套符号写法给出相同的标准 JSD。通用 TRL 逐位置 loss 有有效 labels 掩码和全局有效 Token 归一化接口。其生成默认 top-k=0、top-p=1.0 和训练温度联用，P37 延用冻结 C0 采样的 0.9/50/0.9，训练分布温度单独为 1。[TRL 官方导引](https://huggingface.co/docs/trl/main/gkd_trainer) · [TRL 损失和端点代码](https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py#L220) · [TRL 在线抽样代码](https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py#L373)

P37 独立实现同一 JSD，并处理 C2 掩码产生的确切零。未经处理的浮点表达式会出现 0×−∞。对内部 β，m 在学生的正概率词上仍为正，KL 项仅对各自的非零质量累计。纯反向 KL 遇到 q(v)=0、p(v)>0 时发散，代码明确拒绝。CPU 同输入 β=0 与 P36 前向 KL 对齐。[P37 实现](../src/common37.py) · [CPU 实测](P37_cpu_mechanism_audit.md)

补充的 19 行 CPU 数值对照覆盖 β=0、0.25、0.5、0.75、1。对 inspected TRL 公式的最大逐 token 误差为 6.71×10⁻⁸。硬掩码条件下逆向 KL 按预期拒绝，内部 JSD 有限且非法 logit 梯度为正。[数值回放](../data/gkd_formula_cpu_replay.json)
