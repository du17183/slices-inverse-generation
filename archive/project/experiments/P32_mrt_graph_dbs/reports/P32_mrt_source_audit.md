# P32-A｜Minimum Risk Training 原文与实现

【已直接核查】Shen 等人（ACL 2016，§3.1–3.2，式 7–14、算法 1）以整句损失 Δ(y,y*) 的后验期望为目标。全空间不可枚举，因此把参考译文放进集合，按当前模型逐词抽样至 EOS 或长度上限，并在有限抽样次数内合并重复字符串。有限候选集上，\(Q_i \propto P_\theta(y_i|x)^\alpha\)。\(\alpha\) 越小，重加权分布越平坦。论文用翻译评估量构造序列损失，训练时对模型概率求导。核查日期 2026-11-22。 [论文与 DOI](https://aclanthology.org/P16-1159/) · [归档 PDF](../external/MRT_ACL2016.pdf)

【已直接核查】令 \(\ell_i=\sum_{t\leq \mathrm{EOS}}\log p_\theta(y_{it}\mid y_{i,<t},c)\)、\(a_i=\alpha\ell_i+\log m_i\)、\(q_i=\exp(a_i-\operatorname{LSE}(a))\)。风险梯度为 \(\alpha\sum_i q_i(R_i-\bar R)\nabla_\theta\ell_i\)。对数归一化先减行最大值，保留 FP32 序列 log-prob，避免逐 Token 相乘的下溢。M3 把每个条件池的风险独立归一化，再平均。MLE 直接最小化原训练参考的 Token NLL。相同条件、序列和风险标签的重复实例可保留原样，或用 \(m_i\) 合并并得到相同期望与梯度。CPU 检查了累积 log-prob 接近 −50,000 的有限性和聚合等价性。 [风险实现](../src/risk32.py) · [训练实现](../src/mrt_pilot32.py) · [CPU 记录](../data/mrt_cpu_gate.json)

【已直接核查】P32 采用固定 M1 候选池、冻结二元重构风险、完整 P28 首 EOS、重复实例计入概率质量，并在 M3 中加成功候选的 MLE 锚点。本轮的 M3 是固定候选集上的序列风险试点。偏差来源包括固定提议分布、温度幂次、有限候选和剔除标签不明确样本。无需通过 SLI2Cry 求导；同风险的候选池没有二元排序信号。 [候选池与运行阈值](../config/design.json)
