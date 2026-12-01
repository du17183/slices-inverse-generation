# P48｜阶段式 MTP

全程优化 \(\tfrac12(L_1+\lambda_kL_2)\)。离散 2,000 步包含两个端点，原始余弦 \(q_k=(1+\cos(\pi k/1999))/2\)。由固定训练顺序计算每步有效 H2 标签数 \(N_{2,k}\) 并求 \(c=(0.5-\overline q_N)/\overline{4q(1-q)}_N\)。实际正向权重 \(w_k=q_k+4c q_k(1-q_k)\)，反向权重 \(1-w_k\)。该修正保留初末点，\(|c|<1/4\) 时保留单调性，两条路径与 W2 的累计有效辅助监督权重均精确匹配。存档每步权重与有效标签数。 [实现](../src/objectives48.py) · [CPU 测试](../logs/test_objectives48.log)

预先比较早晚训练阶段的共同开发 H1 损失。只有方向反转、前期 H2 拟合和固定权衡均提供信号才运行正反对照。最接近的已有方法直接在 MTP 上改变权重或活跃预测范围。 [分析合同](P48_preregistered_analysis.md) · [文献审计](P48_literature_and_source_audit.md)
