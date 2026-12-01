# 三种目标与合法概率质量

在预测位置 $t$，令 $h_t$ 只依赖可见前缀与外部性质条件。原生联合条件 M1 的输出为 $z_t=Wh_t$。MatterGPT v4.0.2 的 `head` 是无偏置 512→183 线性层，和输入词嵌入分开。CPU 实验使用冻结原生目标的均值实现，包含固定窗口内的 EOS 和 PAD。训练位置 $E$ 的辅助损失再按端点数独立平均。

```math
L_0 = L_{AR} = \operatorname{mean}_{t}\left[
\operatorname{LSE}_{v\in V} z_{t,v} - z_{t,y_t}
\right]
```

```math
L_1 = L_{AR} + \lambda_w\operatorname{mean}_{t\in E}
\left[\operatorname{LSE}_{v\in V} z_{t,v} - z_{t,y_t}\right],
\qquad
L_2 = L_{AR} + \lambda_l\operatorname{mean}_{t\in E}
\left[\operatorname{LSE}_{v\in A_t} z_{t,v} - z_{t,y_t}\right].
```

令 $p=\operatorname{softmax}(z)$，$M_A=\sum_{i\in A_t}p_i$，且 $q_i=p_i/M_A$ 对合法 $i$ 成立。假定真值在集合内，有

```math
p_y=M_Aq_y,\qquad CE_V=CE_A -\log M_A.
```

因而相同权重时 $L_1-L_2=\lambda\operatorname{mean}_{E}[-\log M_A]$。L1 辅助项同时优化候选内部概率和分给全体合法候选的概率质量。L2 辅助项只对候选内部归一化。两者都保留 $L_{AR}$。

端点位置的辅助梯度（省略共用系数 $\lambda/|E|$）为

```math
\partial_{z_i} CE_V=p_i-\mathbf{1}[i=y],
\qquad
\partial_{z_i} CE_A=\mathbf{1}[i\in A]\left(q_i-\mathbf{1}[i=y]\right).
```

L2 辅助项对所有合法 logits 的共同平移不敏感，在非法 logits 上辅助梯度为零。其合法分量和为零。该梯度方向仍可以改变合法 logits 的指数和。共享线性层也会把更新传到其他位置，因此梯度支持集无法保证合法 mass 不变。只有一个合法且为真值的候选时，L2 辅助损失与梯度都为零。没有端点时辅助项为零。集合为空、真值不在集合、非有限 logit 或越界真值会显式拒绝。没有额外 EOS 或概率质量辅助项。

损失使用 logsumexp 等价的交叉熵实现，等权差分由独立测试验证。 [目标代码](../src/objectives.py) · [梯度与数值测试](../src/test_objectives.py) · [原生模型](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L319)
