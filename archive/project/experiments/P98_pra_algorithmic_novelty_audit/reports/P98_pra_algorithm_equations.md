# P98-A PRA 概率、梯度及归一化

令批为 B、已消费序列长度 T、隐藏宽度 H=512、声明上限 N=20、指针维度 D=96、词表 V=183。h 为 [B,T,H]，原词表 z 为 [B,T,V]，声明键为 [B,N,D]，点积及 pointer 分布为 [B,T,N]，Gate 为 [B,T,1]。增量时 T=1。

1. q_bt = W_q h_bt，k_bj = W_k h_b,d(j)，且 d(j)=first+j（批量 gather 超过 T−1 时截到 T−1）。合法路由下，可见条件 d(j)≤t，因为此时已经消费 x_t。p_bt(j)=softmax_S(q·k_j/√96)；候选外为零。H_ptr = −∑p_j ln p_j，原生模型无需计算熵，历史诊断取该量。
2. a = sigmoid(w_gᵀh+b_g)，b_g 初始化为 −10、w_g 全零；起始门约 4.54×10⁻⁵。Z = logsumexp(z)。普通位置保留 z；开路时 `mixed_logits[v] = log((1−a)exp(z_v) + exp(Z)a P_ref(v))`，P_ref(v)=∑_(j:m(j)=v) p_j。源码用 logsigmoid、logaddexp、scatter，未加 epsilon 平滑。Gate 初始化接近原头，不是严格恒等，完全关闭模块则返回原头。诊断的 entropy clip 仅用于 log 检查，不进入真实模型。
3. 数学证明：m(j)=STOI[str(j)] 对索引 0…19 是单射，scatter 无覆盖碰撞，概率推送仍归一化。开路时 ∑exp(mixed_logits)=exp(Z)((1−a)+a)=exp(Z)，所以 softmax 得凸组合；关路时 softmax(z) 合法。浮点约等于，历史归档真值概率逐端点验证容差 rtol 3×10⁻⁵、atol 2×10⁻⁶。空路由内部 safe 槽避免全 −∞，关路最终不使用它。
4. 记真值 y，p= P_vocab(y)，b=P_ref(y)。活跃训练位置损失 ℓ=−ln((1−a)p+ab)。对门 preactivation u，∂ℓ/∂u=−a(1−a)(b−p)/P(y)。可见数字 y 的 pointer logits 梯度为责任份额 ab/P(y) 乘以 (p_j−1[j=m⁻¹(y)])；词表流梯度是剩余责任份额 (1−a)p/P(y) 乘以普通 CE 梯度。在开路但非数字真值，b=0，pointer 支路无该样本数据梯度，门仍会受惩罚。关闭路由回到原 CE；ignore_index=−100 不参与。训练回传到共同隐藏状态、原头、Q/K、门；离散解析、掩码、索引本身无梯度。
5. C2 解码在融合后应用 temperature 与合法掩码，再执行 top-k/top-p。正 temperature 缩放与布尔掩码的顺序不改变支持。即使裸指针候选 S 是已声明节点，词表分支仍可给不可用数字概率，PRA 并不保证闭合。对纯限制步骤，有 P_C2(v)=1[v∈L]P_mix(v)/P_mix(L)（另有采样变换），所以非平凡 Gate 可改变 C2 支持内概率。

[模型实现](../../P92_structured_transformer_architecture/src/models92.py:159) · [原诊断逐样本概率验证](../../P93_pra_k2_synergy_validation/src/diagnostics93.py:127)
