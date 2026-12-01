# 吸收扩散及 SUBS

对有效序列槽，前向 \(q(x_t|x_0)=\alpha(t)\delta_{x_0}+(1-\alpha(t))\delta_{\text{MASK}}\)。使用作者 loglinear 默认 \(\epsilon=.001\)，\(\sigma(t)=-\log[1-(1-\epsilon)t]\)、\(\alpha=e^{-\sigma}\)。训练选 stratified antithetic \(t\in[.001,1]\)。由 \(\dot\sigma/\mathrm{expm1}(\sigma)=1/t\)，损失为
\[
-\frac{1}{\#\mathrm{nonpad}}\sum_{ij}\mathbf{1}_{x_{t,ij}=\mathrm{MASK}}\,
\log p_\theta(x_{0,ij}|x_{t,i},c_i)/t_i .
\]
SUBS 在已知 Token 上是 delta，loss 正好零。普通随机 MLM 的 loss 通常按遮蔽数平均且无时间反向链，本式保留时间权重和实际 mask 过程，也按全部真实 Token 归一化。

对 \(t>s\)，未知槽以 \((1-\alpha_s)/(1-\alpha_t)=s/t\) 保持 MASK，否则从 clean 分布抽样；已经揭示槽永不变化。实现用等价 Bernoulli 及独立类别随机数而非直接多项式采样，32 工程及正式 16 步共享 tape，最后 s=0 完全揭示。局部编辑以指定位置全 MASK 为起点，BOS/EOS/PAD 在可写位置的输出概率为零。obs 槽从始至终拷贝，未篡改未遮蔽条件。

[作者实现](../official_repositories/mdlm/diffusion.py#L612) · [CPU 逐项对照](../logs/cpu_tests.log)
