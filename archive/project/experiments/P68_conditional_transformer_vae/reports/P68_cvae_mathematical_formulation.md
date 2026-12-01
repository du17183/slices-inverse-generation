# 条件 Transformer VAE 数学定义

设 (c=(e,s)\)，形成能 (e\) 与 seven-way 晶系 (s\)。(q_\phi(z|S,c)=\mathcal{N}(\mu_q,\mathrm{diag}(\exp\ell_q))\)，(p_\psi(z|c)=\mathcal{N}(\mu_p,\mathrm{diag}(\exp\ell_p))\)。两 logvar 逐维夹至 ([-8,4]\)，(z\in\mathbb R^{32}\)。

重参数化 `z = q_mu + exp(q_log/2) * eps`。给定 (z,c\)，原双流 MatterGPT 的 (p_\theta(S|z,c)=\prod_t p_\theta(s_t|s_{<t},z,c)\)，从 BOS 之后累加至首个 EOS。只改变形成能条件向量 `prop_nn(e) + W_z z`，晶系通过原编码支路。有效标签 `y != -100` 获得序列负对数似然，供报告的标准 ELBO 是 `−NLL(q draw) − KL`。训练目标分子用 `NLL + β KL`，再按总有效 token 归一化。

逐维 KL 为 (\tfrac12(\ell_p-\ell_q-1+\exp(\ell_q-\ell_p)+(\mu_q-\mu_p)^2\exp(-\ell_p))\)。β 在第一个更新前为 0，在完成 400 个更新后到 1。A2 确定性控制保留相同 Encoder、Prior/预测器和注入的张量形状。A2 使用 (\mu_q\) 重构及 (\|\mu_q-\mu_p\|^2\) 匹配项，部署使用 (\mu_p\)。A1 只训练原自回归 NLL。
