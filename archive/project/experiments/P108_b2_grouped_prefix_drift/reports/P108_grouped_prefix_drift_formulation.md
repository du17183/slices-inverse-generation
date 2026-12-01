# Grouped Prefix Drift 的原始定义与可证伪形式

## P106 C11 原始任务

【已直接核查】P106-C11 的原文数学简写为 $\min L_{\rm new}$ subject to $\max_s E_{h\sim \pi_0,s} KL(q_0\|q_{\theta})\leq\epsilon_s$。可执行的逐组版本是对每个 $s$ 有 $E[KL]\leq\epsilon_s$；若用单个 max，需比较 $\max_s(E[KL]-\epsilon_s)\leq0$。锚是固定早停前的独立非测试**同一前缀**，$q$ 在冻结 C2 支持内，按覆盖、长度、组成等结构分层，分别用乘子保护尾部。对照同强度一项 KL、冻结、早停 MLE 与 K2；主要看库外合理唯一率与合法前缀 KL 的关系，双代理分开。P106 将它排 3（6.45），收益假设来自 P77 的退化与 P78 的强早停对照；准入阻断是新颖性与监督，未写死组分箱、阈值、对偶训练或如何验证漂移对终点的预测力。

[原定义](../../P106_second_innovation_large_scale_search/reports/P106_algorithm_candidate_catalog.md#c11-按结构覆盖分层的前缀漂移信赖域) · [排名](../../P106_second_innovation_large_scale_search/reports/P106_candidate_ranking.md) · [可行性](../../P106_second_innovation_large_scale_search/reports/P106_candidate_feasibility.md) · [最小实验](../../P106_second_innovation_large_scale_search/reports/P106_top3_experiment_designs.md)。

## P108 比较空间

令 $h_i=x_{<t_i}$，$c$ 为属性+晶系，$p_i(v)=\mathrm{softmax}\,z_\theta(h_i,c)_v$ 作用于全 183 词。由冻结 C2 得 $A_i$，合法质量 $m_i=\sum_{v\in A_i}p_i(v)$，合法条件分布 $p_i^A(v)=p_i(v)/m_i$。经认证的语义映射 $\phi_i:A_i\rightarrow\Omega_g$ 将同一端点角色和节点、元素与周期平移事件映射至公共坐标。仅在该映射为有证书的双射时比较 $q_i=\phi_{i\#}p_i^A$。本次只有固定原子 ID 的身份对齐；不同坐标或支持报告差集与质量，不零填。可以研究有证据的多对一事件映射，但不能臆造已未完成的完整事件概率，完整边多 Token 若求联合概率必须另有每个候选历史的条件分布。

报告 $\operatorname{JS}(q_i,q_j)$、$\mathrm{TV}=\tfrac12\sum |q_i-q_j|$、方向 KL、带并列秩的 Spearman。相同且合法的监督事件才计算配对 $\Delta\mathrm{NLL}=-\log q_j(y)+\log q_i(y)$。完整下一边的序列标签只作冲突审计。空集标终止现象，单一合法项不推断概率稳定。未过认证的弱组只算词汇坐标原始 JS。预测量保持在 top-k/p 前。

全词 KL 可以精确分解为
\[
KL(p\|r)=KL(\mathrm{Bern}(m_p)\|\mathrm{Bern}(m_r))+m_p KL(p^A\|r^A)+(1-m_p)KL(p^{\neg A}\|r^{\neg A}).
\]
这解释了为何只保留 masked KL 会遗漏原始合法质量。CPU 反例：$p=(.45,.45,.1),r=(.05,.05,.9)$，合法前两项的 JS=0，合法质量为 .9 与 .1。

## 五个目标的数学关系

1. **组均值 KL。** $J_g=\frac1n\sum_i KL(q_i\|\bar q)$，$\bar q=\frac1n\sum_i q_i$。对任意共同 $r$，$\frac1n\sum_i KL(q_i\|r)=J_g+KL(\bar q\|r)$。$J_g$ 是广义 JS，等于组内表示索引与事件的互信息。两视图恰为两分布 JS。
2. **两两 JS。** $J_{\text{pair},g}={2}[n(n-1)]^{-1}\sum_{i<j}\mathrm{JS}(q_i,q_j)$。$n>2$ 与组均值 KL 通常不同，直接求和 $O(n^2S)$；平均中心 $O(nS)$（$S=|\Omega_g|$）。两者共享把组内成员拉近的目标。
3. **条件化组内离散度。** $\sum_g w_g J_g$，在结构状态、属性与角色认证后分层。权重例如结构均匀再组均匀；若实际全组同样权重，这是普通支持对齐的一致性正则。跨组护栏须对同作用域内已认证不同条件/结构的预测变化分别比较。
4. **对比前缀一致性。** 对表示 $f_i$ 用 $\ell=-\log\big[e^{\mathrm{sim}(f_i,f_+)/\tau}/\sum_{j\in V_i}e^{\mathrm{sim}(f_i,f_j)/\tau}\big]$。需要真实正例、具有互斥未来的负例与任务独立验证。两个不同部分图可共享正确后继，强制负例存在反效果。
5. **组级校准。** 如果有从环境采样的独立后继 $e_j$，以频率 $r_g$ 估计事件分布，并用 $-\sum_e r_g(e)\log \bar q_g(e)$ 或 Brier 校准。只有一份 teacher 序列和它的重排时频率由序列化规则决定。无法认证为目标的真实分布。

【由数学推导】当两个前缀正确事件分别是 $a,b$，各自预测为点质量，平均中心等概率。用一份共享预测替代会至少增加平均监督 NLL $\log 2$。保持组内 JS 小可能损害节点引用、条件敏感性或覆盖。P108 的分组假设和对齐合同是可审计的诊断增量，现有数据不支持独立的新优化目标。

[CPU 参考实现](../src/grouped_drift_objective.py) · [六项数学测试](../logs/diagnostic_tests.log)。

