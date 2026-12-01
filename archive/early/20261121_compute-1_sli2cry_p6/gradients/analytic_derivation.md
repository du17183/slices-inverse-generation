# 原生 Stage 2 目标的分段解析导数

## 固定目标与变量

设轨迹矩阵 $A=C_0 + TZ$，其中 $C_0=B^{-1}_{:,1:c}\,\mathrm{cycle\_rep}$、$T=B^{-1}_{:,c+1:}$。$B$ 由同一周期图的 cycle/cocycle 基决定。$Z\in\mathbb R^{(N-1)\times3}$ 是余循环系数。令 $d_i=x_{g(i)}$，$g(i)$ 是原生等轴分组。度量 $G_{ii}=d_i$，$G_{ij}=C_{ij}\sqrt{d_i d_j}$，$C$ 由原生重心晶格决定。原生优化 $x=(x_{1:k},\mathrm{vec}$Z$)$，$k\in\{1,2,3\}$。

设 $u_{ij}=a_iG a_j^\mathsf T$，$M_{ij}$ 是预先生成的 GFN-FF 目标。对固定配对索引出现的每项计一次，原生目标为

$$
\begin{aligned}
L={}&\sum_{(i,i)} (u_{ii}-M_{ii})^2
+\sum_{(i,j):i\ne j}\lambda w_{ij}(u_{ij}-M_{ij})^2\\
&+\sum_{(i,i)}4\epsilon_c\left(\frac{\sigma_i}{\sqrt{\max(u_{ii},10^{-10})}}\right)^{12}
+\sum_{(p,q)\,\mathrm{uncovered}}4\epsilon_u\left(\frac{\sigma_{pq}}{r_{pq}}\right)^{12}\mathbf 1[r_{pq}<r_{c,pq}].
\end{aligned}
$$

这里 $\lambda=0.5,\epsilon_c=0,\epsilon_u=0.01$ 为当前原生默认。$R_{pq}=(S_p-S_q)A L_0$，固定生成树积分矩阵 $S$ 的每行由有符号路径累加得到。$L_0$ 是 Stage 1 固定的缩放晶格，$r_{pq}=\max(\lVert R_{pq}\rVert,10^{-8})$。此原生未覆盖项使用未折回坐标和固定晶格，不切换到当前晶格或最小镜像。P6 保持这一语义，也沿用原生配对混合参数及重复索引的处理。[官方目标](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L1545) · [解析及 AD 实现](../src/geometry.py)

## 导数

度量变量通过 $\partial d_i/\partial x_h=\mathbf1[g(i)=h]$ 传递。若 $q_i=\mathbf1[g(i)=h]/d_i$，有

$$
\partial_{x_h}G_{ij}=\tfrac12G_{ij}(q_i+q_j).
$$

该式也适用于内积矩阵对角。对 $Z$ 则有 $\mathrm dA=T\,\mathrm dZ$，目标内积变化为

$$
\mathrm du_{ij}= (\mathrm da_i)G a_j^\mathsf T + a_i G (\mathrm da_j)^\mathsf T+a_i(\mathrm dG)a_j^\mathsf T.
$$

内积残差的乘子为 $2\,(u_{ij}-M_{ij})$ 或 $2\lambda w_{ij}(u_{ij}-M_{ij})$。覆盖排斥在 $u_{ii}>10^{-10}$ 的梯度额外为 $-6L_{c,i}/u_{ii}$，低于此值为零。未覆盖排斥在 $10^{-8}<\lVert R\rVert<r_c$ 的笛卡尔梯度为 $-12 L_u R/\lVert R\rVert^2$，经 $(S_p-S_q)T$ 和 $L_0^\mathsf T$ 回传到 $Z$。未覆盖项不直接对度量变量求导。支路不活跃或距离已取下限时，局部导数为零。

严格 `r<r_c` 在 $r_c$ 处存在跳变，截断及 `max` 处没有通用经典导数。解析和 AD 计算选中支路的局部梯度，不能借此给全局光滑或收敛保证。两级中心差分和支路签名把这个问题显式分开。所有矩阵逆都在优化前。即使原先仅一条局部约束，$B^{-1}$ 与路径组合后的 $T$ 仍允许多个余循环变量同时进入残差，整个 Hessian 也可变稠密。

## 实现与预条件

B1 仅缓存 $C_0,T,S,(S_p-S_q)T$ 和 idx/角权重，直接计算被引用的内积与 pair，保留原有限差分。B2 共享一次前向和解析反向。B3 用 PyTorch CPU FP64 计算同一分支的 AD。B4 仅对未覆盖排斥用 AD，其余为解析。JAX 在固定环境不存在，因此没有安装或跑 JIT。

B5 以相同初始结构计算残差 Jacobi/Gauss–Newton 对角 $H_h=\sum_j J_{jh}^2$，对角步长 $s_h=\mathrm{clip}(\sqrt{\mathrm{median}(H_+)/\max(H_h,10^{-6}\mathrm{median}(H_+))},0.1,10)$，用 $x=\mathrm{diag}(s)z$ 做 L-BFGS-B。盒坐标精确映射，$\nabla_z L=\mathrm{diag}(s)\nabla_x L$。内部投影阈值乘 $\min(\min_h s_h,1/\max_h s_h)$，是保持物理坐标投影阈值的充分条件。另在接受步上直接检查相同 $x$ 投影阈值，目标相对容差与所有预算保持不变。计时包括预条件构造。[缩放实现](../src/paired_optimize.py) · [试验规则](../configs/protocol.json)

