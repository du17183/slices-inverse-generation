# 固定整数周期图条件下的联合流

【已直接核查】使用晶格行向量矩阵 \(A\)，分数坐标行向量 \(F\)，Gram \(M=AA^\top\)，给定图 \(G=(Z,E,t)\)。边 \(i\to j\) 的 Cartesian 位移为 \((f_j-f_i+t_{ij})A\)。若参考边满足 \(t^{ref}_{\pi(i)\pi(j)}=t_{ij}U+k_j-k_i\)，则把参考几何转为输入图表示，\(A_1=UA_{ref}, F_{1,i}=(F_{ref,\pi(i)}+k_i)U^{-1}\)。这里 \(U\) 为整数幺模基变换，\(k_i\) 为整数规范偏移。训练中保持元素和整数边为输入，学习两个连续向量通道；没有训练动作。

在几何时间 \(s\in[0,1]\) 上，\(\dot M=v_M(M,F,s;G,X_0)\)，\(\dot F=v_F(M,F,s;G,X_0)\)。可检验的目标 \(\mathcal L=\mathbb E[\|\dot F_\theta-\dot F_s^*\|_{M_s}^{2}+\lambda\|\dot M_\theta-\dot M_s^*\|_{M_s,\mathrm{SPD}}^{2}]\)。它是经过配对和基底固定的监督定义，不附带物理优化保证。

[公式实现](../cpu_tests/geometry_flow.py) · [整数证书](../cpu_tests/periodic_pair.py)
