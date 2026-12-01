# 晶体核的 PSD 与独立评价

用于选择的 P30 相似度是三项的非负组合。0.75 乘归一化径向分布 Gram，0.15 乘归一化组成 Gram，0.10 乘 ln(V/atom) 上的 Laplace kernel。三项均 PSD，组合具有 Hilbert 特征表示 S。P30 的输出诊断距离 1−S（剪裁后）可以继续用于评价，对其再平方做任意 Gaussian 没有 PSD 保证。本次 126 个严格池中有 **70** 个这样的直接 RBF 出现负特征值，最小 -0.088257。

使用真正的平方 Hilbert 距离 $d_{ij}^2=S_{ii}+S_{jj}-2S_{ij}$ 构造 $K_{ij}=\exp[-d_{ij}^2/(2\sigma^2)]$。带宽取池内非零 chordal distance 的中位数。Gaussian kernel 在该 Hilbert 距离上 PSD，正的对角权重保持 PSD。对称性、特征值与主子式计算全部通过，实测最小特征值 0.00162356。没有用特征值裁剪伪装 PSD。

Q0 的 q 全部为 1。Q1 用 $q_i=\exp[(ar\ell_i-\max_jar\ell_j)/2]$，每 token 平均 logp 用同源原模型及首 EOS，不拟合结构质量概率。100% 合理且唯一来自所有方法共享的筛选口径。属性代理仅用于事后描述。每个完整集合的概率按主子式精确归一，再以锁定 RNG 取 96 个集合，集合是有限抽样结果，评估先取同池期望近似。

独立几何端点从同结构的 primitive/reduced 表示计算最多 8 个周期近邻上的无元素标识 $q_4,q_6,q_8$ 和近远邻距离比，取每结构的均值、标准差、中位数。使用欧氏距离除以 √12，另报告最小距离、平均最近邻和原池到选中结构的平均最近距离。该端点的角分布和局部形状未进入 DPP kernel，也未用于决定超参数。结构簇是独立度量在冻结 .35 阈值以及 average linkage 下的分组，当前阈值较粗，应结合连续距离与晶系数解读。组成 Jaccard 和 spglib 晶系单列。

[逐池 PSD 审计](../data/kernel_audit.csv) · [独立特征源码](../src/select31.py) · [上游分布交叉核对](../data/official_sampler_fixture.json)
