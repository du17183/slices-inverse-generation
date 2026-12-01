# SLICES v4.0.2 Stage 2 源码审计

【已直接核查】读取官方 v4.0.2，commit `94ef8e079b69c37138159805e3c701b8df87a5d7`，原工作树干净。P6 仅在独立脚本和进程中包装测量入口。原生目标、默认参数和 GFN-FF 权重/参数文件已记 SHA256。[代码与输入身份](git_manifest.json)

## 调用链和优化变量

1. `SLICES.to_structures` 从原子、商图边和整数像移建立 `Net`，构建周期循环与余循环基。它先计算 GFN-FF 目标和短程参数，再求重心嵌入的度量、生成树路径和 GFN-FF 尺度修正，构造 Stage 1 结构。
2. 有余循环时，初值 $x$ 由 1、2 或 3 个独立晶格度量对角元素，以及 $3(N-1)$ 个余循环系数构成。相等轴由原生嵌入度量的对角元素精确相等判定。非对角项 $G_{ij}=C_{ij}\sqrt{d_i}\sqrt{d_j}$ 的 $C$ 固定，角度在 Stage 2 固定。拓扑决定的循环表示 `cycle_rep` 固定。原生保留了接口参数 `delta_theta`，这里不优化晶胞角。无余循环时直接复用 Stage 1，未调用 L-BFGS-B。
3. 原生默认 `lattice_shrink=1`、`lattice_expand=1.25`，对角变量界 $[d_i^0,(1.01\times1.25)^2d_i^0]$。余循环系数在 $[-0.45,+0.45]$。优化完成按原生同样的晶格 Cholesky 和生成树路径重建坐标。
4. 入口 `scipy.optimize.fmin_l_bfgs_b` 参数 `fprime=None, approx_grad=True, m=10, factr=1e7, pgtol=1e-5, epsilon=1e-8, maxfun=15000, maxiter=15000, maxls=20, callback=None`。投影梯度无穷范数或目标相对下降可使优化提前成功。相对下降阈值是 `factr * eps(float64)`，约 $2.22\times10^{-9}$。`maxfun` 在数值差分下可因最后一组梯度评估越过。SciPy 1.15.3 走 2-point 单侧有限差分，线性靠近边界时切换朝盒内方向，重复利用一次基点值。
5. 原返回三元组的第一个值直接用于重建，`warnflag/task` 未作为回退门。没有 Stage 2 优化失败自动重启。GFN 目标异常被打印，未构造目标时可在后续解包/求解失败；Stage 3 的独立 try/except 才会返回前两个结构和能量哨兵 0。Stage 3 的 MLIP 和 ASE `BFGS`/其他后端是独立配置。
   
源码定位。[原生 Stage 1–3](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L1770) · [晶格参数映射](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L1387) · [初始化和盒约束](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L1439) · [原生优化入口](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L1879) · [Stage 3 后端](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/relax_backends.py#L120) · [SciPy v1.15.3 L-BFGS-B](https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/_lbfgsb_py.py) · [同版本有限差分](https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/_numdiff.py)

## GFN-FF 数据

- `get_nbf_blist` 按输入顺序在 27 个胞复制商图边，删除穿过超胞外边界的边，去孤立点并重新编号。有限邻接表用 1 基索引。每列有 19 个邻居槽和一行实际保留计数。度 >19 取源码当前顺序前 19 个，未按距离排序。原胞边映射从第 13 个零基块提取。
- `run_gfnff_helper` 解析文本到整数组和 `(20, nat)` 表，使用 `ctypes` 的本地 GFN-FF 拓扑库（CPU）提供 `blist/vbond/alist/vangl`。运行使用 `legacy86_overlay` 模式的冻结参数。Stage 1 对中心边进行两向匹配。对角目标为舍入到 5 位的 $(r_0\times0.529177\times1.05\times\text{bond_scaling})^2$。默认 `bond_scaling=1.05`，两个 1.05 均保留。角项为 $\pm\sqrt{M_{ii}M_{jj}}\cos\theta_0$，符号来自边方向。角权重取绝对值后归一化并舍入到 2 位，计算键权重但 Stage 2 对角残差系数固定 1。
- 邻接张量、配对列表、角索引、目标、权重、生成树、初始矩阵在单次 Stage 2 内都固定。原生没有在目标函数里重跑邻居或 GFN-FF，也未对其求导。需要区分 Stage 1 邻接构建时间与 Stage 2 每次重复的路径求和、全内积矩阵和距离矩阵。
- P6 用独立方案先统计未截断的超胞边入射数，再逐列核对 `min(deg,19)` 等于原生 NBF 的保留计数。截断保持原样，所有优化臂共享同一份 GFN-FF 目标。结果在逐结构账本。[邻居源码](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L933) · [目标提取](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L1130) · [GFN-FF helper](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/gfnff_helper.py#L89) · [逐结构剖析](../profiling/stage_breakdown.csv)

