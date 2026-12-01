# SLICES v4.0.2 源码与判据

源码根目录位于 dxl/slices_baseline_diagnostic_20261120/upstream，标签 v4.0.2，提交 94ef8e079b69c37138159805e3c701b8df87a5d7。Git 状态清洁。本轮使用独立运行目录。

## MatterGPT 与 PGCD

- MatterGPT/1_train_generate/dataset.py:47–65 用空格分词。开头是 >，用 < 补齐目标序列。model.py:323–326 直接计算交叉熵，未按 PAD ID 屏蔽。train.py 定义训练数据、词表与训练入口。
- model.py:331–415 原生采样固定步数，首次 < 后也会继续消耗采样。generate.py:149–152 为 temperature 0.9、top-k 50、top-p 0.9。计划保留 415 步，首个 < 截断与完整 raw token 分开。历史代码全局移除 PAD 的取法单列。
- src/slices/core.py:273–323，Strategy 4 先是可选的空间群词元头，再是元素块，最后为两个整数端点和一个三字符像移的边三元组。边 u→v 交换端点时像移变号。core.py:311–319 可规范并去重。core.py:471–559 有修复和严格两条原生检查路径，检查同调维数、轴及节点覆盖和 Net 晶格/余圈基。周期平移矩阵秩独立计算。core.py:583 提供完整规范化。
- B0 无掩码。B1 语法。B2 增覆盖。B3 禁重复。B4 增 exact rank。B5 增预算可达性及训练支持的连接性。设当前组件数 c、剩余完整边数 m、未覆盖节点 u、当前秩 r、目标 r*。一条边最多让两节点覆盖。连接分量和增加秩的边数至少分别为 c−1 和 max(0,r*−r)，且不能由同一新边同时贡献。因此要求 m≥max(ceil(u/2),c−1+max(0,r*−r))。未要求连通时去掉 c−1。该下界只给必要条件。
- 回放覆盖官方仓库附带的 mini 划分。低秩材料不等同无效材料。全量作者 Alex-20 未得到；本地主基线权重来自研究目录中的另一次小型训练。作者公开权重和本次架构差异以配置元数据为依据。 [作者发布配置](https://huggingface.co/xiaohang07/MatterGPT/blob/main/config.json)

## SLI2Cry 与 AMFR

- src/slices/core.py:1767–1910 先构造周期网与标准位点，在标准胞缩放时使用 GFN-FF 目标，后以有限差分 L-BFGS-B 拟合非重心胞与坐标。源码预算 maxfun=15000、maxiter=15000、pgtol=1e-5、factr=1e7。运行保存实际 nit、funcalls、warnflag 和末值。
- 计时 Stage 1 到首次原生标准坐标返回，含此前已计算的 GFN-FF。GFN 作为内层子时段。Stage 2 到真正的弛豫几何交接。邻接与配对表构造、拓扑和 GFN helper 的单独计时见第二遍 CPU 分项测量。该值不涵盖 L-BFGS 目标函数内部的所有邻居相关计算。
- src/slices/core.py:79–114,1898–1910,1951–2006，原生 ≤20 原子 BFGS fmax=0.2 eV/Å、100 步，上层装饰器 360 秒。更大晶胞另有 720s 或 2000s 与预算。本队列统一小晶胞路由。Stage 3 异常返回前两阶段和 0 能量占位，三阶段返回与优化收敛也分开记账。
- src/slices/relax_backends.py:317–365,367–444，CUDA 比较固定 OAM-L 0.1，沿原生回退规则允许 OAM-S 0.1 + FIRE 后以 L 算能量。全部使用同一 TorchScript CUDA 实现。MatterGPT/2_decode/workflow/script.py 是原生包装入口。
- B3 根据 Stage 2 初态的几何、力与应力允许 12 步短试。不能满足收敛与端点保护即从相同 Stage 2 几何走全预算，短试成本计入。原生 BFGS 已有基于 fmax 的提前停止，短臂若沿用同一优化器和同一收敛定义并不会自动少做步骤。

Stage 12 未到交接属于 Stop/失败。B3 的正式可用动作是 Short Relax 与 Full Relax。所有臂共用 OAM-L 完整路线。额外更高保真度模型动作未启用，因此无高保真换势的实测结论。
