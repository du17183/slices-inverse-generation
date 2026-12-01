# P2.0-A｜同一提图语义下的周期图复核

**PASS。** SLICES 4.0.2 的固定编码路径使用 EconNN。相同几何和晶胞下，从原生编码器提取的未序列化图与直接 EconNN 在 **290/290** 个有效阶段对象上逐条一致。生成样本在 S0 已有显著图失配，序列化另有独立的信息损失。P1.9 的 0.316 AUROC 能由 S0 上的排序反转解释，无法把反转归因到唯一的重建步骤。

## 编码的定义

- `CIF → Structure → _run_with_primitive_fallback → _crystal_graph_rep → structure2structure_graph`。只有原胞候选的站点更少且约化化学式不变才换胞，失败回到输入胞。索引以编码胞站点顺序为准，原始索引和标准胞映射另存。固定默认分支为 `StructureGraph.from_local_env_strategy(structure, EconNN())`。CrystalNN、BrunnerNN 和 MinimumDistanceNN 为分别显式选择的其他实现。见 [core.py 默认参数](../../upstream/src/slices/core.py#L79)、[选择邻居](../../upstream/src/slices/core.py#L177)、[换胞规则](../../upstream/src/slices/core.py#L666)、[提取站点和镜像](../../upstream/src/slices/core.py#L911)。
- pymatgen 2025.6.14 的默认设置为距离候选 cutoff 10 Å、权重阈值 tol=0.20、`cation_anion=False`、`use_fictive_radius=False`。按中心位点迭代局部平均有效距离 MEFIR 至相邻迭代差不超过 10⁻⁴ Å，权重为 \(w=\exp[1-(d/\mathrm{MEFIR})^6]\)。仅保留满足 d<10 Å 且 w>0.20 的镜像，没有固定配位数上限，也没有逐元素或键类型阈值。每个站点的有向提议随后合并为语义上无向的周期多重边。\((i,j,n)\) 与 \((j,i,-n)\) 表示同一条边，同一节点对的不同镜像保留为多重边。策略 4 保留可选空间群前缀、元素顺序和带镜像的端点，只写镜像分量的符号。邻居权重、距离和配位分数未进字符串。见 [字符串写入](../../upstream/src/slices/core.py#L403)、[三值解析与去重](../../upstream/src/slices/core.py#L280)、[锁定参数和独立提图](../src/p20_common.py#L37)、[实际位置与运行版本](../logs/runtime_identity.log)。
- A/C 执行环境沿用 P1.6 的只读工作副本。副本的 `core.py` 与锁定上游仅有三处 `get_lattice_basis` 改为 `require_lattice_basis` 的重建入口差异，编码器相关函数一致。本轮未调用这些重建入口。旧归档的运行副本身份单列于 [运行配置](../configs/env.sh)、[源码 SHA](../configs/input.sha256)。

## 边如何进入 SLI2Cry

策略 4 把每条边还原为端点和三维整数电压。周期环路电压用于建立周期基，结合 cocycle 表示以及生成树上的弧坐标得到 S0。在 GFN-FF 参数生成中，带镜像的拓扑被展开到超胞邻接，源边若在 helper 键表中找到（允许反向）即进入拟合。匹配边长的平方目标为 `round((vbond[k][3]×0.529177×1.05×bond_scaling)^2,5)` Å²，默认 `bond_scaling=1.05`。helper 输入原子类型和拓扑，目标含元素依赖；可匹配的共站点边对进入带方向符号的角度内积目标，使用 \(\pm \sqrt{M_{ii}M_{jj}}\cos\theta\)。本次从归档 120 个样本读到 4,929 条对角边目标，其中 7 条缺失或为零。见 [周期基](../../upstream/src/slices/tobascco_net.py#L511)、[超胞邻接](../../upstream/src/slices/core.py#L933)、[角度与距离构造](../../upstream/src/slices/core.py#L1130)、[归档目标审计](../results/p20/gfnff_archived_target_audit.csv)。

L-BFGS-B 调节受限晶格尺度与 cocycle，保留初始嵌入的角余弦设置。目标由边平方长度残差、加权角度内积残差和条件短程排斥组成。输入图仍用于参数化弧向量，`Structure` 写出后以 EconNN 再提图时可得到不同边集。目标函数没有原始 EconNN 边集逐边保留的硬约束。归档 CPU 默认计划以 OAM-S 弛豫 S1 得 S2，OAM-L 在终态取能量，写出 eV/atom。P2.0 只复用已保存的几何和目标。见 [目标函数](../../upstream/src/slices/core.py#L1545)、[S0 与 S1 构造](../../upstream/src/slices/core.py#L1808)、[L-BFGS-B 和最终调用](../../upstream/src/slices/core.py#L1879)、[OAM-S/L 默认计划](../../upstream/src/slices/relax_backends.py#L50)、[终态能量](../../upstream/src/slices/relax_backends.py#L410)。

## G0–G5 与失配分解

| 视图 | 数据及选胞 | 提图 |
| --- | --- | --- |
| G0 | 原 CIF，原生优先小原胞 | 原生 EconNN，保存未序列化图及策略 4 文本再解析 |
| G1 | G0 的同一编码胞 | 直接 EconNN |
| G2 | 归档 S0，原生选胞 | 原生 EconNN，保存未序列化图及策略 4 文本再解析 |
| G3 | G2 的同一编码胞 | 直接 EconNN |
| G4、G5 | 归档 S1、S2 | 分别保留原生选胞对照和固定归档胞直接 EconNN 视图 |

严格证书要求完整站点双射、元素保持（A）、幺模整矩阵 \(U\) 与整数站点 gauge \(g\)，每条边按 \(n'=nU+g_j-g_i\) 映射，最终对无向多重边集合做相等检查。原胞与常规胞通过已知超胞整数提升及站点配准复验。CIF-0002 的 det=2 和实际 det=4 提升分别复得全部 56 和 112 条边。未知非幺模变换保留“不支持”。S0/S1 有解码生成树的站点镜像证明，可在不等价时计边召回。S2 缺已认证的非等价逐站点镜像映射，仅在全图证书成立时给该项边召回。见 [周期证书校验](../../p19_20261120/src/periodic_relation.py#L44)、[图对照](../results/p20/graph_extraction_comparison.csv)、[边证书](../results/p20/periodic_edge_mapping.csv)、[正反例和两胞映射](../results/p20/graph_semantics_examples.json)。

| 阶段 | 有效 / 归档分配 | 原生与直接 EconNN 同胞一致 | 输入图与固定胞重提图等价 |
| --- | ---: | ---: | ---: |
| 原始 CIF 控制 | 20/20 | 20/20 | 20/20 |
| CIF 控制 S0 / S1 / S2 | 20/20、20/20、12/12 | 20、20、12 | 13/20、13/20、9/12 |
| 生成 S0 / S1 / S2 | 86/100、100/100、32/32 | 86、100、32 | 11/100、11/100、8/32 |

14 个生成 S0 发生站点重合或退化，有效结构的 S0 等价率是 11/86。75 个有效生成 S0 的边数已经不同。在有直接镜像映射或完整图证书的有效分母上，生成 S0 和 S1 的源边平均召回分别为 0.279 与 0.245。归档中缺生成 S2 68 条、控制 S2 8 条，S2 数字不能作为全分配效果。阶段提图发生选胞改变的生成对象在 S0、S1、S2 各 1 个。见 [汇总](../results/p20/A_summary.json)、[全分配状态](../results/p20/graph_stage_status.csv)。

同一阶段只改变策略 4 序列化，37/86 生成 S0、51/100 S1、5/32 S2 至少有一个原始整数分量被截断。这三个阶段固定原胞选择的原生图与文本图分别有 13、25、5 个被证实不等价，其余为等价或搜索未定。另对几何只做逐站点 wrap，290/290 通过精确 gauge 复验。上述生成几何的超范围标签均在 wrap 后消失，CIF 控制的 S0/S1/S2 各仍有一个阶段对象超出 ±1。wrap 能解决部分序列化失真。它不改变同一几何的原生周期图，也不能修补输入图和 S0 的原生失配。P1.9 的比较本身已用原始整数镜像，无需把其 AUROC 归因给策略 4。见 [wrap 对照](../results/p20/rewrap_clipping_control.csv)、[汇总](../results/p20/rewrap_summary.json)。

## 为什么 AUC 低于 0.5

| 队列与标签 | 平均距离 Å | 平均归一距离 | 平均持久度 |
| --- | ---: | ---: | ---: |
| 生成 S0 源图边 | 3.227 | 2.714 | 0.282 |
| 生成 S0 候选非边 | 1.825 | 1.160 | 0.567 |
| 原始 CIF 源图边 | 2.898 | 1.001 | 0.991 |
| 原始 CIF 候选非边 | 3.565 | 1.222 | 0.123 |

各项先按结构汇总。生成源边 86 结构/84 簇，候选非边 81/80。正边在 S0 已经比纳入候选集的非边更远、相对于局部长度尺度偏离更大。EconNN 持久度重复挑中的是当前几何中的短邻域，造成针对原始图标签的排序反转。原始 CIF 正控制方向正确。P1.9 的 AUROC 0.316 [0.271, 0.368] 因而诊断的是重建几何与输入图的对应失真。实验无法区分多少源图在允许的几何域内本来不可实现、多少由初始化/拟合造成，也没有验证实际化学键变化。见 [距离—源标签表](../results/p20/S0_label_distance_diagnostics.csv)、[P1.9 绝对与对照排序](../../p19_20261120/reports/P19B_coordinate_perturbation.md#L35)。
