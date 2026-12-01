# SLICES / MatterGPT 材料逆向生成研究：compute-1 GPU 3、4 第一阶段 P0 实验执行任务

## 一、任务目标

在 compute-1 服务器的物理 GPU 3、GPU 4 上，正式启动《基于周期图约束生成与自适应结构重建的材料逆向生成研究》第一阶段实验。

本阶段不进行大模型重新训练，不进行大规模 DFT，不直接开展完整算法训练。

首先验证两个研究假设：

1. PGCD：周期商图增量约束解码是否能够提高 MatterGPT 的有效晶体生成率和端到端合格候选产出率。
2. AMFR：自适应多保真重建是否能够在保持结构质量的情况下，减少 SLI2Cry 的计算时间。

必须以真实代码、真实模型、真实数据和实际运行日志为依据。

不能只生成实验计划或模拟结果，必须尽可能完成 P0 实验并给出客观结论。

---

## 二、服务器与 GPU 分配

目标服务器：

- compute-1
- GPU 3：PGCD
- GPU 4：AMFR / SLI2Cry

### 1. 执行前资源审计

首先执行：

- hostname
- nvidia-smi
- nvidia-smi -L
- GPU UUID、显存、利用率、功耗检查
- GPU 3、4 的进程检查
- CPU 核数、内存、磁盘空间检查
- 当前训练和推理任务检查
- 检查是否存在同一项目的运行进程

必须确认物理 GPU 编号和实际 CUDA 设备映射。

独立进程分别设置：

GPU 3：
CUDA_VISIBLE_DEVICES=3

GPU 4：
CUDA_VISIBLE_DEVICES=4

注意：设置 CUDA_VISIBLE_DEVICES 后，进程内部可见的设备通常会重新编号为 cuda:0。

### 2. 资源使用限制

- 只允许使用物理 GPU 3 和 GPU 4。
- 不允许擅自使用其他 GPU。
- 不允许 kill、pkill、重置或覆盖其他任务。
- 如果 GPU 3 或 GPU 4 已被其他任务占用，不得强制抢占。
- GPU 4 不可用时，允许先执行 AMFR 的 CPU Profiling 部分。
- 如果 CPU、内存或磁盘不足，先暂停新增任务并报告。
- 不得关闭现有服务。
- 不得创建 systemd 服务或定时任务。
- 不得删除已有 Checkpoint、实验结果和日志。

两个实验可以并行，但必须监控 CPU、内存、磁盘 I/O，避免相互影响。如果资源竞争明显，则依次执行。

---

## 三、项目定位与版本固定

首先在服务器上寻找实际的 SLICES 项目。

优先检查：

- @LOCAL_PATH@
- @WORKSPACE@
- 当前用户工作目录
- 已有实验目录

使用有限深度搜索，不要扫描整个文件系统。

仓库：

https://github.com/xiaohang007/SLICES

优先使用官方 v4.0.2 Release。

必须记录：

- 实际 Git commit；
- Python 版本；
- PyTorch 版本；
- CUDA 版本；
- SLICES 版本；
- NequIP 后端版本；
- 当前使用的弛豫模型；
- 数据集位置；
- MatterGPT Checkpoint 位置；
- Python 环境位置。

如果当前项目已有未提交修改：

1. 先保存 git status；
2. 不得 reset；
3. 不得覆盖已有文件；
4. 优先使用独立 Git Worktree 或新分支开展实验。

如果找不到 Checkpoint 或数据集，不得擅自编造路径。先搜索已有项目文件和配置，确认后继续。

禁止无必要地重新下载大型数据集和模型。

---

# 四、GPU 3：PGCD 周期商图增量约束解码

## 4.1 研究目标

验证：

在 MatterGPT 自回归生成过程中，维护 SLICES 周期商图状态，并对不可能形成有效晶体的生成前缀进行约束和剪枝，能否改善：

- 原始字符串严格有效率；
- 周期图有效率；
- SLI2Cry 重建成功率；
- 单位时间合格候选数量。

本实验不重新训练 MatterGPT。

使用现有官方 Checkpoint。

## 4.2 第一步：真实源码核查

重点检查：

- MatterGPT/1_train_generate/model.py
- MatterGPT/1_train_generate/generate.py
- MatterGPT/1_train_generate/train.py
- MatterGPT/1_train_generate/dataset.py
- src/slices/core.py

必须确认：

1. 当前 Tokenizer 和 Vocabulary。
2. Strategy 4 的真实字符串语法。
3. 原子序列和周期边序列的实际顺序。
4. 边端点和周期平移向量的编码方式。
5. Padding、EOS 和终止逻辑。
6. 当前采样的 Top-k、Top-p、Temperature。
7. check_SLICES 的真实合法性检查规则。
8. 自动去重、规范化和修复的具体行为。

不得根据论文示意图自行假设 Token 格式。

必须直接从当前源码实现解析器。

## 4.3 第二步：建立严格基线

使用现有 MatterGPT Checkpoint。

生成 5000 条 Baseline 候选：

- 5 个随机种子；
- 每个种子 1000 条；
- 保持相同的采样参数；
- 保存每条原始字符串；
- 保存生成时间；
- 保存模型输出概率和 Token 数量。

不要修改模型权重。

Padding Loss 问题先进行源码审计，不要为了修复它而直接重新训练模型。

Baseline 必须保存未经规范化和修复的原始输出。

分别统计：

1. Syntax Validity；
2. Raw Graph Validity；
3. Canonical Graph Validity；
4. Duplicate Edge Rate；
5. Node Coverage；
6. Connected Components；
7. Periodic Cycle Rank；
8. SLI2Cry Stage 1 成功率；
9. SLI2Cry Stage 2 成功率；
10. 最终 Relaxation Success Rate。

严格区分自动修复前和自动修复后的有效率。

## 4.4 第三步：实现 PGCD

新建模块：

src/slices/prefix_graph_state.py

src/slices/constrained_decoder.py

实现以下机制。

### A. 增量周期图状态

维护：

- 节点数量；
- 当前已生成节点；
- 已覆盖节点；
- 周期边；
- 边重复状态；
- 连通分量；
- Weighted Union-Find；
- 周期循环平移向量；
- 当前周期秩。

周期边：

e = (u, v, t)

其中：

t = (tx, ty, tz)

必须根据官方解析器确认边方向和符号约定。

### B. 周期循环秩

对于已经形成的闭环，计算对应的整数周期平移向量。

维护周期循环矩阵：

B = [c1, c2, ..., ck]

计算其有理数秩或精确整数秩。

特别注意：

不能直接假设所有有效材料都必须满足周期秩为 3。

先在真实训练集和验证集上统计：

- 周期秩分布；
- 连通分量分布；
- 不同材料类别的分布。

如果存在合法的低周期秩结构，必须采用适合材料类型的约束策略，不能将它们错误排除。

所有硬约束必须先通过真实数据的前缀回放测试。

### C. 剩余边可达性剪枝

维护当前状态与剩余可生成边数量。

检查：

- 是否还有可能连接所有必要节点；
- 是否还有可能形成所需周期循环；
- 是否存在无法修复的非法状态。

剪枝必须是安全的。

不能仅凭经验猜测剩余边是否足够。

对每个剪枝条件提供数学依据和单元测试。

### D. Logit Mask

在 MatterGPT 的采样阶段加入约束。

P(v|S) = Softmax(z(v) + log M(S))

其中：

- M(S)=1：允许生成；
- M(S)=0：禁止生成。

保留原模型的采样机制。

当允许 Token 集合为空时，必须记录异常状态，不得静默生成非法 Token。

### E. 约束层级

分别实现：

B0：原始 MatterGPT。

B1：语法约束。

B2：语法 + 节点覆盖。

B3：B2 + 重复边约束。

B4：B3 + 周期循环秩约束。

B5：B4 + 剩余边可达性剪枝。

化学价态和配位约束暂时只作为分析指标，不要一开始就进行过强的硬限制。

## 4.5 第四步：前缀安全测试

这是 PGCD 的必要验收环节。

从真实训练集和验证集抽取合法 SLICES。

将每条字符串逐 Token 输入状态机。

检查：

- 所有合法前缀是否都被允许；
- 是否错误剪枝合法结构；
- 周期边方向是否正确；
- Weighted Union-Find 是否正确；
- 周期循环秩是否与独立图算法一致。

目标：

Valid Prefix Recall = 100%

如果不能达到 100%，先修复状态机，不允许启动正式生成实验。

同时使用独立周期图算法交叉验证 Weighted Union-Find 的结果。

## 4.6 第五步：正式生成实验

使用相同 Checkpoint、相同 Temperature、Top-k、Top-p 和最大长度。

对比：

- Baseline；
- Grammar Mask；
- PGCD 完整版本。

每个方法：

5 个种子，每个种子 1000 条。

总计每种方法 5000 条。

先完成小批量 Smoke Test，确认 Token 解析、终止和约束状态正确，再启动完整实验。

所有结果保存 JSONL。

## 4.7 第六步：SLI2Cry 验证

对各方法生成的候选进行同等协议的结构重建。

记录：

- 原始字符串；
- 规范化字符串；
- 周期图检查结果；
- Stage 1 状态；
- Stage 2 状态；
- Stage 3 状态；
- 最终结构文件；
- 后端模型；
- 每个阶段的耗时；
- 最终能量；
- 失败原因。

特别注意：

不能将 Stage 2 成功等同于最终 Relaxation Success。

不能将 Stage 3 失败后返回的前阶段结构当成成功弛豫结构。

不能将能量为 0 的失败占位值当成真实材料能量。

不能混用 M3GNet、CHGNet 和 NequIP 的能量结果。

结构唯一性必须使用结构级匹配，而不是字符串直接比较。

## 4.8 PGCD 验收指标

主要指标：

1. Raw Graph Validity；
2. Reconstruction Success；
3. Qualified Candidates / GPUh；
4. Qualified Candidates / Total CPUh。

次要指标：

- Unique Rate；
- Novelty；
- Diversity；
- 序列长度；
- 平均 Token 生成耗时；
- 平均解码耗时；
- 约束剪枝比例。

必须报告：

- 每个随机种子的结果；
- 均值；
- 标准差；
- 95% 置信区间。

不要为了追求有效率而牺牲材料多样性。

---

# 五、GPU 4：AMFR / SLI2Cry 自适应重建 P0

## 5.1 研究目标

研究 SLI2Cry 的实际计算瓶颈。

首先验证：

不同晶体的重建耗时是否存在足够大的差异，能否通过自适应计算预算减少不必要的优化。

第一阶段不训练大型网络。

先进行完整重建 Profiling，再实现简单规则控制器。

## 5.2 第一步：源码审计

重点检查：

- src/slices/core.py
- src/slices/relax_backends.py
- MatterGPT/2_decode/workflow/script.py

确认：

1. Barycentric Embedding；
2. GFN-FF；
3. Non-barycentric Embedding；
4. L-BFGS；
5. NequIP Relaxation；
6. 各阶段停止条件；
7. 优化最大迭代数；
8. 优化失败的回退行为；
9. 当前真实使用的后端。

当前版本优先使用官方 v4.0.2 实际支持的 NequIP 后端。

不能将历史 M3GNet、CHGNet 和当前 NequIP 的实验结果混在一起。

## 5.3 第二步：建立 Profiling 数据集

从现有公开晶体数据中选取 500–1000 个结构。

优先使用训练集和验证集中的独立结构，不使用最终测试集调节控制器。

按以下维度分层：

- 原子数量；
- 元素种类；
- 配位环境；
- 周期图复杂度；
- 连通分量；
- 周期循环秩。

每个结构执行完整 SLI2Cry。

记录：

Stage 1：
- Barycentric Embedding 耗时；
- 初始化成功率；
- 晶格条件数。

Stage 2：
- GFN-FF 耗时；
- 邻居构造耗时；
- L-BFGS 耗时；
- 函数调用次数；
- 优化迭代次数；
- 几何残差；
- 最小原子间距。

Stage 3：
- NequIP Relaxation 耗时；
- 最大原子力；
- 能量变化；
- 收敛状态。

同时记录总耗时和 CPU/GPU 使用率。

## 5.4 第三步：构建 AMFR 规则基线

先实现不需要训练的规则控制器。

动作：

- Stop；
- Short Relax；
- Full Relax；
- High Fidelity。

其中 Stop 只表示终止额外计算，不代表自动通过结构质量验收。

根据中间结构的质量特征决定后续计算预算。

特征包括：

- 最小原子间距；
- 晶胞体积；
- 晶格矩阵条件数；
- 几何优化残差；
- 最大原子力；
- 配位环境；
- 优化收敛状态。

必须采用保守策略：

结构质量不确定时，自动回退到完整计算。

不能因为节省时间而将高风险结构直接认定为合格材料。

## 5.5 第四步：公平比较

比较：

B0：官方完整 SLI2Cry。

B1：固定低计算预算。

B2：固定完整计算预算。

B3：规则自适应 AMFR。

B4：如果数据足够，再训练 LightGBM 或小型 MLP 控制器。

所有方法使用相同的：

- 输入结构；
- 初始几何；
- 力场后端；
- 能量评价方式；
- 质量阈值。

完整基线必须保存中间状态，以便对同一初始结构进行不同计算预算的对照。

## 5.6 AMFR 评价指标

主要指标：

Cost per Qualified Structure

= Total Compute Cost / Qualified Structures

同时统计：

- 平均重建耗时；
- CPU 时间；
- GPU 时间；
- Stage 1 成功率；
- Stage 2 成功率；
- Stage 3 成功率；
- 最终结构匹配率；
- 几何残差；
- 最终能量差异；
- 不同结构复杂度下的表现。

以完整 SLI2Cry 为质量基准。

使用 StructureMatcher 和几何质量指标评价。

不能仅凭计算时间缩短就认定方法有效。

## 5.7 P0-B GO/STOP

GO：

1. 能够识别不同结构的重建成本差异；
2. 自适应预算减少总计算时间；
3. 最终结构质量保持非劣；
4. 困难结构能够自动回退到完整计算；
5. 节省的计算成本大于控制器本身开销。

STOP：

1. 固定预算已经接近最优；
2. 不同结构耗时差异不明显；
3. 自适应策略导致结构匹配率下降；
4. 控制器频繁错误停止；
5. 时间节省不足以支持独立算法贡献。

---

# 六、两个实验之间的协作

GPU 3 的 PGCD 生成结果可以作为后续 AMFR 的额外测试对象。

但是：

第一阶段必须分别建立独立基线。

PGCD 不能使用 AMFR 的结果调整采样参数。

AMFR 不能使用 PGCD 的测试集结果训练控制器。

完成两个独立 P0 后，再进行端到端联合实验：

MatterGPT → PGCD → SLI2Cry → AMFR → NequIP → 独立材料验证。

统计联合系统的合格材料产出率和总计算成本。

---

# 七、工程要求

建立独立实验目录：

experiments/20261120_compute-1_pgcd_amfr_p0/

如果该目录已存在，创建不覆盖旧结果的新版本目录。

目录结构：

experiments/20261120_compute-1_pgcd_amfr_p0/
├── audit/
│   ├── environment.json
│   ├── gpu_inventory.json
│   ├── source_audit.md
│   ├── dataset_manifest.json
│   └── checkpoint_manifest.json
├── pgcd/
│   ├── src/
│   ├── configs/
│   ├── logs/
│   ├── candidates/
│   ├── reconstruction/
│   └── results/
├── amfr/
│   ├── src/
│   ├── configs/
│   ├── logs/
│   ├── profiling/
│   └── results/
├── reports/
│   ├── PGCD_P0_Report.md
│   ├── AMFR_P0_Report.md
│   ├── Combined_Analysis.md
│   └── GO_STOP_Decision.md
└── README.md

要求：

- 所有训练、生成和重建过程保存日志。
- 所有实验配置保存为 YAML 或 JSON。
- 每个候选保存独立 ID。
- 保存随机种子。
- 保存实际 Git commit。
- 保存 GPU UUID。
- 保存每阶段运行时间。
- 保存失败原因。
- 结果不能只保存在终端。
- 不能覆盖原始数据和模型权重。
- 不能删除已有实验。
- 不得将未经验证的结果写入正式报告。

如果使用后台运行，记录 PID、启动命令、日志路径和退出状态，并定期检查实际进程状态。

不要在没有确认任务结束的情况下重复启动。

---

# 八、最终交付要求

完成后必须给出以下内容。

## 1. 环境审计报告

- 实际服务器；
- GPU 3、4 是否可用；
- 实际项目路径；
- Git commit；
- Python 环境；
- 数据集；
- Checkpoint；
- 实际后端。

## 2. PGCD 报告

- 修改了哪些源码；
- 实现了哪些约束；
- 前缀安全测试结果；
- Baseline 对比；
- 五个种子的独立结果；
- 结构重建成功率；
- 单位时间合格候选数；
- 是否达到 GO 标准。

## 3. AMFR 报告

- SLI2Cry 各阶段实际耗时；
- 主要计算瓶颈；
- 500–1000 个结构的 Profiling；
- 不同预算的对比；
- 结构匹配率；
- 计算成本；
- 是否达到 GO 标准。

## 4. 综合研究判断

必须明确回答：

1. PGCD 是否具有真实收益？
2. 周期秩约束是否真正发挥作用？
3. 是否存在错误剪枝？
4. AMFR 是否存在足够的计算优化空间？
5. 是否值得训练 GFN-FF 几何代理？
6. 两个创新点能否分别形成论文第三章和第四章？
7. 下一阶段应该扩大哪一项实验？
8. 哪些方向应该停止？

## 九、执行纪律

最重要的要求：

1. 先审计，再修改，再运行。
2. 先 Smoke Test，再正式实验。
3. 不重新训练大型 MatterGPT。
4. 不进行无必要的 DFT。
5. 不编造实验结果。
6. 不为了追求 GO 而放宽评价标准。
7. 不允许修改其他实验进程。
8. 不允许覆盖已有 Checkpoint。
9. 如果关键数据缺失，明确报告缺失内容。
10. 如果 P0 不通过，停止扩大实验，不要继续烧 GPU。

**最终目标不是让两个算法都看起来有效，而是客观判断 PGCD 和 AMFR 是否值得成为硕士论文的两个独立算法贡献。**

现在开始执行资源审计和项目定位。确认 GPU 3、4 的资源状态后，按上述流程推进。每完成一个阶段，保存实际结果和报告，不要仅输出进度描述。