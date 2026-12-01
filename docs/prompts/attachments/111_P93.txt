# P93：PRA × K2 结构引用与多步预测协同实验
# Pointer Reference Attention and Multi-Token Prediction Synergy

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料生成研究》。

第一核心算法候选：

**C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。**

第二核心算法候选：

**PRA：Pointer Reference Attention。**

当前最强训练基线：

**K2：Parallel Multi-Token Prediction。**

本轮不继续大规模搜索 Transformer 架构。

研究目标：

验证 PRA 与 K2 是否具有独立收益和正向协同作用。

核心假设：

- PRA 显式利用历史节点声明表示，改善结构引用和晶体结构生成。
- K2 通过多步预测改善未来 Token 建模和条件生成。
- 两种方法修改不同的模型机制，可能具有互补性。

本轮必须回答：

1. PRA 能否提高 K2 的结构生成质量？
2. K2 能否弥补 PRA 在属性联合产出上的不足？
3. PRA 与 K2 是否存在正向交互作用？
4. PRA 的结构生成收益是否来自真实的历史节点引用建模？
5. PRA 是否改善长距离节点引用？
6. 组合模型是否值得成为第二创新点的基础？

不预先认定组合一定有效。

所有结论必须由独立训练和全新请求验证。

---

## 二、历史实验恢复

首先读取：

`experiments/P92_structured_transformer_architecture/`

重点：

- `reports/P92_final_decision.md`
- `reports/P92_training_results.md`
- `reports/P92_generation_results.md`
- `reports/P92_P89_integration.md`
- PRA 源码。
- PRA 配置。
- PRA Checkpoint。
- Pointer Candidate Manifest。
- Node Declaration Position。
- Endpoint Token 映射。
- Pointer Distribution 日志。
- 长距离引用评价。
- C2 解码配置。

同时读取：

- P82：D20000 训练合同。
- P83：K2 等预算结果。
- P87：K2 三 Seed 结果。
- P92：PRA、HET、FEPT 实际实验结果。

P89 已判定 STOP。

FixedCoverage 不作为本轮训练方法。

P85—P92 历史文件全部只读。

不得覆盖原始 PRA 和 K2 Checkpoint。

不得重新实现一个不同版本的 PRA 代替 P92 原始实现。

---

## 三、P92 已有证据

P92 每个方法使用一个训练 Seed、300条正式 C2 请求。

| 方法 | 合理唯一率 | 库外合理唯一率 | ALIGNN 联合产出 | P0 联合产出 |
|---|---:|---:|---:|---:|
| MLE | 90.00% | 83.67% | 53.67% | 29.00% |
| K2 | 91.00% | 85.67% | 60.67% | 36.00% |
| PRA | 96.00% | 89.67% | 52.33% | 29.33% |
| HET | 89.67% | 83.33% | 54.33% | 30.67% |
| FEPT | 88.33% | 82.00% | 51.00% | 27.00% |

PRA 相对 MLE：

- 合理唯一率 +6.00 pp。
- 库外合理唯一率 +6.00 pp。
- ALIGNN 联合产出 -1.34 pp。
- P0 联合产出 +0.33 pp。

PRA 的长距离引用准确率在超过96 Token 的范围内略有下降。

K2 在 P92 的 ALIGNN 联合产出达到60.67%。

目前没有证据证明 PRA 优于 K2。

这些结果仅作为历史探索证据，不作为 P93 正式测试数据。

---

# 四、P93-A：先做 P92 PRA 结果归因

在新训练启动之前，使用 P92 已有样本和评价产物进行一次无训练归因分析。

目标：

查明 PRA 为什么提高结构质量，但没有提高属性联合产出。

不重新生成样本。

不重新训练。

不改变评价阈值。

## A1. 生成成功漏斗

分别对 MLE、K2、PRA 计算：

1. 合理结构数。
2. 合理唯一结构数。
3. 共同参考库外合理唯一结构数。
4. ALIGNN 属性命中数。
5. P0 属性命中数。

对每个阶段计算条件比例。

不能假设各项相互独立。

唯一性必须按照原始规范去重，不得通过改变去重顺序提高比例。

## A2. 属性条件控制

比较：

- ALIGNN 形成能预测分布。
- P0 形成能预测分布。
- 目标窗口命中率。
- 属性 MAE。
- 四目标历史响应。
- 条件交换结果（如已有）。
- 不同节点数量下的属性命中。
- 不同组成下的属性命中。

重点判断：

PRA 新增的结构是否只是提高了结构多样性，却没有提高模型对目标形成能条件的响应能力。

## A3. 节点引用分析

重新统计：

- Pointer Top-1 Accuracy。
- Pointer Top-k Recall。
- 长距离引用准确率。
- 96 Token 以下和以上的引用准确率。
- 不同节点数量的引用准确率。
- 不同节点声明位置的引用准确率。
- 无效节点引用率。
- Pointer Distribution Entropy。

检查：

PRA 的结构收益是否主要来自近距离引用。

如果长距离引用性能下降，进一步检查：

- 节点表示随序列距离衰减。
- Pointer Attention 的候选集合规模。
- 不同节点表示的相似性。
- Pointer 分布是否过度集中。
- 历史节点信息是否丢失。

## A4. C2 与 PRA 的关系

必须检查：

1. PRA 是否主要改善 C2 经常拒绝的 Token 类型？
2. PRA 是否提高 C2 合法集合内的正确 Token 排名？
3. PRA 是否只是重复实现 C2 已经完成的节点候选筛选？
4. PRA 在 C0 和 C2 下是否表现不同？
5. Pointer 分支是否能够在不改变 C2 的情况下提供额外收益？

输出：

`reports/P93_historical_PRA_attribution.md`

该分析完成后立即进入正式训练准备，不得再次开启长期前置审计。

---

# 五、P93-B：完整2×2实验设计

这是本轮核心。

采用两个独立因素：

因素 A：是否使用 PRA。

因素 B：是否使用 K2。

构建完整2×2实验。

| 编号 | PRA | K2 | 方法 |
|---|---|---|---|
| A0 | OFF | OFF | MLE |
| A1 | OFF | ON | K2 |
| A2 | ON | OFF | PRA-MLE |
| A3 | ON | ON | PRA-K2 |

每种方法三个独立训练 Seed。

共12次训练。

这是完整因子实验，不能删除任何一个实验臂。

## B1. A0：MLE

使用原始 MatterGPT Backbone。

训练目标：

\[
L_{\mathrm{MLE}}
=
-\sum_t\log p_\theta(x_{t+1}\mid x_{\leq t},c)
\]

## B2. A1：K2

使用 P87/P92 标准 K2 实现。

\[
L_{\mathrm{K2}}
=
L_{\mathrm{NTP}}
+
\lambda L_{\mathrm{MTP}}^{(2)}
\]

保留原始：

- K2 Prediction Head。
- Loss Weight。
- MTP Shift。
- Loss Mask。
- Loss Normalization。

不得在本轮修改 K2。

## B3. A2：PRA-MLE

直接复用 P92 已通过工程测试的 PRA 架构。

保留：

- 历史节点声明 Hidden States。
- Pointer Key/Value。
- Pointer Query。
- Pointer Distribution。
- 原始融合门。
- 原始 Pointer Candidate 规则。

训练目标使用普通 MLE。

不增加 K2。

## B4. A3：PRA-K2

在完全相同的 PRA 架构上加入标准 K2 训练目标。

PRA 主干、Pointer 分支、门控、候选节点集合与 A2 完全相同。

只改变训练目标：

由 MLE 改为标准 K2。

这是本轮最重要的实验臂。

必须确认：

- PRA 参数量与 A2 一致。
- Pointer Candidate 规则一致。
- Pointer 初始化一致。
- K2 Head 使用同样的 P87/P92 实现。
- MTP Loss 与标准 K2 完全一致。

不能同时修改 Pointer 结构和 K2 参数。

---

# 六、P93-C：关键因果性和信息泄漏检查

PRA-K2 必须特别注意未来 Token 泄漏。

这是本轮最重要的工程检查之一。

## C1. Pointer Candidate 规则

在当前位置 t：

\[
\mathcal N_t
=
\{j\mid j\text{ 已在位置 }<t\text{ 声明}\}
\]

Pointer 只能访问已经声明的节点。

禁止：

- 访问未来声明节点。
- 访问当前位置之后的端点 Token。
- 使用完整目标晶体图。
- 使用未来周期标签。
- 使用未来 CIF。
- 使用未来结构统计。

## C2. K2 未来预测的 Pointer 规则

如果 K2 在位置 t 预测未来位置 t+k：

Pointer Memory 必须来自当前位置 t 已经可见的前缀。

不得因为训练阶段已经知道未来 Token，就把 t 与 t+k 之间新声明的节点加入 Pointer Candidate。

否则会产生训练时信息泄漏。

必须分别验证：

- t+1 Pointer Candidate。
- t+2 Pointer Candidate。
- 每个 MTP Head 的可见节点集合。
- 训练和推理行为一致性。

## C3. KV Cache

必须通过：

1. 全序列 Forward。
2. 增量 KV Cache。
3. Pointer Memory 增量更新。
4. 新节点声明后的 Memory 更新。
5. 完整415 Token。
6. EOS。
7. C0。
8. C2。

确认全序列与增量解码结果在合理数值容差内一致。

## C4. C2 不变

C2 继续使用原始实现。

PRA 不能绕过 C2。

K2 不能改变 C2 的合法 Token 集合。

四个实验臂使用完全相同的解码规则。

---

# 七、P93-D：独立训练 Seed

使用三个新的训练 Seed：

- 9301。
- 9302。
- 9303。

开始前核实三个 Seed 未在 P14—P92 的正式训练中使用。

如果重复，重新选择未使用 Seed 并记录原因。

每个 Seed 下：

四个实验臂使用相同的基础数据顺序。

训练随机流尽可能匹配。

新增 PRA 模块使用相同初始化。

所有实验使用相同 D20000。

不重新下载数据。

不使用伪标签。

不修改数据划分。

不修改 Tokenizer。

不修改属性条件。

不修改最大415 Token。

---

# 八、P93-E：训练合同和公平预算

## E1. 统一训练配置

复用 P82/P83/P92 已验证的训练配置。

保持：

- Optimizer。
- Learning Rate。
- Batch Size。
- Gradient Clipping。
- Weight Decay。
- Warmup。
- 数据顺序。
- 验证集。

所有方法最多2000 Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

## E2. 独立开发集选步

所有方法使用统一开发请求和选步规则。

允许 Step0 被选中。

如果某个方法选中 Step0：

明确记录其没有获得训练收益。

不能根据正式测试结果选步。

正式测试开始前冻结：

- Checkpoint。
- SHA256。
- 训练配置。
- 选步结果。
- Request Manifest。

## E3. 三种公平预算

分别比较：

### 1. 相同更新步数

所有方法相同 Optimizer Updates。

### 2. 相同主任务 Token

所有方法相同有效非 Padding 主任务 Token。

记录 K2 辅助预测额外 Token。

### 3. 相同完整训练时间

必须计入：

- PRA Pointer 额外 Forward。
- K2 辅助 Head。
- K2 额外 Loss。
- Pointer Memory。
- 实际 CUDA 更新时间。

不能只比较 Optimizer Step 数量。

不能将辅助预测计算隐藏在相同更新步数中。

---

# 九、P93-F：正式生成评价

## F1. 请求预算

每个训练 Seed、每个实验臂：

500条全新 C2 正式请求。

共：

\[
4\times3\times500=6000
\]

正式主评价请求。

每个 Seed 下四个实验臂使用相同 Request Manifest。

使用统一采样 Seed。

所有失败、超时和参考库匹配未决记录保留在分母。

Frozen MatterGPT 和 Frozen T1.08 可以作为辅助参考，在对应请求组上评价。

不得把 P92 历史请求并入 P93 正式结果。

## F2. 属性目标

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

保持 P82/P92 的原始目标窗口。

## F3. 统一解码

所有实验臂使用相同：

- C2。
- Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- EOS。
- CIF 重构。
- 合理性检查。
- StructureMatcher。
- 共同参考库。

不得为 PRA-K2 单独调节温度。

不得增加候选排序。

不得修改结构合理性阈值。

## F4. 主要评价指标

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

ALIGNN 联合产出率是主要终点。

同时报告：

- 合理率。
- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN 联合产出。
- P0 联合产出。
- 属性 MAE。
- 属性覆盖率。
- 训练集匹配率。
- 重复率。
- E2/E3 覆盖。
- 几何多样性。
- 长距离引用准确率。
- 无效引用率。
- 推理延迟。
- CIF 重构成本。

ALIGNN/P0 是形成能代理。

不得将代理评价称为真实 DFT。

---

# 十、P93-G：核心组合效应分析

本轮不能只比较 PRA-K2 和 MLE。

必须完成完整2×2交互分析。

设：

\[
Y_{00}=Y_{\mathrm{MLE}}
\]

\[
Y_{01}=Y_{\mathrm{K2}}
\]

\[
Y_{10}=Y_{\mathrm{PRA-MLE}}
\]

\[
Y_{11}=Y_{\mathrm{PRA-K2}}
\]

定义：

\[
I_{\mathrm{PRA,K2}}
=
Y_{11}-Y_{10}-Y_{01}+Y_{00}
\]

分别在三个 Seed 上计算交互效应。

然后报告：

- 每个 Seed 的交互效应。
- 三 Seed 平均交互效应。
- Seed 级标准差。
- Seed 级区间。
- 请求级配对 Bootstrap。

## G1. 主要比较

PRA-K2 − K2。

目的：

判断加入 Pointer Attention 是否改善 K2。

## G2. 第二比较

PRA-K2 − PRA-MLE。

目的：

判断加入 K2 是否改善 PRA。

## G3. 第三比较

PRA-K2 − MLE。

目的：

判断组合模型是否优于基础训练方案。

## G4. 交互效应

判断两种机制是否具有协同，而不仅是各自收益相加。

如果：

\[
I_{\mathrm{PRA,K2}}>0
\]

只能先视为正向交互信号。

还必须结合 Seed 级统计和完整计算成本。

如果交互效应接近零：

可以说明两种方法的收益近似独立。

如果交互效应为负：

说明两种机制可能相互干扰。

不能因为组合结果最高就宣称存在协同。

---

# 十一、P93-H：结构和属性收益拆分

重点研究 PRA 的结构收益与属性收益之间的差异。

### H1. 结构指标

重点比较：

- 合理率。
- 合理唯一率。
- 共同库外合理唯一率。
- E2/E3 覆盖。
- 长距离端点引用。
- 不同节点数量下的结构生成。

### H2. 属性指标

重点比较：

- ALIGNN 联合产出。
- P0 联合产出。
- 属性 MAE。
- 不同目标条件下的属性响应。
- 合理库外结构的属性命中率。

### H3. 条件控制

特别检查：

PRA 是否增加了合理结构，但这些新增结构的属性分布偏离目标窗口。

比较：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

不同模型在相同目标条件下的 ALIGNN/P0 预测分布。

### H4. 长距离引用

按引用距离分组：

- 0—32 Token。
- 33—64 Token。
- 65—96 Token。
- 97—128 Token。
- 128 Token 以上。

统计：

- Pointer Accuracy。
- Top-k Recall。
- 无效引用率。
- 不同节点数量的表现。

重点验证：

PRA-K2 是否能够改善 PRA 在96 Token以上的引用表现。

不能只报告整体平均引用准确率。

---

# 十二、P93-I：统计方法

三个训练 Seed 是独立统计单位。

请求级 Bootstrap 只反映同一训练 Seed 内的请求波动。

必须分别报告：

1. 三 Seed 原始结果。
2. Seed 级均值。
3. Seed 级标准差。
4. Seed 级配对差。
5. Seed 级95%区间。
6. 每个 Seed 的收益方向。
7. 请求级配对 Bootstrap。

对于交互效应：

先在每个 Seed 内计算：

\[
I_s=Y_{11,s}-Y_{10,s}-Y_{01,s}+Y_{00,s}
\]

再对三个 Seed 的交互效应进行汇总。

三 Seed 数量较少，必须如实报告区间宽度。

不能将1500条或6000条请求当作训练 Seed 数。

主要终点和多重比较处理方法必须在正式测试前冻结。

不得根据结果切换统计方法。

---

# 十三、P93-J：通过标准

本轮属于组合机制确认实验。

建议预先锁定以下标准。

## J1. PRA-K2 生成质量

相对 K2：

- ALIGNN 联合产出平均至少提高3 pp。
- 三个 Seed 方向一致。
- Seed 级统计支持正向收益，或明确标记证据不足。
- P0 不出现明显反向结果。
- 合理唯一率没有明显下降。
- 共同库外合理唯一率通过-2 pp非劣护栏。

## J2. 结构质量

相对 K2：

- 合理唯一率不应明显退化。
- 共同库外合理唯一率不应明显退化。
- 长距离节点引用不能出现显著退化。
- 无效引用率不能明显增加。

## J3. 计算成本

报告：

- PRA 增加的参数量。
- Pointer Attention FLOPs。
- Pointer Memory 开销。
- K2 辅助预测成本。
- 训练时间。
- 推理延迟。
- 显存。

如果联合产出提高，但推理延迟增加：

可以作为质量优化方法保留。

不得将其宣传为效率优化。

## J4. 协同作用

如果交互效应稳定为正：

可以研究 PRA 与 K2 的协同机制。

如果组合收益为正但交互效应不显著：

可以报告组合模型具有正向性能，但不能宣称已经证明协同。

如果组合没有超过 K2：

停止当前 PRA-K2 组合。

## J5. 最终裁决

每个方向独立输出：

- GO。
- CONDITIONAL GO。
- STOP。
- BLOCKED。

不能为了确立第二创新点而降低门槛。

---

# 十四、P93-K：如果组合成功，下一阶段算法设计

如果 PRA-K2 通过复验：

下一阶段可以研究：

**Structure-Referenced Multi-Token Prediction Transformer。**

候选机制：

1. Pointer Attention 负责历史节点信息检索。
2. K2 负责未来 Token 预测。
3. MTP Head 利用当前前缀可见的 Pointer 表示。
4. 节点引用预测与周期标签预测使用同一结构上下文。
5. 研究 Pointer Memory 与多步预测之间的信息交互。

候选公式：

\[
h_t'=h_t+
g_t\operatorname{PointerAttention}
(h_t,H_{\mathrm{nodes},<t})
\]

\[
L=
L_{\mathrm{NTP}}+
\lambda L_{\mathrm{MTP}}
\]

这里：

- \(H_{\mathrm{nodes},<t}\) 只能包含当前位置之前已经声明的节点。
- K2 的未来辅助预测不能读取未来声明节点。
- Pointer 只能访问当前前缀可见的节点。
- C2 仍然负责最终合法 Token 约束。

必须与：

- K2。
- PRA-MLE。
- PRA-K2。
- 无 Pointer 的 K2。
- 无 K2 的 PRA。

进行严格比较。

不能仅仅把两个成熟模块组合就宣称原创。

真正的第二创新点必须来自对二者交互机制的进一步改进，并证明超过普通 PRA-K2。

如果 P93 不通过：

保留 K2 为训练强基线，归档 PRA-K2 组合。

不通过增加 Pointer Head 或调整门控参数无限挽救。

---

# 十五、P93-L：服务器与资源预算

服务器：

`compute-2`

物理 GPU：

**0、6。**

共享模式。

允许和其他任务共享 GPU。

不得独占显卡。

不得终止其他任务。

不得修改其他任务配置。

GPU 总预算上限：

**6 GPU·h。**

建议分配：

| 阶段 | GPU预算 |
|---|---:|
| 历史 PRA 归因 | 0 GPU·h |
| 12次训练运行 | 3.0 |
| 开发集选步 | 0.5 |
| 6000条正式 C2 生成 | 1.5 |
| 必要机制分析 | 0.5 |
| 预留 | 0.5 |
| 合计 | 6.0 |

启动前执行：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

执行规则：

- 不独占 GPU。
- 不终止其他进程。
- 不修改其他任务。
- 训练支持断点续传。
- 每个 Seed、实验臂独立日志。
- CPU 并行完成 CIF 重构、StructureMatcher 和统计。
- GPU 训练和推理可以排队执行。
- 每次运行记录实际 GPU·h。

如果预算不足：

优先保证12次训练和6000条正式 C2 请求。

不得只运行 PRA-K2 而删除其他对照。

不得自动申请额外预算。

---

# 十六、P93-M：交付目录

新建：

`experiments/P93_pra_k2_synergy_validation/`

P14—P92 历史文件全部只读。

核心报告：

1. `reports/P93_protocol.md`
2. `reports/P93_historical_PRA_attribution.md`
3. `reports/P93_architecture_and_causality_validation.md`
4. `reports/P93_training_results.md`
5. `reports/P93_generation_results.md`
6. `reports/P93_equal_budget_results.md`
7. `reports/P93_long_range_reference_analysis.md`
8. `reports/P93_structure_property_tradeoff.md`
9. `reports/P93_factorial_interaction_analysis.md`
10. `reports/P93_second_innovation_recommendation.md`
11. `reports/P93_final_decision.md`
12. `reports/P93_experiment_summary.csv`

保存：

- 原始 PRA 源码。
- 原始 K2 源码。
- 组合实现。
- Git Commit。
- Checkpoint。
- SHA256。
- Pointer Candidate Manifest。
- Node Declaration Position。
- Pointer Distribution。
- MTP Mask。
- 训练配置。
- 训练日志。
- Request Manifest。
- SLICES。
- CIF。
- ALIGNN/P0。
- StructureMatcher。
- Bootstrap。
- GPU/CPU账本。

所有历史文件只读。

不覆盖 P92 原始产物。

---

# 十七、最终必须提供的结果表

## 表一：三 Seed 主结果

| 方法 | Seed9301 | Seed9302 | Seed9303 | Mean±SD |
|---|---:|---:|---:|---:|
| MLE | | | | |
| K2 | | | | |
| PRA-MLE | | | | |
| PRA-K2 | | | | |

## 表二：结构和属性指标

| 方法 | 合理唯一率 | 库外合理唯一率 | ALIGNN联合产出 | P0联合产出 | 代理MAE |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表三：组合交互效应

| Seed | MLE | K2 | PRA-MLE | PRA-K2 | 交互效应 |
|---|---:|---:|---:|---:|---:|
| 9301 | | | | | |
| 9302 | | | | | |
| 9303 | | | | | |
| Mean | | | | | |

## 表四：长距离引用

| 方法 | 0—32 | 33—64 | 65—96 | 97—128 | >128 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表五：训练和推理成本

| 方法 | 参数量 | 新增参数 | 主任务Token | 辅助Token | 训练GPU·h | 推理延迟 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | | |
| K2 | | | | | | | |
| PRA-MLE | | | | | | | |
| PRA-K2 | | | | | | | |

---

# 十八、最终必须回答的问题

1. P92 PRA 的结构收益主要来自哪些样本？
2. PRA 是否提高了合理唯一晶体产出？
3. PRA 为什么没有同步提高属性联合产出？
4. K2 是否改善 PRA 的属性条件生成？
5. PRA-K2 是否超过标准 K2？
6. PRA-K2 是否超过 PRA-MLE？
7. PRA 和 K2 是否存在正向交互效应？
8. Pointer Attention 是否改善长距离节点引用？
9. K2 是否能改善 PRA 的长距离引用能力？
10. MTP Head 能否有效利用 Pointer Memory？
11. Pointer Candidate 在训练和推理中是否完全一致？
12. 是否存在任何未来 Token 泄漏？
13. PRA-K2 是否提高合法集合内的概率质量？
14. 是否保持库外合理唯一率？
15. P0 和 ALIGNN 是否支持相同结论？
16. PRA 的额外计算成本是否合理？
17. 组合是否具有独立的结构生成收益？
18. 组合收益是简单相加还是存在正向协同？
19. 是否值得进一步研究 Structure-Referenced MTP？
20. 是否具备第二创新点的独立复验条件？

---

# 十九、研究纪律

- 不修改 P92 PRA 原始实现。
- 不修改 P83 K2。
- 不修改 P89 STOP 裁决。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改属性目标窗口。
- 不修改共同参考库。
- 不使用伪标签。
- 不将未来节点声明输入 Pointer。
- 不让 K2 辅助 Head 读取未来节点信息。
- 不允许 Pointer 绕过 C2。
- 不根据正式测试结果调整门控。
- 不根据正式测试结果选步。
- 不把请求级区间当作训练 Seed 级区间。
- 不将代理评价称为真实 DFT。
- 不将模块组合直接称为原创算法。
- 不隐瞒计算成本。
- 不删除失败请求。
- 不删除未决结构。
- 不超过6 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 所有阴性结果完整保留。

---

# 二十、开始执行

现在正式启动 P93。

使用：

`compute-2`

物理 GPU：

`0、6`

共享模式。

首先完成 P92 已有样本的 PRA 结构与属性收益归因。

随后冻结完整2×2训练合同。

依次执行：

1. MLE 三 Seed。
2. K2 三 Seed。
3. PRA-MLE 三 Seed。
4. PRA-K2 三 Seed。
5. 统一独立开发集选步。
6. 6000条全新 C2 正式请求。
7. ALIGNN/P0 评价。
8. 长距离引用分析。
9. 结构和属性联合漏斗。
10. 三 Seed 交互效应分析。
11. 等主任务 Token 和等完整训练时间比较。
12. 最终组合裁决。

不要只输出计划。

不要只运行 PRA-K2。

不要删除完整2×2中的任何对照。

如果某个实验臂发生工程故障，保留失败记录并修复后续作，不得用其他实验臂替代。

如果预算不足，保留未完成状态，不得伪造完整结果。

最终目标：

**确认 Pointer Reference Attention 与 K2 是否能够形成稳定的结构引用建模和条件晶体生成协同，并判断是否值得进一步发展为针对 SLICES 的 Structure-Referenced Multi-Token Prediction Transformer。**