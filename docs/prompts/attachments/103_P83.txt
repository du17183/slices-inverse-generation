# P83：K2 Parallel MTP 等预算独立复核
# Equal-Budget Independent Validation of K2 Parallel MTP

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

第二核心算法：

尚未确定。

当前最有竞争力的训练方法：

**K2 Parallel MTP。**

本轮不训练新模型，不修改 K2 网络，不新增预测 Head，不修改 C2。

唯一目标：

**使用 P82 已有三个 Seed 的 MLE 和 K2 Checkpoint，通过全新的独立生成请求，验证 K2 是否在相同训练步数、相同主任务 Token 和相同训练时间下具有稳定的生成收益。**

本轮结束后必须明确：

1. K2 的主目标联合产出优势是否能够复现？
2. K2 是否具有实际计算预算优势？
3. K2 的收益是否依赖更多训练曝光量？
4. K2 是否值得成为第二创新点的基础算法？
5. 如果值得，下一步应当针对 K2 的哪个真实缺陷进行算法改进？

本轮是基础机制确认阶段，不是第二创新点最终确认实验。

---

## 二、P82 历史证据

读取：

`experiments/P82_large_scale_conditional_control_replication/`

重点读取：

- `reports/P82_final_decision.md`
- `reports/P82_training_and_checkpoint_selection.md`
- `reports/P82_multiseed_generation_results.md`
- `reports/P82_equal_time_and_token_analysis.md`
- `reports/P82_multitarget_condition_control.md`
- `reports/P82_condition_intervention_results.md`
- `reports/P82_next_algorithm_recommendation.md`
- 三个训练 Seed 的全部 Checkpoint。
- 精确200万主任务 Token 快照。
- 首个60秒 CUDA 更新时钟快照。
- P82 训练资源账本。
- 原始生成请求。
- ALIGNN/P0 评价结果。
- 共同参考库。

P82 使用三个训练 Seed：

- 821。
- 822。
- 823。

每种训练方法均完成三个 Seed、每组2000步。

### P82 主目标结果

主目标：

\[
E_{\mathrm{target}}=-1.00\pm0.35\ \mathrm{eV/atom}
\]

| 方法 | Seed 821 | Seed 822 | Seed 823 | 三 Seed 均值 |
|---|---:|---:|---:|---:|
| D1847 MLE | 48.2% | 40.2% | 41.8% | 43.40% |
| D20000 MLE | 40.2% | 48.4% | 39.4% | 42.67% |
| D20000 K2 | 53.0% | 52.6% | 48.6% | 51.40% |

Frozen+C2 和 Frozen T1.08 均为40.2%。

### P82 关键配对比较

| 比较 | 平均差值 | Seed 级95% CI |
|---|---:|---|
| D20000 MLE − D1847 MLE | −0.73 pp | [−21.17,+19.71] |
| D20000 MLE − Frozen T1.08 | +2.47 pp | [−9.91,+14.84] |
| D20000 K2 − D20000 MLE | +8.73 pp | [−2.00,+19.46] |

三个 Seed 中，K2 相对 MLE 的主目标联合产出点差均为正。

### P82 等预算结果

| 比较 | 固定200万主任务Token | 固定60秒更新时钟 |
|---|---:|---:|
| D20000 MLE − D1847 MLE | −10.33 pp | −2.33 pp |
| D20000 K2 − D20000 MLE | +6.33 pp | +3.33 pp |

区间较宽，均不能据此确认稳定优势。

P82 还发现：

- 固定200万 Token 下，小数据有效 Epoch 约7.48。
- 大数据有效 Epoch 约0.69。
- 固定 Token 不代表相同重复曝光。
- 固定时间不代表相同有效 Token。
- K2 辅助预测计算必须单独计入。

### 历史结论

P82 的最终裁决为 INCONCLUSIVE。

本轮必须保留该历史裁决，不得因为 P83 结果较好而追溯性修改 P82。

P83 的目标是对 P82 的等预算结果进行独立请求复核。

---

## 三、P83-A：Checkpoint 恢复与审计

不重新训练。

直接读取 P82 封存 Checkpoint。

### A1. 恢复模型

恢复：

- MLE Seed821。
- MLE Seed822。
- MLE Seed823。
- K2 Seed821。
- K2 Seed822。
- K2 Seed823。

必须核实：

- Checkpoint SHA256。
- 原始 MatterGPT 初始化。
- Tokenizer。
- 模型架构。
- 训练 Seed。
- 训练数据 Manifest。
- 训练步数。
- 实际主任务 Token 曝光量。
- K2 辅助任务曝光量。
- 累计训练时间。
- 对应 CUDA 更新时钟。

不能混用 P81 和 P82 不同数据划分的权重。

不能把验证集选出的 Checkpoint 与其他预算快照混为一谈。

### A2. 三种固定预算快照

每个 Seed、每种方法，分别恢复以下三类 Checkpoint。

**B1：相同训练步数**

- MLE Step2000。
- K2 Step2000。

比较相同 Optimizer Updates 下的表现。

**B2：相同主任务 Token**

使用 P82 已保存的精确200万主任务 Token 快照。

比较：

- MLE 2M 主任务 Token。
- K2 2M 主任务 Token。

必须分别记录 K2 辅助预测任务实际使用的额外 Token 和计算量。

**B3：相同训练时间**

使用 P82 已保存的首个60秒 CUDA 更新时钟快照。

比较：

- MLE 60秒快照。
- K2 60秒快照。

严格复用 P82 对60秒 CUDA 更新时钟的定义。

不得将它直接称为纯 GPU 内核计算时间。

记录实际超出量、同步时间、持卡时间及共享 GPU 干扰。

P82 的最大超出量为0.056秒，必须读取本轮每个快照的真实记录。

### A3. 三类预算必须分开

| 比较 | 控制变量 | 不能忽略的变量 |
|---|---|---|
| B1 | Optimizer Updates | 总计算量、Token、辅助任务 |
| B2 | 主任务 Token | Epoch、辅助任务、训练时间 |
| B3 | CUDA 更新时钟 | 实际 Token、Updates、总计算量 |

不允许把三种预算合并成一个平均性能数字。

不允许将相同步数等同于相同计算预算。

不允许将相同主任务 Token 等同于相同训练阶段。

不允许将60秒 CUDA 更新时钟等同于完全相同 FLOPs。

---

## 四、P83-B：全新配对请求设计

本轮必须使用全新的生成请求。

不能复用 P82 的正式请求、开发请求和条件交换请求。

### B1. 正式实验臂

只比较：

- MLE。
- K2。

Frozen+C2 和 Frozen T1.08 沿用 P82 历史结果作为参考。

不需要重新生成冻结模型。

### B2. 三种请求面板

为三种预算分别创建独立 Request Manifest：

- B1：Equal Updates。
- B2：Equal Main-task Tokens。
- B3：Equal CUDA Update Clock。

每个请求面板建议300个配对 Request Group。

三个面板互不重叠。

同一个面板中：

- MLE 和 K2 使用相同目标条件。
- 使用相同 Request ID。
- 使用相同采样 Seed。
- 使用相同 C2 配置。
- 使用相同最大序列长度。

三个训练 Seed 使用相同的请求面板，以便观察跨模型 Seed 的方向一致性。

正式生成前冻结所有 Manifest。

总生成规模：

\[
3\ \mathrm{budgets}
\times
3\ \mathrm{training\ seeds}
\times
2\ \mathrm{methods}
\times
300
=
5400
\]

即5400条模型生成请求。

如果 Benchmark 发现预算不足：

允许在正式生成前将每个请求面板统一缩小到200条。

所有方法和 Seed 必须同步缩小。

不得看到部分实验结果后调整请求数。

### B3. 主要属性目标

沿用 P82 主目标：

\[
E_{\mathrm{target}}=-1.00\pm0.35\ \mathrm{eV/atom}
\]

本轮不重复开展四目标属性实验。

不重新开展条件交换实验。

不增加新的属性窗口。

本轮只确认 K2 的等预算训练收益。

---

## 五、P83-C：统一推理和重构

所有模型统一：

- 原始 MatterGPT Tokenizer。
- 原始 C2。
- Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- 首 EOS 截断。
- CIF 重构。
- 合理性检查。
- StructureMatcher。
- 共同参考库。

不修改 C2。

不引入 P75 的新重构补丁。

不使用不同的解码参数帮助 K2 获得优势。

所有失败请求、超时和未决结构均保留在分母。

CPU 重构协议必须与 P82 一致。

如果 CPU 队列拥塞：

统一延长所有方法的处理时间或统一停止并保留未决记录。

不能只为 K2 提供更多重构时间。

---

## 六、P83-D：主要评价指标

主评价器：

**官方冻结 ALIGNN。**

辅助评价器：

**P0。**

组成 Ridge：

仅用于辅助诊断。

不修改评价器。

不修改属性窗口。

不重新开展评价器准入审计。

### D1. 主要终点

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

即：

合理、唯一、共同参考库外且命中目标形成能代理窗口的结构产出率。

全部请求进入分母。

### D2. 结构指标

必须报告：

- 合理结构率。
- 合理唯一率。
- 共同库外合理唯一率。
- 扩展库外合理唯一率。
- 微调训练集匹配率。
- 重复结构率。
- 周期图 E2 覆盖。
- 三维结构 E3 覆盖。
- 几何多样性。

### D3. 属性指标

必须报告：

- ALIGNN 联合产出率。
- P0 联合产出率。
- 属性命中率。
- 属性评价覆盖率。
- 目标形成能绝对误差。
- 代理属性预测分布。

### D4. 计算指标

必须报告：

- 实际训练时间。
- CUDA 更新时钟。
- 主任务 Token。
- K2 辅助任务 Token。
- Optimizer Updates。
- GPU 推理时间。
- CPU 重构时间。
- 每小时合理唯一结构产出。
- 每小时代理联合产出。

不要把训练成本和部署推理成本混合。

---

## 七、P83-E：核心配对统计

本轮只有三个独立训练 Seed。

不能将大量请求视为大量独立训练 Seed。

### E1. 三种预算下的差值

分别计算：

\[
\Delta_{\mathrm{K2-MLE}}^{(B)}
=
Y_{\mathrm{K2}}^{(B)}
-
Y_{\mathrm{MLE}}^{(B)}
\]

其中：

\[
B\in\{
\mathrm{EqualUpdates},
\mathrm{EqualTokens},
\mathrm{EqualTime}
\}
\]

每个预算分别报告：

- Seed821 差值。
- Seed822 差值。
- Seed823 差值。
- 三 Seed 平均差值。
- Seed 间标准差。
- Seed 级95%区间。
- 配对 Request Group 95% Bootstrap 区间。

建议4000次 Bootstrap。

每个 Seed 内先计算配对请求结果。

然后单独汇总 Seed 级差异。

不能直接把所有 Seed 的请求合并后，计算一个看似非常窄的置信区间并称为训练 Seed 级区间。

### E2. 主要终点与次要终点

主要终点：

**Equal CUDA Update Clock 下的 ALIGNN 联合产出差值。**

次要终点：

- Equal Updates。
- Equal Main-task Tokens。
- P0 联合产出。
- 共同库外合理唯一率。
- 每小时有效结构产出。

三种预算必须分别完整报告。

不得因为某种预算下 K2 表现最好，就忽略其他预算。

### E3. 训练 Seed 一致性

重点观察：

- 三个 Seed 是否都为正向。
- 是否有某个 Seed 完全反向。
- 平均收益是否由单个 Seed 主导。
- 训练 Seed 间方差是否过大。

三个 Seed 数量有限。

如果训练 Seed 级区间跨零：

标记跨 Seed 稳定性尚未确认。

不能仅凭请求级区间得出训练稳定性结论。

### E4. 结构质量护栏

K2 不仅要提高属性命中，还必须保持结构生成能力。

建议检查：

- 共同库外合理唯一率。
- 合理率。
- 重复率。
- 几何多样性。

不能用属性代理命中提高，掩盖大量结构合理性和新颖性损失。

---

## 八、P83-F：机制解释与历史诊断复核

本轮不重新开展大规模机制分析。

只使用已有历史数据回答 K2 收益可能来自哪里。

### F1. 训练轨迹

读取：

- P81 学习曲线。
- P82 三 Seed Checkpoint。
- P82 等预算训练日志。
- K2 辅助预测损失。
- MLE 生成 NLL。
- K2 主任务 NLL。
- K2 多步辅助损失。

比较：

- 相同步数。
- 相同 Token。
- 相同时间。

观察 K2 的优势是否来自更快收敛、辅助监督正则化或其他已观测差异。

不能只凭总 Loss 下降就认定机制成立。

### F2. 多步预测收益

复用 K2 已保存的各预测位置 Loss。

分析：

- 一步预测。
- 第二步预测。
- 其他已有预测距离。
- 不同 Token 类型。
- 不同序列阶段。

只读取现有记录。

不重新训练。

不为了获得机制解释重新运行昂贵的 Transformer Forward。

### F3. 历史机制限制

重点读取：

- P45—P55 的 K2/MTP 相关结果。
- P55 约束介入归因。
- P56 创新候选分析。
- P57—P63 的历史训练结果。

必须检查此前已经 STOP 的假设。

尤其是：

**P55 已经没有证据支持特定约束介入位置存在稳定独立收益。**

因此：

- 不得直接重新提出约束介入加权。
- 不得把事件感知权重包装成已经验证的改进。
- 不得重复历史失败的固定位置辅助监督假设。

如果现有证据不足以定位 K2 的收益来源：

明确标记 MECHANISM UNRESOLVED。

不强行制造理论解释。

---

## 九、P83-G：最终算法准入标准

本轮只决定是否值得进入下一阶段的针对性 K2 算法改进。

不直接认定 K2 为论文第二创新点。

### G1. GO：K2 基础收益值得深化

建议满足：

1. Equal CUDA Update Clock 下 K2 平均 ALIGNN 联合产出至少提高3 pp。
2. 三个 Seed 均为正向，或没有明显反向 Seed。
3. 请求组配对区间支持正向收益。
4. P0 不存在明确相反的收益证据。
5. 共同库外合理唯一率没有明显退化。
6. Equal Updates 和 Equal Tokens 结果能够解释其训练效率特征。

如果 Equal Time 有收益但 Equal Tokens 没有收益：

必须明确说明收益主要属于实际时间预算优势，不能宣称数据效率优势。

如果 Equal Tokens 有收益但 Equal Time 没有收益：

必须明确说明算法可能需要额外计算，不能宣称计算效率优势。

### G2. CONDITIONAL GO

如果：

- K2 三个 Seed 方向基本一致。
- 主要点估计为正。
- 但请求级或 Seed 级区间仍然跨零。
- 机制尚未明确。

只允许推荐一个有限的机制研究方向。

不立即进行大规模三 Seed 新训练。

### G3. STOP

如果：

- Equal Time 收益无法复现。
- K2 只在某一个 Seed 有优势。
- 共同库外结构质量明显下降。
- P0 出现明确相反结论。
- K2 优势完全依赖更多计算。
- 没有独立于普通辅助正则化的机制证据。

则保留 K2 作为成熟基线，不继续围绕 K2 增加复杂结构。

### G4. 第二创新点准入

只有在确认基础收益后，才能进一步研究针对性算法改进。

标准 K2 本身是成熟方法。

不能直接把标准 K2 当作原创算法。

第二创新点必须包含：

- 明确的现有算法缺陷。
- 有证据支持的改进机制。
- 相对于标准 K2 的独立收益。
- 相对于成熟相关算法的公平比较。
- 多 Seed 复验。
- 结构与属性代理评价。
- 必要的独立真实属性验证。

---

## 十、P83-H：下一算法方向的选择

如果 K2 通过本轮等预算复核，才考虑下一阶段的机制研究。

优先考虑：

**数据与计算预算约束下的多步预测监督分配。**

候选形式：

\[
L=
L_{\mathrm{MLE}}
+
\sum_{k=1}^{K}\lambda_kL_{\mathrm{MTP}}^{(k)}
\]

但不能直接启动该算法。

需要先回答：

1. 第二步预测是否贡献主要收益？
2. 更远预测是否真正提供额外信息？
3. K2 的收益是否仅来自增加训练目标？
4. K2 的计算成本是否抵消其生成收益？
5. 不同预测距离是否存在学习效率差异？
6. 是否有成熟的自适应多步预测算法可以直接复现？

如果现有证据支持某个预测距离存在明确不足：

可以研究自适应预测距离权重或预算分配。

如果无法证明：

不开展新的 MTP 改进。

### 其他候选方向

| 发现的问题 | 后续候选研究 |
|---|---|
| K2 需要额外计算才能获得收益 | 计算预算约束的多步预测 |
| 多步预测收益集中于少数距离 | 自适应预测距离分配 |
| 预测任务之间存在梯度干扰 | 多任务梯度优化 |
| 不同序列阶段的辅助收益差异明显 | 阶段感知辅助监督 |
| K2 仅在小数据有效 | 数据规模自适应训练 |
| K2 优势不稳定 | 停止算法深化，保留成熟基线 |

最终只推荐一个方向。

不得一次启动多个新算法。

---

## 十一、资源与服务器配置

服务器：

`compute-2`

指定物理 GPU：

**0、6。**

共享模式。

允许与其他任务共同使用。

不得独占显卡。

不得终止其他进程。

不得修改其他任务配置。

本轮不训练模型。

GPU 总预算上限：

**1.5 GPU·h。**

包括：

- Checkpoint 恢复。
- 模型推理。
- CIF 重构所需 GPU 计算（如有）。
- ALIGNN/P0 评价。
- 必要的分布诊断。

CPU 负责：

- CIF 重构。
- StructureMatcher。
- E2/E3 结构匹配。
- Bootstrap。
- 统计汇总。

启动检查：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

先 Benchmark。

如果预算不足：

优先保留 Equal CUDA Update Clock 和 Equal Updates 两个比较。

Equal Main-task Tokens 可以作为第三优先级，但不能静默删除。

如果需要统一减少请求数量，必须在正式请求冻结之前完成。

每个预算面板的请求数必须一致。

支持断点续传。

达到预算上限后停止。

---

## 十二、交付目录

新建：

`experiments/P83_k2_equal_budget_independent_validation/`

P14—P82 历史文件全部只读。

核心报告：

1. `reports/P83_protocol.md`
2. `reports/P83_checkpoint_audit.md`
3. `reports/P83_equal_updates_results.md`
4. `reports/P83_equal_tokens_results.md`
5. `reports/P83_equal_time_results.md`
6. `reports/P83_training_efficiency_analysis.md`
7. `reports/P83_k2_mechanism_analysis.md`
8. `reports/P83_next_algorithm_recommendation.md`
9. `reports/P83_final_decision.md`
10. `reports/P83_experiment_summary.csv`

保存：

- Checkpoint SHA256。
- 三类预算的模型对应关系。
- 全新 Request Manifest。
- 原始生成 SLICES。
- CIF。
- ALIGNN/P0 预测。
- 结构匹配结果。
- 配对 Bootstrap 原始结果。
- Seed 级统计。
- GPU/CPU 资源账本。
- 完整源码。
- SHA256SUMS。

未执行的任务标记 NOT RUN。

不要生成大量重复 Markdown。

---

## 十三、最终结果表

### 表一：Equal Updates

| Seed | MLE Step2000 | K2 Step2000 | 配对差值 | 95% CI |
|---|---:|---:|---:|---|
| 821 | | | | |
| 822 | | | | |
| 823 | | | | |
| 平均 | | | | |

### 表二：Equal Main-task Tokens

| Seed | MLE 2M Token | K2 2M Token | 配对差值 | 95% CI |
|---|---:|---:|---:|---|
| 821 | | | | |
| 822 | | | | |
| 823 | | | | |
| 平均 | | | | |

### 表三：Equal CUDA Update Clock

| Seed | MLE 60s | K2 60s | 配对差值 | 95% CI |
|---|---:|---:|---:|---|
| 821 | | | | |
| 822 | | | | |
| 823 | | | | |
| 平均 | | | | |

### 表四：辅助结构和属性指标

| 预算 | 方法 | 合理唯一率 | 共同库外唯一率 | P0联合产出 | 训练集匹配率 | 几何多样性 |
|---|---|---:|---:|---:|---:|---:|
| Equal Updates | MLE | | | | | |
| Equal Updates | K2 | | | | | |
| Equal Tokens | MLE | | | | | |
| Equal Tokens | K2 | | | | | |
| Equal Time | MLE | | | | | |
| Equal Time | K2 | | | | | |

### 表五：实际资源效率

| 预算 | 方法 | Updates | 主任务Token | 辅助Token | 同步时间 | GPU·h |
|---|---|---:|---:|---:|---:|---:|
| Equal Updates | MLE | | | | | |
| Equal Updates | K2 | | | | | |
| Equal Tokens | MLE | | | | | |
| Equal Tokens | K2 | | | | | |
| Equal Time | MLE | | | | | |
| Equal Time | K2 | | | | | |

### 表六：下一算法研究准入

| 候选方向 | 真实缺陷证据 | 独立收益证据 | 历史实验风险 | 决定 |
|---|---|---|---|---|
| 自适应预测距离 | | | | |
| 阶段感知 MTP | | | | |
| 预算约束 MTP | | | | |
| 梯度优化 | | | | |
| 数据规模自适应监督 | | | | |
| 停止 MTP 深化 | | | | |

---

## 十四、最终必须回答的问题

1. K2 的主目标联合产出优势能否在全新请求中复现？
2. Equal Updates 下 K2 是否优于 MLE？
3. Equal Main-task Tokens 下 K2 是否优于 MLE？
4. Equal CUDA Update Clock 下 K2 是否优于 MLE？
5. 三个 Seed 的收益方向是否一致？
6. K2 是否损害共同库外合理唯一率？
7. K2 是否增加训练集结构匹配率？
8. K2 是否具有更高的每小时有效结构产出？
9. K2 的辅助预测计算成本是多少？
10. K2 的收益是否主要来自更多辅助训练计算？
11. 多步预测收益主要集中在哪些预测距离？
12. 历史 P55 的阴性归因对当前结果有什么约束？
13. K2 的收益是否能够与普通辅助正则化区分？
14. K2 是否值得作为第二创新点的基础算法？
15. 下一阶段最值得研究的唯一算法方向是什么？
16. 是否有充分依据启动下一阶段算法训练？

---

## 十五、研究纪律

- 不修改 P82 的 INCONCLUSIVE 裁决。
- 不重新训练 MatterGPT。
- 不修改 K2。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改属性评价器。
- 不修改目标属性窗口。
- 不修改合理性标准。
- 不改变共同参考库。
- 不使用历史测试请求。
- 不使用正式测试请求选步。
- 不将相同步数称为相同计算量。
- 不将相同 Token 称为相同 Epoch。
- 不将60秒 CUDA 更新时钟称为纯内核计算时间。
- 不将请求级区间称为训练 Seed 级区间。
- 不将标准 K2 直接称为原创算法。
- 不重复 P55 已经 STOP 的约束介入假设。
- 不为了制造创新点强行设计自适应权重。
- 不启动新的 MTP 训练。
- 不启动 BSP、LoRA、PCF。
- 不开展 DFT。
- 不超过1.5 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 所有阴性结果完整保留。

---

## 十六、开始执行

现在开始执行 P83。

使用 compute-2 物理 GPU 0、6，共享模式。

首先恢复 P82 已封存的三个 Seed 的 MLE 和 K2 Checkpoint。

依次完成：

1. Checkpoint SHA256 和预算记录核查。
2. Equal Updates 的 Step2000 配对生成。
3. Equal Main-task Tokens 的2M配对生成。
4. Equal CUDA Update Clock 的60秒配对生成。
5. 全新请求下的结构重构和属性评价。
6. 三 Seed 配对统计。
7. 历史 K2 辅助预测 Loss 分析。
8. P55 历史阴性证据复核。
9. 最终算法研究准入。

本轮不训练新模型。

不增加新网络模块。

不再开展多目标条件实验。

不重新进行材料数据审计。

不重复已经完成的历史诊断。

必须实际使用新请求验证 K2 的等预算收益。

**最终目标：确认标准 K2 是否具有独立、可复现的训练收益，并据此决定是否值得针对多步预测机制进行下一阶段算法改进。**

如果 K2 在三个预算下都没有稳定收益，停止围绕 K2 进行算法深化。

如果只有固定时间下有收益，研究计算预算约束下的训练效率。

如果固定 Token 和固定步数也有收益，再分析多步预测监督本身的独立贡献。

如果 K2 的收益明确但机制未解决，只推荐一个有直接证据支持的机制研究方向。

P83 完成后，必须进入实际算法改进或明确收口，不再无限延长基础诊断阶段。