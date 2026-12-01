# P52：TOP-FP32 数值精度修复与三 Seed 独立验证

## 一、研究目标

项目：

`@PROJECT_ROOT@`

研究方向：

Token Order Prediction for SLICES Autoregressive Generation。

毕业论文：

《基于深度学习的材料逆向生成》

本阶段只研究 TOP 的排序目标数值精度问题。

核心问题：

**将 TOP 的排序目标从 FP16 改为 FP32，在保持原始算法、窗口长度和训练预算不变的情况下，能否改善排序监督质量，并最终提高 SLICES 条件生成质量？**

本轮不研究新的排序算法，不加入结构事件加权，不修改 ListNet，不调整预测窗口，不改变网络结构。

必须区分：

1. FP32 是否恢复了排序目标的数值区分度。
2. FP32 是否改善 TOP 排序学习。
3. FP32 是否改善 Transformer 的 Next Token 建模。
4. FP32 是否改善 C0/C2 生成。
5. 是否具有超越标准 MTP 的独立算法收益。

数值精度改善本身不自动构成原创算法。

---

# 二、历史实验背景

首先读取：

`experiments/P50_mtp_future_supervision_research/`

`experiments/P51_mtp_forensic_audit/`

重点文件：

- `TOP/reports/P50_TOP_source_audit.md`
- `TOP/reports/P50_TOP_objective_audit.md`
- `TOP/reports/P50_TOP_pilot.md`
- `reports/P51_TOP_precision_audit.md`
- `reports/P51_TOP_tie_analysis.md`
- `reports/P51_TOP_target_information.md`
- `reports/P51_TOP_implementation_difference.md`
- `reports/P51_decision.md`
- `reports/P51_unified_experiment_summary.csv`

同时读取：

- P46 Parallel MTP K=2 三 Seed Checkpoint。
- P48 W3 最强固定权重 Checkpoint。
- P50 TOP 原始训练配置。
- P50 TOP Seed 42 Checkpoint。
- P50 TOP 逐样本生成结果。
- TOP 官方训练代码。
- TOP 训练目标生成代码。
- TOP ListNet Loss 实现。
- P50 所有原始 Token ID 和排序目标。

## 2.1 P51 已确认的关键事实

训练集统计：

- 有效位置：267,455。
- 首分并列位置：251,575。
- 并列率：94.06%。
- P51 确认上述并列全部由 FP16 舍入造成。
- FP32 恢复了首次出现距离的区分度。

原论文作者实现也使用 FP16 排序目标。

因此本轮 FP32 是对原算法数值实现的精度变体，不应描述为发现了原论文的错误。

## 2.2 P50 TOP 生成结果

| 方法 | C0 合理唯一/500 | C2 合理唯一/500 |
|---|---:|---:|
| Parallel K=2 | 258 | 458 |
| TOP FP16 | 272 | 422 |
| TOP FP16 等时 | 280 | 433 |

TOP FP16 的 C0 有一定收益，但 C2 明显退化。

本轮希望验证：

FP32 是否能够保留 C0 的正向信号，同时恢复 C2 的生成能力。

## 2.3 历史结论

P50 原始 TOP 判定 STOP。

P51 TOP 判定 CONDITIONAL GO。

P52 只负责完成精度单变量验证。

不修改 P50/P51 的历史裁决和文件。

---

# 三、P52-A：严格冻结实验变量

本轮只有一个自变量：

**TOP 目标计算精度。**

建立两个实验臂：

| 编号 | 方法 | 排序目标 |
|---|---|---|
| T0 | Original TOP-FP16 | FP16 |
| T1 | TOP-FP32 | FP32 |

除排序目标精度外，所有实验配置完全一致。

必须冻结：

1. MatterGPT Backbone。
2. Tokenizer。
3. Vocabulary。
4. TOP 预测头。
5. TOP ListNet Loss。
6. 未来 Token 窗口长度。
7. 训练数据。
8. 训练数据顺序。
9. Optimizer。
10. Learning Rate。
11. Batch Size。
12. Gradient Accumulation。
13. Gradient Clipping。
14. Dropout。
15. Model AMP 精度。
16. Optimizer Updates。
17. 原始 Token 曝光。
18. 有效监督位置数量。
19. Sampling 参数。
20. C0/C2 解码协议。

固定窗口：

`4096`

禁止修改窗口长度。

禁止修改 TOP 排序公式。

禁止调整 ListNet 温度。

禁止增加结构 Token 权重。

禁止加入事件加权。

禁止修改 TOP Head。

禁止同时增加 MTP K=2 辅助 Loss。

本轮只比较 FP16 与 FP32。

---

# 四、P52-B：TOP 排序目标精度实现

这是本轮最重要的实现部分。

## B1. 原始 FP16 实现

严格复现 P50 作者代码。

保留：

- 原始未来距离构造。
- 原始窗口4096。
- 原始特殊 Token 处理。
- 原始目标转换。
- 原始 Softmax。
- 原始 ListNet。
- 原始 Mask。
- 原始 Loss Reduction。

不能为了制造 FP16 与 FP32 的差异而额外修改其他逻辑。

## B2. FP32 实现

从原始 Token ID 开始，使用整数计算未来 Token 的首次出现距离。

在任何低精度转换之前保留精确整数距离。

后续：

- 距离目标转换为 FP32。
- 目标分布 Softmax 使用 FP32。
- ListNet 目标使用 FP32。
- LogSoftmax 使用 FP32。
- Loss 累加使用 FP32。

原始模型的 Forward、Backbone AMP、Logits 精度和 Optimizer 精度全部保持不变。

**不要把模型整体从 BF16/FP16 改成 FP32。**

本轮 FP32 只针对 TOP 排序目标数值路径。

## B3. 特殊情况

必须正确处理：

- 未来窗口内首次出现的 Token。
- 窗口内重复出现的 Token。
- 窗口内未出现的 Token。
- EOS。
- Padding。
- 空窗口。
- 序列末尾不足4096 Token 的位置。
- 不同特殊 Token 的原始规则。

未出现 Token 的处理必须严格沿用作者实现。

不能随意将负无穷改成大负数。

不能将自然相同的排序目标人为打散。

## B4. 精度一致性

必须验证：

1. FP16 与 FP32 的首次出现距离在整数计算层面一致。
2. 两者的差异仅发生在目标数值表示和由此产生的排序分布上。
3. 未出现 Token 的 Mask 一致。
4. EOS 和 Padding 的有效位置一致。
5. 所有监督位置的索引一致。
6. FP32 不会增加有效监督位置数量。
7. 不会出现 NaN 或 Inf。
8. FP32 目标分布归一化正确。

输出：

`reports/P52_precision_implementation.md`

`reports/P52_precision_correctness.md`

---

# 五、P52-C：三个训练 Seed

本轮直接采用三个独立训练 Seed：

- Seed 42。
- Seed 43。
- Seed 44。

每个 Seed 都分别训练：

- TOP-FP16。
- TOP-FP32。

总计六个训练运行。

## C1. 初始化

每个 Seed 内，FP16 和 FP32 两臂使用完全相同的：

- MatterGPT 初始权重。
- TOP Head 初始权重。
- 随机种子。
- 数据顺序。
- Batch 清单。
- Optimizer 初始化。
- 学习率调度。

不同 Seed 独立初始化和训练。

不得将 Seed 42 训练完成的 TOP 权重用于 Seed 43 或44。

## C2. Seed 42 历史权重

P50 TOP Seed 42 的 FP16 Checkpoint 可以作为历史参考。

但只有满足以下条件时，才允许直接复用：

- 初始化一致。
- 源码版本一致。
- 数据划分一致。
- 数据顺序一致。
- 训练预算一致。
- Optimizer 一致。
- 训练更新一致。
- Checkpoint 选择规则一致。

如果任何关键条件无法核实，重新训练 Seed 42 的 FP16 对照。

不得为了节省计算而使用不匹配的历史 Checkpoint。

## C3. 训练预算

严格沿用 P50 TOP 实际训练配置。

记录：

- Optimizer Updates。
- 原始 Token 曝光。
- TOP 有效监督位置。
- TOP Loss。
- NTP Loss。
- Forward Time。
- Backward Time。
- Optimizer Time。
- GPU Active Time。
- 总训练墙钟。
- 峰值显存。
- 训练 FLOPs 估计。

两臂必须使用相同原始 Token 曝光量。

FP32 排序目标可能略微增加内存和计算时间。

必须实际测量，不能假设完全没有额外成本。

## C4. Checkpoint

统一保存：

- 0%。
- 25%。
- 50%。
- 75%。
- 100%。

最终 Checkpoint 依据预先冻结的验证规则选择。

不得根据 C0/C2 最终测试结果选择 Checkpoint。

输出：

`reports/P52_training_design.md`

`reports/P52_training_results.md`

---

# 六、P52-D：排序目标学习验证

在正式生成之前，先验证 FP32 是否真正改善 TOP 学习。

## D1. 目标并列率

分别统计：

- FP16 首分并列率。
- FP32 首分并列率。
- 自然相同排序目标的比例。
- FP16 舍入造成的额外并列比例。
- 不同首次出现距离区间的并列比例。

重点验证 P51 发现的：

251,575/267,455 个位置存在 FP16 舍入并列。

FP32 应该恢复其中真实可区分的距离关系。

不能把未出现 Token 的自然并列也计为精度问题。

## D2. 排序指标

分别评价：

1. ListNet Loss。
2. TOP Top-1 Accuracy。
3. Ranking Correlation。
4. First-occurrence Ranking Accuracy。
5. Top-5 Future Token Recall。
6. 节点引用 Token 排序准确率。
7. 第一端点 U 排序准确率。
8. 第二端点 V 排序准确率。
9. 周期标签排序准确率。
10. EOS 相关排序表现。

所有指标分别报告三个训练 Seed。

## D3. NTP 主任务

统一比较：

- Next Token NLL。
- Long Sequence NLL。
- EOS NLL。
- H1 NLL。
- 结构相关 Token NLL。

重点检查：

FP32 是否改善排序目标，同时没有损害主任务。

不能只报告 TOP Loss。

## D4. 训练稳定性

比较：

- 三 Seed 收敛曲线。
- 梯度范数。
- 梯度异常。
- TOP Loss 波动。
- NTP Loss 波动。
- 不同训练阶段的目标分布。

输出：

`reports/P52_ranking_learning_analysis.md`

`reports/P52_next_token_analysis.md`

---

# 七、P52-E：统一生成评价

本轮必须完成端到端生成验证。

不能仅凭排序目标和 NLL 改善判断 FP32 成功。

## E1. 主要实验方法

必须比较：

1. TOP-FP16。
2. TOP-FP32。
3. Frozen MatterGPT。
4. Parallel MTP K=2。
5. P48 W3。
6. 同曝光 MLE。

优先复用 P46/P48 已有 Checkpoint。

但所有方法必须使用本轮统一的生成请求清单。

不得直接拼接不同历史请求的结果作为配对统计。

如果历史 Checkpoint 与本轮协议不兼容，必须标记，并决定是否重新训练。

## E2. 生成请求规模

三个训练 Seed：

每个 Seed、每种方法、每种解码方式：

500 条请求。

C0：500 条。

C2：500 条。

TOP 两臂共：

\[
3\times2\times2\times500=6000
\]

条请求。

MLE、K=2、W3、Frozen 使用可复用的兼容 Checkpoint 进行共同请求评价。

如果计算预算不足：

优先保证 TOP-FP16 与 TOP-FP32 的三个 Seed 配对比较。

不得只扩大 FP32 的请求数量。

不得只报告最佳 Seed。

所有失败请求计入分母。

## E3. 统一生成协议

所有模型使用：

- 相同形成能目标。
- 相同晶系。
- 相同 Sampling Seed。
- 相同 Sampling 参数。
- 相同 C0/C2。
- 相同 Tokenizer。
- 相同 C2 Parser。
- 相同 CIF 重构后端。
- 相同 StructureMatcher。
- 相同首 EOS 读出。

C0 使用 P28 修复后的首 EOS 截断。

C2 使用 P30 冻结实现。

不能修改 C2 以配合 TOP-FP32。

## E4. 生成指标

分别报告：

### 有效性

- SLICES Syntax Validity。
- Parser Success。
- CIF Reconstruction Success。
- Reasonable Structure Rate。
- Reasonable Unique Structure Rate。

### 新颖性

- 训练集外合理唯一结构。
- 训练集匹配数量。
- 几何近邻。
- 结构簇数量。

### 多样性

- 平均两两几何距离。
- 平均最近邻距离。
- 独立角度指纹。
- 元素组成分布。

### 条件控制

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构内代理命中率。

形成能采用冻结代理模型评价，不能称为 DFT。

### 效率

- TOP Token/s。
- 生成 GPU 时间。
- CPU 重构时间。
- StructureMatcher 时间。
- 完整流水线墙钟。
- 每分钟合理唯一结构数量。

CPU Worker 数量、核数、缓存和重构版本必须固定。

输出：

`reports/P52_generation_results.md`

`reports/P52_diversity_novelty_analysis.md`

`reports/P52_property_control_analysis.md`

`reports/P52_compute_efficiency.md`

---

# 八、P52-F：预注册放行门

在查看正式生成结果之前，生成：

`reports/P52_preregistered_analysis.md`

本轮主要比较：

TOP-FP32 vs TOP-FP16。

辅助比较：

TOP-FP32 vs Parallel K=2。

TOP-FP32 vs P48 W3。

## F1. 数值目标门

必须证明：

1. FP32 确实恢复了真实排序区分度。
2. 目标分布没有自然信息丢失。
3. ListNet 数值稳定。
4. 排序学习改善在三个 Seed 上基本一致。

## F2. 排序学习门

TOP-FP32 必须相对 FP16 在至少一项主要排序指标上取得有意义的改善。

建议主要指标：

First-occurrence Ranking Accuracy。

不能只依靠 TOP Loss 下降。

## F3. C0 生成门

相对 TOP-FP16：

建议合理唯一率至少不下降超过2个百分点。

如果 FP32 的 C0 发生明显退化，即使排序更准确，也不能认为整体改进成功。

## F4. C2 生成门

相对 TOP-FP16：

合理唯一结构率建议提高至少3个百分点。

同时：

相对 P48 W3 和 Parallel K=2，不得出现明显的结构产出退化。

如果 FP32 只改善 TOP 内部排序，却仍明显落后强生成基线，应将结果定位为数值实现改善，而不是第二算法创新。

## F5. 新颖性和多样性

相对最强基线：

- 训练集外合理唯一结构不能明显下降。
- 几何多样性至少保留90%。
- 训练集匹配不能明显增加。

## F6. 属性护栏

形成能代理 MAE：

相对同曝光 MLE 的恶化不超过0.05 eV/atom。

同时报告共同覆盖结构上的配对 MAE。

## F7. 训练成本

FP32 目标计算成本必须合理。

报告：

- CPU 目标构造耗时。
- GPU 训练时间。
- 显存增加。
- 完整训练成本。
- 生成推理成本。

不得通过额外训练时间制造收益。

## F8. 统计

三个 Seed 独立报告。

请求级 Bootstrap 与训练 Seed 级不确定性分开。

对于合理唯一结构：

Bootstrap 时必须重新执行结构去重。

不能把同一个 Checkpoint 的500条请求当作500个独立训练模型。

三个训练 Seed 方向不一致时，不能只报告合并结果。

---

# 九、P52-G：结果解释与算法创新边界

必须区分四种结果。

### 情况 A：FP32 改善排序和生成

这是最理想情况。

允许进入 TOP-FP32 的独立确认和进一步 SLICES 专用排序目标研究。

但 FP32 本身仍属于数值实现改进，不应直接称为原创算法。

### 情况 B：FP32 改善排序，但生成没有改善

说明数值精度问题真实存在，但 TOP 的排序学习优势没有转化为 SLICES 生成收益。

停止当前 TOP 生成改进路线。

### 情况 C：FP32 不改善排序

说明 FP16 舍入并列虽然存在，但不是 TOP 生成退化的充分解释。

停止当前精度修复方向。

### 情况 D：FP32 改善 C0，但 C2 仍然明显退化

说明数值精度修复只能解决部分问题。

不能作为第二核心算法。

必须完整报告质量与多样性权衡。

---

# 十、P52-H：后续研究准入

本阶段不同时开展其他新算法。

但必须根据结果提出下一步方案。

如果 TOP-FP32 通过：

下一步研究 SLICES 专用结构排序目标。

如果 TOP-FP32 只改善数值排序：

归档精度实现，停止当前 TOP 路线。

然后研究：

**Periodic Graph Relation Joint Prediction**

核心问题：

能否在不同等价 SLICES 序列化下，学习一致的周期图关系表示？

先检查：

- 等价序列化预测一致性。
- 节点编号重映射。
- 周期平移关系。
- 图关系表示。
- 因果性。
- 未来信息泄漏。

不直接重新做 P35 Pointer Head。

不直接重新做 P18 Graph Bias。

不直接重新做 P19 Legal Endpoint Loss。

必须先证明存在独立机制。

输出：

`reports/P52_next_research_plan.md`

---

# 十一、P52-I：compute-2 GPU 资源配置

指定服务器：

`compute-2`

指定物理 GPU：

**GPU 0、GPU 5。**

允许与其他训练任务共享。

不得独占 GPU。

不得终止其他任务。

不得修改其他任务配置。

## I1. 启动前检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

确认：

- 物理 GPU 0 型号、显存和利用率。
- 物理 GPU 5 型号、显存和利用率。
- 当前进程。
- 实际剩余显存。
- CPU 内存。
- 磁盘空间。

## I2. GPU 映射

同时使用物理 GPU 0 和5：

`CUDA_VISIBLE_DEVICES=0,5`

进程内通常对应：

- `cuda:0` → 物理 GPU 0。
- `cuda:1` → 物理 GPU 5。

必须记录实际映射。

不得误用其他物理 GPU。

## I3. 共享规则

1. 不申请 GPU 独占。
2. 不终止其他任务。
3. 不默认占满显存。
4. 启动前检查剩余显存。
5. 监控其他任务显存变化。
6. 根据实际资源调整 Batch Size。
7. 使用 Gradient Accumulation 保持有效 Batch。
8. 不影响其他任务正常运行。
9. GPU 0、5 可以分别执行 FP16 和 FP32 对照，但必须确保两边资源条件可比。
10. 如果共享负载导致训练吞吐明显不一致，优先改为交替运行，并按真实时间统计。

不得把 GPU 资源争用误认为 FP32 算法本身的额外成本。

## I4. 预算

根据 P50 TOP 实际训练耗时估算六个训练运行。

建议本轮 GPU 预算上限：

**3 GPU·h。**

该预算包括：

- TOP-FP16 训练。
- TOP-FP32 训练。
- 必要的训练冒烟。
- GPU 生成评价。
- 计入真实 GPU 占用。

如果实际估算超过预算：

先报告，不得擅自扩大。

优先保证 FP16/FP32 三 Seed 配对训练，而不是重复历史基线训练。

CPU 重构时间单独报告。

---

# 十二、P52-J：执行顺序

严格按顺序：

第一步：P50/P51 历史 Checkpoint 与源码审计。

第二步：TOP-FP16 和 TOP-FP32 目标构造 CPU 对照。

第三步：确认两个版本仅存在目标精度差异。

第四步：冻结三 Seed 训练配置和统计方案。

第五步：Seed 42、43、44 配对训练。

第六步：统一验证排序目标和 Next Token NLL。

第七步：统一生成 C0/C2 请求。

第八步：并行 CPU CIF 重构。

第九步：多样性、新颖性和代理属性分析。

第十步：训练成本与吞吐分析。

第十一步：最终 GO/STOP 裁决。

不得根据中间 Seed 的生成结果调整其他 Seed 的训练配置。

不得在 Seed 42 表现不好时修改 FP32 目标函数。

---

# 十三、P52-K：交付物

新目录：

`experiments/P52_top_fp32_precision/`

生成：

1. `reports/P52_precision_implementation.md`
2. `reports/P52_precision_correctness.md`
3. `reports/P52_training_design.md`
4. `reports/P52_preregistered_analysis.md`
5. `reports/P52_training_results.md`
6. `reports/P52_ranking_learning_analysis.md`
7. `reports/P52_next_token_analysis.md`
8. `reports/P52_generation_results.md`
9. `reports/P52_diversity_novelty_analysis.md`
10. `reports/P52_property_control_analysis.md`
11. `reports/P52_compute_efficiency.md`
12. `reports/P52_next_research_plan.md`
13. `reports/P52_decision.md`
14. `reports/P52_experiment_summary.csv`

保存：

- FP16 排序目标。
- FP32 排序目标。
- 原始整数首次出现距离。
- 训练数据清单。
- 三 Seed Checkpoint。
- 初始化 SHA256。
- 训练日志。
- TOP 排序指标。
- NTP 验证曲线。
- 原始生成 Token。
- C0/C2 请求清单。
- CIF。
- StructureMatcher 结果。
- 几何指纹。
- 逐请求评价。
- 统计脚本。
- GPU 时间记录。
- SHA256 清单。

---

# 十四、最终必须回答的问题

1. FP16 首分并列是否全部来自数值舍入？
2. FP32 是否恢复了真实首次出现距离的排序信息？
3. 作者原始实现与本地实现是否一致？
4. FP32 是否改善 TOP 排序准确率？
5. 是否改善节点引用 Token 排序？
6. 是否改善第二端点和周期标签排序？
7. 是否改善 Next Token NLL？
8. 是否改善长序列 NLL？
9. 是否改善 C0 合理唯一结构？
10. 是否改善 C2 合理唯一结构？
11. 是否优于标准 Parallel MTP K=2？
12. 是否优于 P48 W3？
13. 是否保持训练集外合理唯一结构？
14. 是否保持几何多样性？
15. 是否改善形成能代理评价？
16. FP32 是否增加显著训练成本？
17. 三个训练 Seed 是否方向一致？
18. FP32 是数值实现优化，还是能够进一步支持新的 SLICES 专用算法？
19. 是否值得开展 Structure-aware TOP？
20. 如果 TOP-FP32 仍然失败，下一步是否应转向周期图关系联合预测？

---

# 十五、严格执行纪律

1. P14—P51 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改原始 TOP 数学目标。
4. 不修改窗口4096。
5. 不修改 Tokenizer。
6. 不修改 C0。
7. 不修改 C2。
8. 不增加结构事件 Loss。
9. 不增加节点引用 Loss。
10. 不调整 ListNet 温度。
11. 不调整 TOP 权重。
12. 不同时修改 Model AMP 精度。
13. 不修改 Backbone。
14. 不修改预测头。
15. 不训练 MuToR。
16. 不训练 LightMTP。
17. 不训练 Mamba。
18. 不开展 DFT。
19. 不扩大材料数据库。
20. 不使用未经认证的旧 Alex 数据。
21. 不使用测试集调参。
22. 不只报告最佳 Seed。
23. 不把排序 Loss 改善等同于生成改善。
24. 不把请求级置信区间当作训练 Seed 置信区间。
25. 不把代理预测称为 DFT。
26. 不因 FP32 排序更精确就自动认定算法有效。
27. 不因某个 Seed 失败就随意改变其他 Seed 配置。
28. 不通过额外 GPU 预算制造收益。
29. 不终止 compute-2 上的其他任务。
30. 所有失败和异常完整归档。

---

# 十六、最终研究目标

当前第一核心算法候选仍然是：

**SLICES 动态端点引用与闭合预算约束解码。**

标准 K=2 MTP 保留为已有训练方法和辅助研究贡献。

P52 的任务是验证 TOP-FP32 能否解决 P51 已确认的排序目标精度问题，并将数值精度改善转化为真实生成收益。

如果成功，下一步才研究 Structure-aware TOP。

如果失败，停止当前 TOP 路线，转向周期图关系联合预测等新的 MTP 机制。

**本轮只改变一个变量：TOP 排序目标精度。必须用三个独立训练 Seed 和统一 C0/C2 评价，给出可信的最终结论。**

现在开始执行 P52，不要只输出计划。