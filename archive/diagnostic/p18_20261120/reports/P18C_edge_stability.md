# P1.8-C｜稳定边与临界边

**PASS（EconNN 操作定义）**。预先固定参考 [0.1, 0.15, 0.2, 0.25, 0.3]，保留 [0.125, 0.175, 0.225, 0.275]。12/4/4 原始 CIF 分开报告。P=1 为持续出现，P=0 为在合理候选中持续不出现，其他为临界。物种、配位数和距离裕度均输出。终端接受取双向局部 MEFIR 阈值并应用 10 Å 截断。CIF 控制不参与优化效应。

| CIF 组 | 类别 | N | 保留参数同类 | 外域 .075/.35 同端 |
| --- | --- | ---: | ---: | ---: |
| train | stable | 494 | 100.00% | 100.00% |
| train | critical | 94 | 76.60% | 未核查 |
| train | absent | 46 | 100.00% | 60.87% |
| validation | stable | 116 | 100.00% | 100.00% |
| validation | critical | 12 | 100.00% | 未核查 |
| validation | absent | 9 | 100.00% | 100.00% |
| heldout | stable | 136 | 100.00% | 91.18% |
| heldout | critical | 36 | 83.33% | 未核查 |
| heldout | absent | 18 | 100.00% | 66.67% |

重建 S0 的标签生成结果为生成 86/100、CIF 20/20。内部网格同类受固定几何下阈值单调性约束，外域只作敏感性检查。两者均不能判定化学成键真值。

| 生成边类 | N | 距离中位 Å | 参考 .20 裕度中位 Å |
| --- | ---: | ---: | ---: |
| stable | 1697 | 1.3895 | 0.2148 |
| critical | 343 | 2.4255 | -0.0337 |
| absent | 4154 | 4.4058 | -2.9448 |

[持久度](../results/p18/edge_persistence.csv) · [边裕度](../results/p18/edge_margin.csv) · [分类](../results/p18/edge_classification.csv) · [分层](../results/p18/edge_class_strata.csv)
