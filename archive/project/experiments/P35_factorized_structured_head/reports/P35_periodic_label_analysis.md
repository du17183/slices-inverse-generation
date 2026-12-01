# P35 周期平移分类

固定词表的 27 类为 +++, ++-, ++o, +-+, +--, +-o, +o+, +o-, +oo, -++, -+-, -+o, --+, ---, --o, -o+, -o-, -oo, o++, o+-, o+o, o-+, o--, o-o, oo+, oo-, ooo。每个检查点 9,693 个验证事件。给定真实前缀和已提交的 U、V 后预测。H0、H1、H2 的周期 logits 在该位置相同。

| 头 | 42 | 43 | 44 | 合并准确率 | NLL/周期词 |
| --- | --- | --- | --- | --- | --- |
| H0 | 53.66% | 53.94% | 55.61% | 54.40% | 1.5829 |
| H0-fit | 53.05% | 52.74% | 54.32% | 53.37% | 1.7568 |
| H1 | 53.66% | 53.94% | 55.61% | 54.40% | 1.5829 |
| H2 | 53.66% | 53.94% | 55.61% | 54.40% | 1.5829 |
| H3 | 53.76% | 53.75% | 55.15% | 54.22% | 1.6020 |
| H4 | 53.31% | 53.62% | 54.91% | 53.94% | 1.6978 |

H3−H0 的准确率差为 -0.18 [-0.43, +0.07] pp。H3−H4 为 +0.28 [-0.01, +0.56] pp。H3 通过预写的周期准确率护栏。三个 checkpoint 与六个头的 27×27 矩阵如下，行为真值，列为预测。

| Checkpoint | H0 | H0-fit | H1 | H2 | H3 | H4 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | [H0](../runs/42/H0/tau_confusion.json) | [H0-fit](../runs/42/H0-fit/tau_confusion.json) | [H1](../runs/42/H1/tau_confusion.json) | [H2](../runs/42/H2/tau_confusion.json) | [H3](../runs/42/H3/tau_confusion.json) | [H4](../runs/42/H4/tau_confusion.json) |
| 43 | [H0](../runs/43/H0/tau_confusion.json) | [H0-fit](../runs/43/H0-fit/tau_confusion.json) | [H1](../runs/43/H1/tau_confusion.json) | [H2](../runs/43/H2/tau_confusion.json) | [H3](../runs/43/H3/tau_confusion.json) | [H4](../runs/43/H4/tau_confusion.json) |
| 44 | [H0](../runs/44/H0/tau_confusion.json) | [H0-fit](../runs/44/H0-fit/tau_confusion.json) | [H1](../runs/44/H1/tau_confusion.json) | [H2](../runs/44/H2/tau_confusion.json) | [H3](../runs/44/H3/tau_confusion.json) | [H4](../runs/44/H4/tau_confusion.json) |

周期分类的相对效果未挽回端点退化。[全量配对区间](../data/paired_contrasts.csv)
