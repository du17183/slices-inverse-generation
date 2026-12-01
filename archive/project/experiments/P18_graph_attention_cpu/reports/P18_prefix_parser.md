# SLICES v4.0.2 增量周期商图

**全量解析对账通过。** 固定源码 `94ef8e079b69c37138159805e3c701b8df87a5d7`，使用官方 `SliceDataset.__getitem__` 的空格分词、`>` BOS 和 `<` EOS/PAD。继承冻结 P15 `Grammar` 的策略 4 头部词表和词法阶段。词表给出 0–19 索引，节点来自声明次序。

冻结 train 1903 与 val 238 共 2,141 个独立 Group ID。逐条使用官方 `from_SLICES` 的原始和去重模式，比对元素、逐边有向端点和实际整数平移。用 NetworkX 对照去重后的覆盖、度、分量及最短路。原生完整检查状态也逐条对齐。字段差异 0，全部原生接受。真实记录中双分量 1，重复边 0。

U 读到第一个端点后，V 读到第二个端点后，两者只是按读入时间出现的引用。直到平移词的三个字符均随该单词读入，才提交新的周期边、更新覆盖、度数、分量和最短路。以原顺序记录所有边。去重时若 u>v 则交换 u,v 并反平移号。原生同端点自边保存不同符号。严格词法未知状态为吸收态，不重新解释后缀。

EOS 作为预测候选查询的是当前可见前缀。要求完整边界，加原生 `check_SLICES(strategy=4,dupli_check=False)`。它检查商图循环数、全部覆盖、轴支持、轴支撑差和 Eon 基例程。不要把该布尔通过当作物理三维重构成功。官方后端为 `SLICES.to_structures`，冻结评价再经过拓扑嵌入、GFN-FF、NequIP CPU 精化和几何护栏。

| 夹具 | 阶段 | 节点 | 完整边/去重后 | 分量 | C2允许EOS | 原生可结束 | 已知无法补全 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| isolated | edge | 3 | 4/4 | 2 | False | False | False |
| duplicate_reverse | edge | 2 | 5/4 | 1 | True | True | False |
| self_image_sign | edge | 1 | 4/4 | 1 | True | True | False |
| two_components | edge | 2 | 6/6 | 2 | True | True | False |
| out_of_range | unknown | 1 | 0/0 | 1 | False | False | True |
| unknown_translation | unknown | 1 | 0/0 | 1 | False | False | True |
| partial | second | 2 | 1/1 | 1 | False | False | False |
| vocab_unaddressable | edge | 21 | 1/1 | 21 | False | False | True |
| bad_then_good | unknown | 2 | 0/0 | 2 | False | False | True |
| no_axis | edge | 1 | 4/4 | 1 | True | False | False |
| early_eos | ended | 2 | 0/0 | 2 | False | False | 已终止 |
| literal_bos_in_body | unknown | 2 | 0/0 | 2 | False | False | True |

无轴夹具已具备完整边和全部覆盖，C2 允许 EOS，真实原生检查拒绝。双分量夹具独立保留，未额外强制全商图连通。裸 parser 的宽松尾段截断路径不作为前缀词法定义。已消费 EOS 的失败请求属于终止事件，活前缀不可补全标签只用于还在解码的状态。

[官方词表入口](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py#L47) · [策略 4 读入](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L274) · [真实终止](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L471) · [三维重构入口](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1770) · [逐图对账](../data/parser_corpus.jsonl)
