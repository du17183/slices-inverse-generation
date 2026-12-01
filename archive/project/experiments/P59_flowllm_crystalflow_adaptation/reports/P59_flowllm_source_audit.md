# FlowLLM 官方机制

【已直接核查】完整题名为 *FlowLLM: Flow Matching for Material Generation with Large Language Models as Base Distributions*。作者为 Anuroop Sriram、Benjamin Kurt Miller、Ricky T. Q. Chen、Brandon M. Wood，发表于 NeurIPS 2024。作者将 LLaMA-2 微调为晶体文本生成器，文本包含晶格边长及夹角、元素和分数坐标。文本解析为 Structure 后成为 flow 的初始几何。按组成配对原始样本和 LLM 样本并对同元素位置作对齐。后段沿 FlowMM 的流形架构训练配对速度场。因此可以借用先验→精修的分解，不能直接将 LLM 输出替换为 SLICES 字符串就得到同一个 checkpoint。

- 文本模板、生成及训练分别在 `templating.py`、`llama_sample.py` 和 `llama_finetune.py`。流模块在配套 FlowMM，`src/flowmm/model/model_pl.py` 的 sample、初始化和 Flow Matching objective 读取带 `_initial` 的字段。几何网按当前晶格和坐标构边。
- 原论文 Table 2 报告 FlowLLM 与 FlowMM 的生成结构与其 CHGNet 弛豫后结构匹配率 94.9% 和 74.3%，作者报告的匹配样本 RMSD 0.023 和 0.096 Å，CHGNet 两端能量差 0.0898 和 0.3031 eV/atom，平均松弛步数 37.97 和 191.98。此处是原论文比较。P59 没有执行该队列。

[原论文与附件](https://proceedings.neurips.cc/paper_files/paper/2024/hash/51d317df78eded9eb3c9d3fb1091c279-Abstract-Conference.html) · [冻结源码](../official_repositories/crystal-text-llm/README.md)
