# P25 LESS 源码与数学口径

【已直接核查】ICML 2024 的 LESS 由 Xia 等提出。官方快照 `8abf9628b9a814ac3045445eebc8ba3c908fdc78`，tar SHA256 `ef4d2afdf5d3fa9d699fd20ff8f55123ce519385ff52a692f18fe6ca71d56b1d`，提交身份来自 Git 官方 archive 元数据。论文使用 FLAN v2、CoT、Dolly、Open Assistant 训练池，任务查询来自独立 few-shot 样本。参考模型是经过低参 warmup 的选择模型，可和最终训练模型有不同身份。正常流程保留 warmup 的模型与 Adam 状态，独立提取候选和目标 Query 梯度，然后训练所选子集。与 Rho-1 的区别是优化器状态与 Query 梯度提供匹配信号，流程不需要一套用于逐 token 提供参考 NLL 的高质量教师。 [ICML 论文](https://proceedings.mlr.press/v235/xia24c.html) · [公式全文](https://arxiv.org/html/2402.04333#S3)

| 步骤 | 代码与核查 |
|---|---|
| Warmup | 官方 `less/scripts/train/warmup_lora_train.sh`，例用 5% 和 LoRA，训练期间保存模型和 optimizer moments |
| 候选 | `collect_grad_reps.py:111–126`，以每样本 loss 做梯度，通过已有 checkpoint 的 moments 计算 `m' = .9m + .1g`、`v' = .999v + .001g²`、`Γ = m'/sqrt(v'+1e-8)`。缓存实现省略 bias correction 和 AdamW 权重衰减 |
| Query | 同文件的 SGD 梯度路径。Query 返回带方向的梯度，候选路径中只有训练梯度经过 Adam 变换 |
| 降维 | `collect_grad_reps.py:192–218`，TRAK Rademacher。README 的默认投影宽 8,192。代码归一见 285–301 行 |
| 影响分 | `matching.py:31–83` 的投影特征矩阵乘法、归一 checkpoint 权重、按子任务对 Query 取均值后跨子任务取 max。论文 §4.2 先平均 Query 投影再取余弦，发布脚本在合并后的逐行归一版本上求配对均值。两种聚合有差别 |
| 子集 | `write_selected_data.py` 依 influence 排名，官方 README 再以所选数据跑目标训练。论文的公开 NLP 收益适用其任务和规模 |

[固定代码](https://github.com/princeton-nlp/LESS/tree/8abf9628b9a814ac3045445eebc8ba3c908fdc78) · [训练说明](https://github.com/princeton-nlp/LESS/tree/8abf9628b9a814ac3045445eebc8ba3c908fdc78#data-selection-pipeline)

【已直接核查】本轮使用代码式 optimizer direction。对官方函数的 AST 片段实测相同 FP32 张量逐位相等。复用固定 MatterGPT 的无偏置 LM head，在候选训练组中用 Adam 真更新 32 steps 获得两个 moment 快照。256 维随机符号、top 25/50/75%、独立内部折、仅 LM Head 是面向当前数据的适配。Q1/Q2/Q3 分开计分，各自是一项任务，不事后对三个指标取 max。没有安装或运行作者的 Llama/LoRA 训练。P17 M1 未附可恢复 Adam 状态，本轮用真实新 warmup 构造，明确与历史 optimizer 分开。 [CPU 合同](../data/cpu_contract.json) · [实验代码](../src/less25.py)
