# P24 官方论文与实现

两份 GitHub 官方 tarball 均在独立目录保存。GitHub REST 的分支查询返回配额拒绝，提交身份由官方下载包的 Git pax comment 提取并在 CPU 测试重核。

| 方法 | 固定源码提交 | tar.gz SHA256 | 官方可运行入口 |
|---|---|---|---|
| ICL-SC | `364f4578ab5586bfb7ea87b2828ad236b77ab7e5` | `e348d2f1e73d98acfd3dfa12cd0ee25472094521686e1e7886180597b7907ce2` | `transformers-master/examples/curriculum/train_samsum_icl.sh` |
| Rho-1 | `32965907a2aa71192e8b760fe6391b7c5246d4dc` | `c42982b6301efd2d32998417e81a46e88403388d16293305ffe96217fbf43def` | `rho-1/math-evaluation-harness` 固定子模块，只有评估作为发布入口 |

## ICL-SC

【已直接核查】论文 §2 的语义是把每个输出的后缀作为监督目标。较长前缀给出了额外上下文，缩短要生成的跨度。它能解释训练任务为什么较易，无法单凭此推出对晶体端到端生成有利。每次验证未改善时按步幅降低比例，后续再评估。固定切点随输出长度变化，避免极短文本无法参与。只要相应训练阶段实际观察到该样本，就经历不同跨度。最终阶段前缀长度为零，每个输出 token 仍按原自回归顺序分解。EOS 是末端监督。论文图 2 明确兼容 decoder-only，§3 的 GPT-2 用于 STRAP 风格迁移，按 500 步看验证困惑度并采用 patience 3。论文另比较五种 NLG 任务，样本尺度、输出长度和所用基座有差异，未给出对 MatterGPT 生成长度分层的效果。 [论文正文 §2–4](https://aclanthology.org/2023.acl-long.666.pdf)

【已直接核查】官方 README 给 Python 3.7、PyTorch 1.7.0、Transformers 4.7.0。公开 SAMSum 启动器使用 BART-large、每设备批 4、累积 8、LR 3e−5、最多 30 轮、500 步 warmup、验证 ROUGE-2、patience 3、初值 0.6、步长 0.3。训练入口 633–649 行注入比例并计算损失，709–812 行以历史最优验证分数触发转阶段或早停。BART 在 1323–1332 行先保留已移位的 decoder input，后把每序列前 `floor(valid_len*p)` 个标签改成 −100，1374–1377 行用全批有效 token 均值。论文 Eq.2/Algorithm 1 给每样本平均再批平均，长短权重与发布代码略异。本轮 I2 采用发布代码聚合。仓库内有 GPT-2 基础实现和通用 Transformer 测试，通过搜索未找到 STRAP 的专用训练脚本或修改后的 GPT-2 mask 分支。 [固定代码](https://github.com/JiaQiSJTU/InsampleCurriculumLearning/tree/364f4578ab5586bfb7ea87b2828ad236b77ab7e5/transformers-master/examples/curriculum) · [公开 BART 损失](https://github.com/JiaQiSJTU/InsampleCurriculumLearning/blob/364f4578ab5586bfb7ea87b2828ad236b77ab7e5/transformers-master/src/transformers/models/bart/modeling_bart.py#L1316)

【已直接核查】官方 SAMSum 入口在现环境 `--help` 阶段缺 nltk。当前也无论文配套数据与 BART checkpoint。源码验收直接执行固定上游 BART 标签处理的 AST 代码，另做本地 MatterGPT 因果与损失测试。P24 迁移用完整验证 NLL、固定短 Pilot，复用验证停滞调节和切点规则。真正要改的是损失位置和调度。条件编码、词表、注意力、推理均走原路径。I3 的跨度自适应研究尚未启动。 [本地测试](../logs/cpu_test_final.log)

## Rho-1

【已直接核查】主实验从相同基础 LM 初始化目标模型和参考模型，用高质量目标分布语料以全 token CE 训练参考模型 3 轮；数学语料约 0.5B token，通用参考语料约 1.9B token，以 Tulu-v2、OpenHermes-2.5 等为来源。固定参考给大预训练语料逐 token 预打分。差值 `L_student − L_reference` 以当前前向动态更新。选择率为预设超参，批内按差值排序，前 k% 对学生 CE 取平均。基础机制为硬选择，丢弃位置的直接损失为零，保留该 token 作为后续位置的因果上下文。基础推理不调用 reference。原论文也报告自参考和替代打分作为独立消融，不能用同一学生初始 checkpoint 直接替代主实验的参考合同。 [论文 §2.2、§3.1、§3.4](https://arxiv.org/html/2404.07965v4)

【已直接核查】数学实验 1.1B/7B 学生选择率为 60%/70%，批预算 1M 输入 token。对照是相同基础模型的普通继续预训练。论文分别记录语料、实际选中 token 与硬件运行成本。稠密训练仍计算全部位置，额外离线参考训练及前向也应计入端到端计算。GitHub 主 tarball 实际有 README、示例与输出、评估子模块指针；未发布可独立运行的训练、打分链或标明身份的目标参考权重。README 列出 Rho-Math-1B/7B 与 Interpreter 学生权重，均不能直读 MatterGPT 的 183 词标签。论文的推理设置含 vLLM 0.3.2。P24 可按公式实现小 Transformer 内的 mask，独立参考模型的数据前置仍阻塞。 [提交与 README](https://github.com/microsoft/rho/tree/32965907a2aa71192e8b760fe6391b7c5246d4dc) · [方法论文](https://arxiv.org/html/2404.07965v4)

【已直接核查】官方 Rho 评估子模块已取得 `7fd4949d3febd4f735e5ea31c39e03b9b81f37d3`，tarball SHA256 `9e72431216b8f593474d928e6e57b7d218483d71d6bb5fe015c2770d129896a8`。实际入口 `scripts/run_eval.sh` 调 `math_eval.py`，依赖 vLLM、transformers、datasets 等。评估 CLI 的 `--help` 在导入 vLLM 时停止。两份官方工程的完整端到端运行均未进行，已核查与迁移相关的代码片段及本地工程合同。 [官方子模块](https://github.com/ZubinGou/math-evaluation-harness/tree/7fd4949d3febd4f735e5ea31c39e03b9b81f37d3) · [入口日志](../logs/upstream_entrypoints.log)
