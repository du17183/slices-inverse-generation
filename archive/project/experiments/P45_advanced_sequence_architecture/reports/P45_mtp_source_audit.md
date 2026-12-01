# P45 多词元预测原始来源

【已直接核查】访问日 2026-11-24。Gloeckle 等人的 ICML 2024 论文 §2 将因果主干 f_s、分别以 Transformer 层实现的 f_hk 与共享 unembedding f_u 连接。多个分支只读同一前缀，各自监督一个真未来偏移，最短偏移仍定义标准自回归概率，训练时主干把多分支梯度累加。图 2 按头顺序执行 forward/backward，释放每头词表激活，再对共享主干反传，降低同时保留的词表梯度峰值。辅助头可关掉作正常采样，另可用作自投机草稿并经 verifier 验收。13B 代码模型在 HumanEval/MBPP 解题量相对基线提高 12%/17%，4-token 自投机在报告场景最高 3×。规模收益在更大模型更明显，§4 的小型实验是重复二词名 induction 与算术外推。对于 5,137 万参数晶体生成的收益仍需独立验证。[PMLR 原文](https://proceedings.mlr.press/v235/gloeckle24a.html) · [PDF §2–4](https://arxiv.org/pdf/2404.19737)。

Meta 官方 Hugging Face 模型卡列出四个 7B 目录，即 200B/1T code tokens 与 1/4-token 的组合，并给 tokenizer 与推理例程 example_completion.py。文件树实际出现同意信息共享门，未认证访问无法核实 Python 文件内部或二进制内容，完整作者预训练代码未核实。P45 以论文数学和本地原始 Block/LM Head 复现机制，官方词表与权重不能加载到 MatterGPT。[模型卡](https://huggingface.co/facebook/multi-token-prediction/blob/main/README.md) · [文件访问](https://huggingface.co/facebook/multi-token-prediction/tree/main)。

| 后续 | 机制 | P45 取舍 |
| --- | --- | --- |
| DeepSeek-V3 §2.2（2024） | 顺序 MTP。拼接当前位置前一级隐藏表示和下一位置真词嵌入再预测更远一步。 | P45 所有预测头只读同一前缀，不引入该偏移 teacher forcing。 [技术报告](https://arxiv.org/abs/2412.19437) · [仓库](https://github.com/deepseek-ai/DeepSeek-V3) |
| L-MTP（2025） | 跳跃未来位置，提供训练程序和作者权重入口。 | EA1 仅换固定两目标的头归属，事件闭合对齐属结构领域假设。 [论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/94688d323a78c2f4979eb742f7050c42-Abstract-Conference.html) · [仓库](https://github.com/Xiaohao-Liu/L-MTP) |
| Pre-Training Curriculum（ACL 2025） | 研究对多步目标的分阶段预训练。 | 固定训练预算与权重，不加课程混杂。训练发布未核实。 [论文](https://aclanthology.org/2025.acl-long.1243/) |
| Adaptive MTP（2026 预印本） | 根据 verifier 接受反馈动态选择草稿长度，无须改预训练。 | 与历史 P33 推理方向有交叉，本轮不实施。 [论文](https://arxiv.org/abs/2610.28619) |

P45 直接复用本地双流主干与 183 类 unembedding，新增的独立 Transformer Block 只用于 k>1。它属于等输出词表的迁移，原论文的 n 个独立层及规模设置不会全量照搬。

## 尺度反例

【已直接核查】图 3 比较 300M–13B 的六个不同尺寸，至少 91B code tokens。论文在等计算量对照中明确报告小尺寸的 code pass@ 指标会退化，随着规模扩大才逆转。与此不同，§4.1 以 1M–1B 非嵌入参数训练儿童故事的二词名 induction；2-token 的优势在 ≤30M 较强，至 100M 左右消失。另一项算术外推随任务设计变化。P45 的 51.37M 双流原模型属于不同任务、权重状态和数据量，不能把代码和小型合成任务趋势混合成先验结论。[原论文图 3、图 7](https://arxiv.org/pdf/2404.19737)。
