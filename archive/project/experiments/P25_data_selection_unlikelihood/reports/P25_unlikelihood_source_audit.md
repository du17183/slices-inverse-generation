# P25 Unlikelihood 源码及迁移范围

【已直接核查】Welleck 等 ICLR 2020 论文 §5 给出 token-level next-token MLE 加负候选惩罚，单项为 `−log(1−pθ(u|prefix))`。默认 token 候选来自前文中已见 token，同时排除真实目标。论文序列级算法在真实前缀后用当时的学生模型解码，定位生成后缀中重复 n-gram 的 token，以约 0.5 概率在普通训练和序列惩罚更新间切换。WikiText-103 是论文主要数据，公开设置含 k=50 的真实前缀、N=100 的 greedy 续写和重复 n=4。论文的复现结果针对自然文本中的重复。 [论文 §5–6](https://arxiv.org/html/1908.04319v2#S5)

【已直接核查】官方归档快照 `944465589c0fab534fe6d14a5db2850ddeee43ce`，tar SHA256 `c451cdac4d376adb6fa219033f938ed247c9bdcd1e0543bb78ac30da3f71ca01`。token 文件 `custom/candidate_penalty_ce_loss.py:35–70` 用前文三角 mask，按词表 scatter，排除 gold，求 `-log(max(1-p,1e-5))` 的和，再加在 MLE 上。旧实现把被替换项写入 PAD 索引，迁移不以 EOS 复用旧 PAD 写入。sequence 文件 `custom/sequence_penalty_loss.py:29–55,100–113` 在 greedy 真实前缀的生成上收集位置，只在重复 span 求和，floor 为 1e-20，按 completion token 记 sample size。交替更新入口 `custom/language_modeling_with_generation.py:71–89`。GPT-2 另有一套专用入口。旧 Fairseq 只作为源码核对，依任务要求无安装。 [固定代码](https://github.com/facebookresearch/unlikelihood_training/tree/944465589c0fab534fe6d14a5db2850ddeee43ce/custom)

本地 CPU 执行官方 n-gram 函数 AST 和 token 惩罚表达式，核对方向、掩码和归一敏感性。B 线保持最大似然、条件和自回归架构。U2 嵌入带证书的高概率错误，U3 在冻结 M1 的已生成续写上标首个可靠错误，使用离策略数据与同步 MLE，属 SLICES 适配。合法重复、native rank/重构失败但无法归因到 token、非目标命中均不作为训练惩罚。U1 负候选按同位置同数量从其他有证书 Token 均匀抽样。λ 主点 0.25，0.125 和分母变化只做 CPU 局部梯度消融。 [负样本与损失](../src/negative25.py) · [官方损失复查](../data/cpu_contract.json) · [训练合同](../configs/preregistered.md)
