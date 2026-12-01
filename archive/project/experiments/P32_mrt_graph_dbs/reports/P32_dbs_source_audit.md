# P32-B｜Diverse Beam Search 原文与接口

【已直接核查】Vijayakumar 等人（AAAI 2018，§3–4）把总束宽 \(B\) 分成 \(G\) 组，每组宽 \(B/G\)。同一局部步 \(t\)，先更新靠前组，再用其当前 Token 计数修正后组扩展分数。最简单的 Hamming 策略从后组候选累积分扣除 λ×此前各组该 Token 的出现次数。组内按累积分排名。按步每组最多考察 \((B/G)|V|\) 个扩展，总扩展量为 \(O(TB|V|)\)。实际耗时取决于模型批处理、前缀缓存和 EOS。核查日期 2026-11-22。 [论文](https://ojs.aaai.org/index.php/AAAI/article/view/12340)

【已直接核查】作者代码的 commit 为 2c2eb814322d66a32f49be7a32c006e5ceb0c170。Lua 的 add_diversity（19–97 行）复制原生 log-prob 后加 n-gram 罚分，beam_step（100–154 行）保留父束、累积分和原始 log-prob，beam_search（220–307 行）按组错开全局时间，保存首 EOS 或到长度上限的候选。P32 保留单 Token Hamming 机制并采用首 EOS 合同。完成束不再扩展，精确字符串重复去重。长度归一化为可见参数，CPU 测试取指数 0。 [作者仓库](https://github.com/Cloud-CV/diverse-beam-search/tree/2c2eb814322d66a32f49be7a32c006e5ceb0c170) · [归档实现](../external/diverse-beam-search/dbs/beam_utils.lua)

【已直接核查】MatterGPT 原生 model.py:331 实现单轨采样。PyTorch 提供张量运算。Transformers v4.52.3 文档有 HammingDiversityLogitsProcessor，SLICES C2 的独立语法状态仍需自行维护。当前 CPU 版直接包装 Grammar 与 State。缓存键为条件固定后的完整当前 Token 前缀，可测试缓存开关结果一致。此次作者 Torch7 图像应用未运行。 [Transformers 文档](https://huggingface.co/docs/transformers/v4.52.3/internal/generation_utils#transformers.HammingDiversityLogitsProcessor) · [P32 实现](../src/dbs32.py)
