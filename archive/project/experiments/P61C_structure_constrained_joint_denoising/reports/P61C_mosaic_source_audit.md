# Mosaic 源码和 CPU 数值复现

【已直接核查】Meihua Dang 与 Stefano Ermon，NeurIPS 2026，MIT，提交 `36945e4b3c64913e23962e0924a8b40a84c58807`。官方源码和论文将 `LM × token automaton` 在固定长度上的均值场分布做精确条件化。 `mosaic/sampling/sequential.py:29,63,108,165` 分别是采样入口、反向完成质量、顺序条件抽样和边际；已知 Token 用 `forced_tokens` 钳制，未知用 -1。`parallel.py:42,483,494` 平行版本用转移矩阵、边界消息与树状分治降采样深度；变长序列可由顺序版本处理。接受路径权重成积，归一化由初始状态的 backward mass 给出。顺序版保存 B×L×E 量，密矩阵并行实现可以到 B×L×N²。基准的速度取决于自动机状态、词表和实际输入。

CPU 复现官方测试 **12 通过**，包括精确枚举距离、已知位置及变长。首次缺 automata-lib，补齐至独立私有目录后重试，日志保留。兼容吸收 MDLM 的接入点是 clean 因子的分布和已确定值，推进仍应保留 MDLM 的 reveal 概率。不把整条 FSA 的全局条件化套称本文原创。General C2 若编码节点覆盖 bitset，最坏随已声明节点指数增长，本轮未导入完整 FSA。

[论文](https://arxiv.org/abs/2607.07026) · [作者发表信息](https://cs.stanford.edu/~mhdang/) · [MIT 源文件](../official_repositories/mosaic/LICENSE) · [官方实际测试](../logs/mosaic_upstream_retry.log)
