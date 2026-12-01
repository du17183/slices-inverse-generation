# 注入验证

唯一注入位点是 property stream 的条件 token 输出 `prop_nn`。32→512 无偏置线性映射一次应用至每条请求，在自回归全前缀和缓存模式使用同一条件向量。通过上下文进入临时 hook，退出时会清理。无额外 SLICES token，无位置移动，无改变 token 级 C2 约束。若 z 恰为 0，线性投影贡献也为 0。

零 latent、固定 prior mean、改变 z、固定 z 改变属性均实际测试。CPU 校验包括零 z 精确同值和 decoder cache 等价，GPU 冒烟测到的误差在 `metrics/benchmark.json`。固定 z 改变 e 的工程效应和 40 对最终结构响应以不同证据记录。
