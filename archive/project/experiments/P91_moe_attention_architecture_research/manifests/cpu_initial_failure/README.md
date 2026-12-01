# 第一次 CPU 门记录

CausalSoft 的基类缓存没有 locals 字段，新增独立的前缀槽缓存。DenseWide 通过初始输出及因果测试后，检查器仍在找旧 adapters 名称，改为从新宽 FFN 模块提取梯度。TalkPostLate 去掉本地过渡版的恒等预混合计算，通过专用的后混合路径重测。保留早期源码与检查回执。修复发生在对应模型 GPU 起跑前。
