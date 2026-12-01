# 模块关闭等价

CPU 的五组真实序列包含合法头部、元素声明、U、V、周期标签、结束和部分边。比较融合 Hidden、logits、softmax、Top-30、Top-p 0.9 及冻结合法集合，均逐位或集合精确相等。两种关闭方式均验证，即直接绕过适配器，及启用观测路径但令 α=0。跳过路径不注册 hook、不启动 SSM、不分配节点表，实际走原模型 forward。α=0 的观测对照仍执行适配器，用于确认零残差的数值合同。

H20 该项 **PASS**。跨增量与整段的注意力规约另按固定数值容差校验。

[CPU 回执](../data/cpu_tests.json) · [GPU 回执](../benchmarks/gpu_tests_partial.json)
