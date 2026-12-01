# MuToR CPU 门

8/8 PASS。通过 AST 只执行作者预处理函数，在四个偏移逐元素比对 mask、标签与位置。检查大小不同的 batch、EOS 后标签屏蔽和偏移 RNG。真实 MatterGPT 初始化权重逐项相同。测试原生 H1 容差一致、变更 register 向量不影响 H1、变更未来 token 不影响过去 H1 或 register、禁止跨 register、梯度进入两分支与共享 LM head，实际验证路径的统计均有限。

[代码](../../src/test_mutor50.py) · [全部日志](../../logs/mutor_cpu.log) · [冻结配置](../../config/mutor_plan.json)

训练后再次以严格 SHA 加载两个 2,000 步权重。CPU FP32 在 2 条真实验证序列、64 个位置上，显式掩码普通槽与原生 H1 的最大差均为 7.6294×10⁻⁶。将训练 register 向量置零时普通槽逐位相同，辅助槽发生变化。GPU BF16 在 238 组、4 个偏移上的掩码前向与原生前向存在数值差异，ordinary argmax 变化计数 R4 为 308、R5 为 332（每臂分母 4×34,152）。部署走原生分支，未复用不同内核的掩码计算。这里验证的是可见性与部署接口，不能声称各 GPU 内核逐位一致。

R4/R5 逐更新的观察辅助标签数与预先核对的偏移/真实长度数组完全一致。R4 为 9,202,069，R5 为 9,169,493，二者共享 9,266,069 个 H1 标签。R5 的 d=1/2/3/4 批分别为 498/501/486/515。

[训练后 CPU 日志](../../logs/MuToR_trained_cpu_parity.log) · [R4 目标索引](../../data/R4_offset_contract.json) · [R5 目标索引](../../data/R5_offset_contract.json)
