# Causal Contract

5 项 CPU 测试通过。固定相同外部 z 和 c、修改未来词后，较早位置 logits 在 8e-5 absolute / 1e-5 relative 容差内一致；用原 KV cache 与逐前缀 logits 核对。零 z 与 bypass 精确相同，hook 退出后不留状态。GPU 同样比较了因果性、KV、零 z 和换条件敏感性。

应区分 posterior 的训练信号和部署历史。训练 q 看完整已知序列，这是 ELBO 的允许输入。正式 A3 固定用 `prior_draw` 分支，读取 manifest 的 e 与晶系即可生成 z，未调用 posterior；`aligned_prior` 与 `posterior_draw` 是另列的验证结构生成诊断，只用 40 条验证标签，不并入正式请求。
