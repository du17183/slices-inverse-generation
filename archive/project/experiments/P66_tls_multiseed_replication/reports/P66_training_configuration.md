# 训练设置

【已直接核查】P17 M1 MatterGPT Backbone、固定 tokenizer 和条件接口，基于 P62 的 MLE 复验。2000 更新、16 晶体组×2 槽、无累积、BF16 AMP、FP32 权重、AdamW fused，lr=0.0001，β=(.9,.95)，矩阵权重衰减 .1，梯度裁剪 1。保存 Step0、250、500、1000、1500 与 2000。正式生成固定 Step2000。各臂逐张量比较初始化权重。

[运行入口](../src/gpu66.py) · [预算与请求锁](../manifests/benchmark_budget_decision.json) · [P62 预算](../../P62_serialization_marginal_likelihood/reports/P62_training_configuration.md)
