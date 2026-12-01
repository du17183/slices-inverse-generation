# 条件训练配置｜CPU 门 STOP

如获准入，Seed301 的五个 MLE 臂共用 P17 M1 初始化、同一训练组和双计算槽，16 组/批，AdamW fused，lr 1e−4，β=(.9,.95)，矩阵衰减 .1，梯度裁剪 1，BF16 AMP/FP32 权重。计划 2,000 更新，固定 Step2000 做生成。先保存 0/250/500/1000/1500/2000。训练只可读冻结的 Train groups。Seed301 的本地历史配置和目录搜查无可见碰撞。CPU 门 STOP，因此未生成训练 batch 或权重。P66 初始化 SHA 已复核。

[冻结方案](P67_preregistered_analysis.md) · [历史 Seed 搜索](../source_audit/seed301_scan.txt) · [初始化和输入](../manifests/input_lock.json)
