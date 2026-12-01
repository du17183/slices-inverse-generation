# 训练曝光

同一训练 Seed 的四臂共享只读批序。A0、A2、A3 每晶体重复两个相同视图。A1 按 P62 原法每晶体提供一个原序和一个等价随机顺序。每个更新断言监督 Token，训练结束核对总晶体曝光和填充/有效 Token。每臂只优化共同 Token 分母上的 MLE。预处理和 GPU 时间按不同项目记录。

[Seed 和批锁](P66_seed_manifest.md) · [计算成本](P66_compute_efficiency.md)
