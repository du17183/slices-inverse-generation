# 选步权重的 CUDA 算子侧写

| 方法 | 平均完整 forward ms | 学习路由投影 µs | 专家与共享 µs | 索引派发 µs | 索引合并 µs | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| MLE | 6.577 | 0.00 | 0.00 | 14.88 | 0.00 | MEASURED |
| DenseExperts | 8.015 | 19.42 | 1744.32 | 13.44 | 0.00 | MEASURED |
| DenseWide | 7.487 | 0.00 | 0.00 | 13.12 | 0.00 | MEASURED |
| SwitchMass | 9.445 | 19.87 | 923.40 | 92.29 | 30.91 | MEASURED |
| SharedResidual | 9.603 | 18.14 | 820.54 | 95.52 | 31.26 | MEASURED |
| CausalSoft | 7.639 | 20.42 | 800.35 | 13.18 | 0.00 | MEASURED |
| QKNormLate | 6.795 | 0.00 | 0.00 | 13.25 | 0.00 | MEASURED |
| TalkPostLate | 6.798 | 0.00 | 0.00 | 13.22 | 0.00 | MEASURED |

固定 B8、最多 96 个真前缀位置，FP32、TF32 关闭。侧写只含一次记录的 forward 与八次暖身后 CUDA 计时。不同层的 profiler 计数可能重叠，表中算子时间仅用于定位开销，不能求和当作总训练时间。固定路由的额外矩阵与 softmax 包含在完整前向内。

[原始 profiler](../manifests/P91_cuda_profile.json)。
