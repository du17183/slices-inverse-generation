# P115 权重、推理与端点身份

| 训练 seed | 原 MLE 权重 | SHA256 | 步数 |
| --- | --- | --- | --- |
| 9301 | [step_2000.pt](@PROJECT_ROOT@/experiments/P93_pra_k2_synergy_validation/runs/9301/training/MLE/step_2000.pt) | `f3714a035ae043cdc678cd1d0579df5e3428f235eb08acc64dcdc170bb14d191` | 2000 |
| 9302 | [step_2000.pt](@PROJECT_ROOT@/experiments/P93_pra_k2_synergy_validation/runs/9302/training/MLE/step_2000.pt) | `1b95d126190f9a5f8b417def2bcb6c4367aaffbaaef0caf708b0fee2bd4ab5aa` | 2000 |
| 9303 | [step_2000.pt](@PROJECT_ROOT@/experiments/P93_pra_k2_synergy_validation/runs/9303/training/MLE/step_2000.pt) | `3cadb0e96d8c769139e777bc3e955784bce8b60dfb31bcf50eaa6ccbe33d877c` | 2000 |

已重算三权重及全部源锁 SHA。P113 的 D20000、初始化和参考条件沿用原训练。共享条件包括相同 183 词表、415 限制、宽度 20、T=.9/top-k50/top-p=.9 和 FP32（TF32 关闭）。本轮 C0 用 B2 逐位置取原词表，经过相同提示验证才解除后续 mask。随机数流继承原 request_id 和原 rng，按实际 PCG64DXSM 复算 415 个 uniform 的 SHA。P114 权重证据与原 P113 配套原件只读保存。历史 CIF 路径按请求与 SHA 索引。

[B2 源码](../src/generate115.py) · [CPU 静态行等价](../manifests/cpu_gate.json) · [权重锁](../manifests/experiment_lock.json) · [正式请求](../manifests/test_requests.json)。
