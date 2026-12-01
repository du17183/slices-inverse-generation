# 按分组的新请求与物理资源

32 工程、64 开发、正式 500 目标且低限 300，各自 SHA 派生 ID 与随机源。初始 C2 统一，目标 −1.0 eV/atom，batch20，随机 Token 20%（按冻结 P60 B3 策略确定实际可写槽数），16 步，同条件 P60。无需 B6 模式才可采用 B3；P60 的共同 matched-control 可用性原本排除少量行，新实验只在这个外在条件上去耦，保留未知初始失败。C0 固定 32 条全部保存。

compute-2 的物理 GPU0/5 可共享，实际选择余量较大的物理 GPU0，CUDA 逻辑索引 0。固定 20 个 CPU worker，P60 的 CPU 势、matcher 阈值、物性参考。阶段日志给前后进程，保留控制台故障。A0 只重复独立 C2，角标、属性与晶系条件全一致。各臂都同时评估固定数量队列和前瞻的预算 admission 版本；两者不可混计。

[GPU 入口](../configs/gpu_stage.sh) · [请求表](../manifests/) · [协议](P61C_preregistered_analysis.md)
