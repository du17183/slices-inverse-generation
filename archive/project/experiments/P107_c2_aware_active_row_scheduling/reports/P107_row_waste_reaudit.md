# P107-A · 原始批次行步与时间

【已直接核查】逐一核验 P104 封存的六个正式生成单元、90 个 block JSON 和逐请求端点。每批 20 行、415 Decode position。原循环先做模型前向，再读取采出的 token。历史首次 EOS 为零基索引 e，计入发出 EOS 的那次前向，有效行步为 e+1。未发 EOS 用固定窗口 415。全部请求都进入分母。

| 项目 | P106 | P107 直接复核 |
|---|---:|---:|
| 批次/请求 | 90 / 1,800 | 90 / 1,800 |
| Decode 批级前向 | 37,350 | 37,350 |
| 实际 Decode 行步 | 747,000 | 747,000 |
| 活跃行步 | 375,824 | 375,824 |
| 结束后行步 | 371,176 | 371,176 |
| 结束后/全部 | 49.69% | 49.6889% |
| 活跃/全部 | 50.31% | 50.3111% |
| 只在整批最后一个请求结束后截断的行步上界 | 33,320 | 33,320（4.46%） |
| 可节省纯 CUDA kernel 秒 | 未知 | NOT AVAILABLE |

1,777 个正常 EOS，23 个用尽 415 Token 窗口，真正墙钟 TIMEOUT、运行异常、强制 EOS 空支持各为 0。39 个正常读出的原生图拒绝发生在后处理，无法用于前面提前退出。P96 另有参数化结构族 160、数值失败 19、几何拒绝 1、单一合格 CIF 1,558。明确区分前端和后端终止。

| 历史观测 | 值 | 可识别范围 |
|---|---:|---|
| GPU events 合计 | 237.559 s | 90 个 CUDA stream 区间，含等待和 CPU 同步间隙 |
| 内部批墙钟 | 237.103 s | 原 cached decode 函数 |
| 批持用段合计 | 237.959 s | CUDA event/打包等，未含全部程序冷启动 |
| mask CPU / 状态更新 CPU | 10.785 / 1.249 s | CPU 子计时 |
| 分支条件 prefill | 90 批 / 1,800 行 | 原 KVDecoder 首次调用另做 position 0 条件融合，时间未单列 |
| Sampling、KV 更新或搬运的独立时间 | NOT AVAILABLE | 原测量未分解 |
| per-request 起止、每步绝对钟、KV 分配/释放时间 | NOT AVAILABLE | 只能根据记录恢复逻辑步、行数和批末缓存 |
| P96 / ALIGNN / P0 / 共同库后处理 | 616.33 / 617.16 / 617.94 / 628.53 s | 历史并行任务墙钟相互重叠，时间不能相加 |

吞吐估计需要实测 batch shape、buffer copy、CUDA kernel、采样和 CPU 开销。行步统计没有说明已结束行贡献多少实际 GPU 秒。

[批次时间线](P107_historical_batch_timeline.csv) · [所有恢复的逻辑迭代](../logs/historical_iteration_recovered.csv) · [逐请求生命周期](../logs/historical_request_lifecycle.csv) · [旧输入哈希](../manifests/historical_input_hashes.csv)
