# B2 生产推理接入口

【已直接核查】项目的原有批推理由各实验的入口装配。P108 提供独立的 [scheduler_interface.py](../inference/scheduler_interface.py) 和 [配置](../inference/scheduler_config.json)。接入位置与历史批入口并行。冻结目录不承载新代码。

| 环节 | 采用的实现 |
|---|---|
| B0 | P107 的配对静态调度，最多 20 行，同批占槽直至 415 步窗口完成 |
| B1 | P107 删除完成行并搬运已写前缀的活跃行压缩。只在既有 CPU 回归中覆盖 |
| B2 | P107 的 `continuous_batching.claim/choose`。20 个物理槽，按迭代年龄与候选索引排序，完成即释放并在下一迭代补入 |
| B3 | P107 的 C2 slack/EOS 调度定义保留在档案。P108 入口的配置只接受 B0 和 B2 |
| KV | 复用 `SlotKV`、`KVDecoder` 与 `SlotRegistry`。根据请求内位置读取已写 K/V，不读取复用槽位的旧尾部 |
| 约束与抽样 | 原生 `Prefix/Masks` → temperature 0.9 → top-k 50、top-p 0.9 → P107 `draw`，EOS/C2 终态、窗口 415 和读出沿用 P107 |
| 身份 | 请求 ID 持有独立 C2 `Prefix`、位置、候选序号与 `PCG64DXSM` 均匀数带，进出缓存槽时验证归属 |

源码：[原生 benchmark](../../P107_c2_aware_active_row_scheduling/src/benchmark.py) · [B2 FIFO](../../P107_c2_aware_active_row_scheduling/src/continuous_batching.py) · [KV](../../P107_c2_aware_active_row_scheduling/src/kv_cache_compaction.py) · [请求和 RNG](../../P107_c2_aware_active_row_scheduling/src/request_state_manager.py) · [来源 SHA](../manifests/P108_historical_manifest.csv)。

## 调用与恢复

调用方在同一工作循环串行调度。使用本目录 `P108_RUNTIME="$PWD/src/runtime.sh"; export P108_RUNTIME; source "$P108_RUNTIME"` 设置只读历史接口和 CPU 环境。初始化、校验、状态恢复的最小接口如下。

```python
from inference.locked_entrypoint import load_frozen_inputs
from inference.scheduler_interface import Scheduler

model, grammar, config = load_frozen_inputs()
service = Scheduler(model, grammar, config)
service.submit_request(request)
service.schedule_iteration()
receipt = service.collect_metrics()
snapshot_sha = service.checkpoint(snapshot_path)
restored = Scheduler.restore(snapshot_path, snapshot_sha, model, grammar, config)
```

`request` 必须提供 P107 请求身份字段，示例见冻结的 [请求清单](../../P107_c2_aware_active_row_scheduling/manifests/requests.json)。采用当前 P107 的形成能模型和晶系条件。B0 用独立配置副本只改 `service.scheduler`。原始 B0-native 的共享批 RNG 仍属于旧合同，配对 B0 与 B2 才使用同一私有随机流。

checkpoint 在迭代边界冻结模型/词表/C2 身份、队列、终态、位置、当前每层 K/V 已写部分。快照原子替换，恢复时先校验提交的 SHA，再读取张量并从已采样 Token 重放解析状态。RNG 由身份及绝对 Token 下标重建。异常向上抛出前保留失败终态。调度 API 由调用方串行调用，断点文件和 SHA 由调用方持久记录。原生与连续调度均保持配对的终端合同。

【限制】新入口仅完成 CPU 验收，真实权重做 strict CPU load，forward 为 0。生产进程的并发入口、真实 GPU 内核、设备间恢复和长期在线负载均未实测。B0 终态槽位仍保留到 cohort 尾，这是回退路径的原有合同。
