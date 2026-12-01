# P14 运行分段与复核入口

以下是本轮输出生成的阶段边界。P14 文件夹内的原始输出启用独占文件创建，复核已有文件使用 `sha256sum -c SHA256SUMS`。

| 顺序 | 资源 | 执行入口及范围 |
| --- | --- | --- |
| 档案 | CPU | `src/dataset.py` 引用 P10/P11 记录与 P13 锁，生成 3,832 请求审计 |
| 预筛和抽样 | CPU | `src/parallel_cpu.sh sampling src/screen.py`、`src/sample.py`，封存 64 例 |
| 1M | compute-1 GPU3 | `src/paired_evaluation.py --gpu --arm 1m`，单点、固定及联合 |
| 5M | compute-1 GPU3 | `src/paired_evaluation.py --gpu --arm 5m`，同协议 |
| NequIP | CPU | `src/panel_post_gpu.sh`，全部同几何单点完成后执行固定及联合，最后补三案 PBE 单点 |
| 小批量 | compute-1 GPU3 | `src/benchmark_batch.py`，两势同样本原生批量和三案 PBE 单点 |
| 带隙代理 | CPU | `src/run_alignn.sh`，保存原始及安全可导出联合终态，合格状态分列 |
| 汇总 | CPU | `src/finalize.sh`，以固定样本作分页、身份核验与制品清单 |

主环境通过 `source src/environment.sh` 固定线程、解释器和阶段工作目录缓存。批量接口的四图 CPU 探查保留两版日志。第一版测试误把应力 shape 写为 (4,3) 而触发测试断言，实际为 (4,3,3)，第二版复核两势均使用三阶张量，正式 GPU 合同未改。

[CPU 原生形状复核](native_batch_cpu_interface_v2.log) · [正式模型和源锁](formal_source_lock.sha256) · [抽样锁](panel_lock.sha256)

原生批量入口的前两次预检都在加载检查点前记录了 4 MiB 且无计算任务，旧零占用保护拒绝继续。退出快照显示 0 MiB。第三次把板卡检查提前到导入 MatterSim / PyG 之前，入口 `src/benchmark_bootstrap.py` 直接调用原冻结的 E/F/S、外部参考和批次函数。零占用、UUID、进程守卫和数值阈值保持。保留两次拒绝的完整日志。初始 4 MiB 的具体来源尚未核实。
