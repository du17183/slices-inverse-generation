# P6 原生 CPU 剖析

【已直接核查】在 compute-1 的固定 SLICES v4.0.2 源码和 SciPy 1.15.3 下，独立重跑 AMFR P0 冻结的 500 个输入。100 个来自训练划分，400 个来自验证划分。原先按原子数、元素数、晶系、边密度和配位覆盖分层，包含 1–20 原子、1–6 元素和七个晶系。历史优化迭代和本轮变量维数分别留档。范围集中在单分量、满秩 MP-20 网，不外推到大胞、低维或新模型生成的病态图。[样本、种子和哈希](../profiling/input_manifest.json) · [冻结协议](../configs/protocol.json) · [资源与软件](../audit/environment.json)

500 个都计入分母。498 个返回至 Stage 2 交接，其中 495 个进入优化器、3 个因无余循环直接沿用 Stage 1。`mp-1104659` 和 `mp-23456` 在构造晶格度量时失败，旧记录中也失败。495 个优化器记录中，492 个 `warnflag=0`、1 个函数预算超限、2 个异常线搜索。优化器返回、Stage 2 结构存在和几何合格分别记录。[原生逐条记录](../profiling/baseline_raw.jsonl) · [P0 原报告](../../20261120_compute-1_pgcd_amfr_p0/reports/AMFR_P0_Report.md)

| 量 | n | P50 | P95 |
|---|---:|---:|---:|
| 重心初始构造与拓扑，扣除目标生成 | 498 | 40.8 ms | 156.5 ms |
| 超胞邻接构建 | 498 | 73.9 ms | 192.3 ms |
| GFN-FF helper，含载入与参数调用 | 498 | 0.794 s | 4.455 s |
| GFN-FF 后的原胞键角匹配与目标构造 | 498 | 16.9 ms | 56.8 ms |
| Stage 1 含目标 | 498 | 0.939 s | 4.862 s |
| Stage 2 至 Stage 3 交接 | 498 | 0.234 s | 4.659 s |
| L-BFGS-B | 495 | 0.235 s | 4.726 s |
| 单次 Objective 均值（结构内均值，再按结构统计） | 495 | 239 μs | 829 μs |
| 单次 Gradient 均值（含数值差分） | 495 | 6.64 ms | 48.26 ms |
| 目标请求 nfev | 495 | 980 | 6,733 |
| 梯度请求 njev | 495 | 31 | 143 |
| 接受的优化步 nit | 495 | 27 | 129 |
| 安排的变量数 | 495 | 27 | 60 |
| Stage 1+2 | 498 | 1.346 s | 8.376 s |

表中子项目嵌套，不能直接加总中位数。以 498 条成功交接的逐例 Stage 1+2 时间之和 1,215.81 s 为分母，GFN-FF helper **50.28%**，整个目标子段 **54.64%**，L-BFGS-B **43.10%**，整个 Stage 2 **43.15%**。因此 GFN-FF 是全段最大的单项，L-BFGS-B 是 Stage 2 的主要瓶颈。[表和汇总](../profiling/profiling_summary.json) · [阶段细表](../profiling/stage_breakdown.csv)

## 数值梯度及内部热点

【已直接核查】以独立 Python 目标计数记录了 `896393` 次执行，495/495 与 SciPy nfev 一致。22,009 个梯度刷新事件独立记录并与 SciPy njev 一致。此样本的变量界非定值，22,009/22,009 个事件都观察到每个实际坐标一次目标执行。874,384 次差分目标执行，加 22,009 次被复用的基准值，恰好为总数。统计上额外差分目标执行占优化器总时间 **94.80%**，包含差分控制的梯度刷新占 **97.63%**。该身份是本次观察，依赖当前 SciPy 路径与变量界。[独立目标计数](../profiling/objective_calls.csv) · [逐梯度事件](../profiling/gradient_calls.csv)

从同一批 48 中取 12 个尺寸代表，在独立微测中分别计时和使用 cProfile / 行 tracing。行跟踪本身影响绝对值，按行组归因中内积键角循环约 47.5%、未覆盖排斥循环约 23.1%、生成树路径重复约 16.0%、度量展开约 8.9%、完整距离矩阵约 2.4%、Gram 等矩阵乘法约 1.2%。cProfile 同样定位 `func` 和 `get_coordinates` 为热点，给出的计时份额因跟踪方式而不同。索引向量化的单次求值中位 30.2 μs，原生 245.0 μs。tracemalloc 瞬态峰值中位从 30.2 kB 降至 9.0 kB，度量覆盖跟踪得到的分配，进程 RSS 另计。[微测](../profiling/microbench_calls.csv) · [cProfile](../profiling/native_objective_cprofile.txt) · [逐行日志](../profiling/python_line_trace.csv)

## 邻居截断与资源

【已直接核查】500 个超胞逐列核对了原生 19 邻居上限。19/500 个输入发生截断，未经截断的超胞代表共有 137,623，238 个代表超限，删除 368 条邻居入射，最大实测度为 24。最大商图度 0–7、8–12、13–19、≥20 层的分母分别 143、201、137、19，截断分别 0、0、0、19。所有臂沿用相同 NBF，计时收益没有使用更多截断。[分层和受影响 ID](../profiling/profiling_summary.json) · [源码](../audit/source_audit.md)

500 个案例以 6 个单线程进程运行，墙钟 208.39 s，累计各案例 CPU 1,216.42 s。每用例独立 worker 的包含导入常驻部分的进程峰值 RSS 中位 219.7 MiB、P95 236.7 MiB、最大 250.7 MiB。原生测量和额外 Python tracing 分开运行。没有加载 Stage 3 势或访问 GPU。[进程台账](../profiling/baseline_receipt.json) · [逐结构资源及失败](../profiling/baseline.csv)

