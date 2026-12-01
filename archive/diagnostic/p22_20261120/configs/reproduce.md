# P2.2 复现

在 compute-2 的同父目录建新的独立运行目录，复制本次的配置和源码，建立 `results/p22` 与 `logs`。配置锁定使用同一 SLICES commit、p16 只读工作副本、既有 CPU Python 依赖、离线 OAM-S/L 权重。核对 `configs/protocol.sha256`、`configs/input.sha256`，源码/环境路径见 `configs/env.sh`。

依序执行 `bash configs/run.sh audit_candidates`、`certify`、`competition_run pilot`，由 `C_gate.json` 验证是否允许 `competition_run scale`。随后 `score_endpoints`、`analyze`、`verify`、`conflict_cores`。各入口使用相同 launcher。补充敏感性先核对 `eval_matched_sensitivity.sha256`，执行 `budget_sensitivity`。新增见证由 `verify --post-c` 复核。重跑各项只在新目录进行。CIF 或文件写头可能不同，身份比较以锁定输入 SHA、图证书、数值公差为准。时间耗尽有独立状态。

A 第一次运行的原始候选和原生比对通过。同一层的逐中心统计错误引用了候选 CSV 列位置，已按列名修复。错误汇总留在 `results/p22/A_attempt01`，修复时重新生成的候选 CSV 字节散列与初版完全一致，保存同一份原始明细。正式结果使用修复后汇总。C 主程序的后续实际调用检查通过可选的每轮更小预算参数完成，默认参数路径仍为每轮 40 次。历史固定结果和模型未改。

`feasibility_status_post_C.csv` 的状态和见证路径包含 C 后的新增见证。表中此前的求解停止和最后有效臂统计继承 B，新增端点的优化日志通过其见证 arm 在消融表查到。完整 SHA 清单包含原始结果、复验、日志、源码与报告。不包括可重建的 runtime 缓存。
