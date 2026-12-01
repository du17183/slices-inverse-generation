# P2.1 复现实验

使用 compute-2、固定 SLICES 上游 commit、既有 ALM CPU Python 和已有的 p16 只读运行副本。配置中关闭 CUDA，指定书面锁定的本地 CPU OAM-S/L 模型。依次核对 `protocol.sha256`、`input.sha256`、`ablation_contract.sha256`、`variable_metric_contract.sha256`。不要在现有结果树内重新运行，另建同层目录并复制配置、源码，在新目录建立 `logs/` 与 `results/p21/`。

在 compute-2 根目录依次运行 `bash configs/run.sh A`、`pilot`、`scale`、`variable_matched`、`mlip`、`mlip_matched`、`D` 并分别保存日志。D 有独立的先验几何门。然后 `source configs/env.sh`，用 `"$PY" -B src/analyze_results.py` 和 `"$PY" -B src/verify_and_recover_changes.py` 汇总复核。有界同构搜索可能有时间抖动，时间未判定作为独立状态。正式比较使用 `variable_matched`。顺手保留的第一次可变胞探索 `variable_*` 不参与主对照，只有本轮实测 12 个额外端点的台账中包括它们。

## 执行记录

- A 首次因 SymPy HNF 整数日志序列化中止，转成整数再写，归档保留失败日志。Pilot 首次在原生函数调用前，因 JSON 列表无法按矩阵索引失败。修复归档类型还原后，重用同一组 seed 与固定判据，没有新增评价数据供选样。
- 首次 MLIP 与 D 的 Python 阶段完整写出 CSV、JSON 和结构。补充匹配可变胞分支时同步编辑了共用启动脚本，两个外层 bash 进程在脚尾读到了不完整命令，退出码 2 已保留。后验核对完整的 542 条原始 MLIP 记录、补充对称性配对 24 条、全部 36 个 D 起止端点和 34 条通过记录。未重做相应科学计算。当前启动脚本通过 shell 语法检查。
- 原始档案输入有路径和 SHA。P2.1 文件清单覆盖协议、报告、实测产物、日志和源码，临时 runtime 缓存另放。
