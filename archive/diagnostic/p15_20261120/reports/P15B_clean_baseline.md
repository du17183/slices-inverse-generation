# P1.5-B｜PASS，结构划分与干净基线均完成

【直接核查】2,383 个 CIF 无完全相同文本。按约化组成得 43 个需比较的结构对，StructureMatcher 确认 4 对近似结构等价。包括父实验跨 train/val 的 CIF 1806 和 1999。12/12 站点反序回归与原胞化回归通过。三条同标签 (0,0) 的原先歧义行可借约化组成唯一对应。其余记录的关联键是双属性值在 8 位小数下的唯一键。

等价连通分量各保留最小原 CIF 索引代表。2,379 个代表按固定哈希分成 1,903 train、238 validation、238 test，匹配边跨划分为 0。匹配结果受 ltol 0.2、stol 0.3、angle_tol 5 及元素比较器定义限制。53 个代表有冻结的训练优先分配，用于确保 train 词表覆盖本次词符语义，其余按固定哈希分配。测试结构及损失此前没有用于训练或选优。数据属于仓库附带的小规模诊断基线。

[新数据划分](../configs/split_manifest_v2.json) · [划分 SHA256](../configs/split_SHA256SUMS) · [训练入口](../src/experimental/train_clean_cpu.py)。

【直接核查】首轮的训练启动申请在 SSH 握手处中断。首轮阻塞证据为 `logs/B_clean_train.log`，复查为 `logs/host_reconnect_003.log` 至 `logs/host_reconnect_005.log`。已实现 CPU 入口和完整验证。正式计划保持原架构、AdamW/原调度、PAD CE、batch36、20 轮上限及种子42。在 CPU 使用 BF16 autocast 与 FP32 主参数，不能把数值差异只归因于划分。最终训练词表 183；修正了未训练草稿中原生 Tokenizer 会去掉的末尾空词符，三个 CSV 的样本身份与分组未变。

## 批准 GPU 资源例外后的实际训练

CPU 试运行稳定约 13 秒／批。在用户批准后仅停止本项目 CPU 训练，保留部分迭代和真实退出状态。compute-2 GPU0 使用原生 CUDA AMP 完成 20 轮，按验证 CE 选取 checkpoint，再对独立测试集求一次 CE。训练循环实测 97.05 秒，含启动和测试约 104.27 秒。

| 指标 | 结果 |
|---|---:|
| 最佳验证轮 | 16 |
| 对应训练 CE | 0.32322 |
| 最佳验证 CE | 0.39153 |
| 独立测试 CE（238 条） | 0.35247 |
| 末轮 train / val CE | 0.27115 / 0.39964 |

[真实模型](../results/p15/clean_baseline_gpu/clean.pt) · [损失与设备](../results/p15/clean_baseline_gpu/summary.json) · [训练日志](../results/p15/clean_baseline_gpu/train.log) · [权重 SHA](../logs/GPU_clean_weights.sha256)。
