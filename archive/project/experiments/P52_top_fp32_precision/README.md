# P52 TOP-FP32 精度配对验证

2026 年 11 月 25 日。项目为 SLICES/MatterGPT 条件生成，训练 Seed 42、43、44。每个 Seed 的两个 TOP 精度臂均从相同冻结条件骨干和同 Seed 排序头初始化出发。干预只涉及 W=4096 目标的存储、补齐和传输类型。主估计为 FP32−FP16。

**最终判定 C · STOP。** 六次正式训练和 18,000 条请求全部完成。FP32 恢复标签区分度，首现排序对准确率平均增加 0.51 pp，低于预注册的 1 pp 门槛。三个 Seed 的 C2 合理唯一结构均减少。累计 1.43496 GPU·h。两条 CPU 重构外部超时按原规则留在分母。极端形成能代理留在主分析，另附配对敏感性结果。

## 交付文件

|环节|报告与证据|
|---|---|
|数值|[实现](reports/P52_precision_implementation.md) · [正确性](reports/P52_precision_correctness.md) · [训练目标](data/targets_A_train.npz) · [验证目标](data/targets_A_val.npz)|
|冻结|[任务原文](data/protocol.md) · [预注册](reports/P52_preregistered_analysis.md) · [配置与来源锁](data/frozen_inputs.json) · [后端身份](data/environment_identity.json) · [训练设计](reports/P52_training_design.md)|
|训练与验证|[训练结果](reports/P52_training_results.md) · [排序](reports/P52_ranking_learning_analysis.md) · [NTP](reports/P52_next_token_analysis.md) · [逐 Seed 汇总](data/ranking_analysis.json)|
|生成|[统一评价](reports/P52_generation_results.md) · [多样性与新颖性](reports/P52_diversity_novelty_analysis.md) · [形成能代理](reports/P52_property_control_analysis.md) · [训练和推理开销](reports/P52_compute_efficiency.md)|
|判定|[最终结论](reports/P52_decision.md) · [下一阶段](reports/P52_next_research_plan.md) · [统一 CSV](reports/P52_experiment_summary.csv)|
|审计|[GPU 账本](data/gpu_ledger.jsonl) · [GPU 启动状态](logs/gpu_preflight.log) · [SHA256](SHA256SUMS)|

三个请求面板重用 P50 的 50 个 held-out 条件组，使用独立的新 Sampling RNG 和 ID，未重用生成结果。对同一 Seed 的方法共用完整 500 请求，C0/C2 分开。总样本数、实际完成和阻塞记录见输出汇总。W3 每个面板使用同一个冻结参考权重。三 Seed 推断在报告中与 50 组请求的区间分列。

逐步日志、权重和验证 JSON 按 runs/train/Seed/Arm 存档。runs/generation/Seed/Arm/Decode 保存 RNG 对齐的 raw Token、逐请求状态、CIF、匹配边与几何指纹。形成能为冻结 NequIP 代理。重构使用相同 24 CPU workers、经 SHA 核验的编译模型和 SLICES 后端，无新增 DFT。实验在 compute-2 原 GPU0、5 共享执行，实际占用计两卡累计，其他用户进程未被终止。

## 本地复查

从本目录执行 `sha256sum --quiet -c SHA256SUMS`。compute-2 的 CPU 复算入口为 `bash src/finalize52.sh`，读取已存训练、采样和评价产物并更新 P52 的派生统计与报告。GPU 子进程入口和阶段命令保存在 `src/gpu52.py` 和 `src/formal52.sh`。
