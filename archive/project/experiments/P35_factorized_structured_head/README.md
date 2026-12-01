# P35 因子化结构化输出头

**STOP。** 在三个形成能 M1 Checkpoint 上，Pointer 头的 U、V 准确率均低于普通端点分类。H3 的完整边 Top‑1 为 15.45%，原始 H0 为 28.67%，近等参数 H4 为 28.44%。三个模型共享同一合法策略，比较基于真实前缀。周期标签护栏通过。根据 CPU 门禁，GPU 与自由结构生成均未执行。

## 交付与证据

| 主题 | 文件 |
| --- | --- |
| 真实语法与序列化 | [语法审计](reports/P35_slices_grammar_audit.md) · [Token 和事件](reports/P35_token_event_mapping.md) · [无损验证](reports/P35_roundtrip_serialization.md) |
| 输出头与相关工作 | [数学与参数](reports/P35_structured_head_architecture.md) · [P19 去重](reports/P35_p19_mechanism_dedup.md) · [文献审计](reports/P35_novelty_audit.md) |
| 配对证据 | [冻结主干对照](reports/P35_frozen_head_probe.md) · [端点结果](reports/P35_endpoint_prediction_analysis.md) · [周期标签](reports/P35_periodic_label_analysis.md) · [消融与因果性](reports/P35_p19_ablation_and_causality.md) |
| 推断结果 | [逐种子统计](reports/P35_experiment_summary.csv) · [配对区间](data/paired_contrasts.csv) · [机器门禁](data/decision.json) · [最终判定](reports/P35_decision.md) |
| 后续阶段状态 | [GPU Pilot](reports/P35_gpu_pilot.md) · [C0/C2 生成](reports/P35_C0_C2_generation_results.md) |

已落盘 2,085 条带逐词前缀的回放、三套 FP32 隐藏状态和声明位置缓存、18 套逐事件概率档案与混淆矩阵。每个臂含参数、200 步或零更新训练回执、组级计数与逐事件 NPZ。输入身份和验证见 [历史输入文件 SHA](data/input_file_identities.csv) · [产物校验](data/artifact_validation.json) · [输出 SHA256](SHA256SUMS)。

## 复跑入口

在此实验目录运行下列命令。建议把整套入口复制到同级的新实验目录复跑，目录内的相对输入路径将继续指向项目历史证据。当前缓存和模型目录已有证据，捕获与训练脚本在发现同名目录时默认拒绝覆盖。

~~~bash
source src/env.sh
export CUDA_VISIBLE_DEVICES=
"$P35_PY" src/syntax35.py
"$P35_PY" src/contracts35.py
for seed in 42 43 44; do
    "$P35_PY" src/features35.py "$seed" --threads 6
    "$P35_PY" src/probe35.py "$seed" --threads 3
done
"$P35_PY" src/stats35.py
"$P35_PY" src/reports35.py
"$P35_PY" src/verify35.py
~~~

探针使用事前按 Group ID 哈希选定的 512 个训练组、全部 238 个验证组和固定 200 次更新。H0 为原权重锚点，H0-fit 另外补齐等更新对照。H1 从原生数值行初始化，H2/H3 的新投影从随机初始化起步。结论适用于当前算法与预算。两条语法脚本异常日志都保留，原因是旧 Python 版本缺少文件摘要 API，改用分块 SHA256 后完成完整回放；预测和统计只消费最终回放。
