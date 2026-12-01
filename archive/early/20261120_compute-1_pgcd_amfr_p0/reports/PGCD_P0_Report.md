# PGCD P0｜前缀安全通过，正式生成 BLOCKED

**CPU 安全检查通过。** B1–B5 每臂回放 1,906 条训练、477 条验证序列，分别检查 272,317 和 69,783 个词元，误剪均为 0。检查口径覆盖这 2,383 条仓库 mini 划分中可分词且不超 415 的原生严格合法字符串。完整 Alex-20 权重级泛化仍无证据。 [每条回放](../pgcd/results/prefix_rows.jsonl) · [分臂和分晶系汇总](../pgcd/results/prefix_gate.json)

## 算法和阶段

- 节点加入时创建并查集。边 u→v 的整数像移 t 使并查集位移为 p(v)−p(u)=t。若端点同根，则闭环像移 c=p(u)+t−p(v)。用有理数行消元维护 C 的秩。与独立森林广搜在 12,636 个真实边前缀交叉核对并检查边反向与顺序扰动。另检验 34,534 个随机必要边预算下界。
- B1 是 Strategy 4 语法。B2 在结束时要求节点覆盖。B3 屏蔽同一物理边的重复及反向重复。B4 在训练支持允许时要求身份范围内的最小周期秩。B5 检查剩余 token 可以完成的边数是否仍够覆盖、增秩以及可选的连通要求。硬剪枝只引用必要条件。增量计算实现见源码。
- 2,383 条原生合法数据都为秩 3；其中 train_data.csv 第 280 行的正交晶系字符串含两个连通分量，因此**全局强制连通关闭**。B5 的连通项仅在独立确认所有目标类型都需要连接时启用。该样本表明不能把新“连通”门悄悄等同官方门。观测分布也不能支持对所有材料种类永久排除低秩。
- 5 项 CPU 测试通过，包含 B0 关闭掩码与真实原生采样函数的等价（桩 logits 和 CPU RNG）、空允许集合标失败、周期有向边、低维开关、不同像边不合并。首次单测暴露上游同名 slices.py 模块遮蔽，改为先加载已冻结的 slices 包，保留首次栈。 [最终单测](../pgcd/logs/cpu_sampling_tests.log) · [首次错误](../pgcd/logs/cpu_sampling_tests_import_shadowing.log) · [状态](../pgcd/src/prefix_graph_state.py) · [采样](../pgcd/src/constrained_decoder.py)

## 历史诊断参照

以下来自已冻结的本地小型训练权重历史 1,000 条原始输出。本轮把第一个 PAD 之前的原始片段重新按严格语法检查。历史重建沿用旧 CPU 默认 OAM-S 弛豫与 OAM-L 单点，与本轮 AMFR CUDA OAM-L 不混用。

| 指标 | 计数 / 1,000 |
| --- | ---: |
| 严格语法可解析 | 821 |
| 未修复严格周期图 | 133 |
| 按原生修复路径图检查通过 | 376 |
| 有至少一条重复物理边 | 667 |
| 节点全部覆盖 | 384 |
| 商图一个连通分量 | 384 |
| 精确周期秩 3 / 秩 2（语法可解析） | 804 / 17 |
| 历史 Stage 1 与 Stage 2 返回记录 | 373 / 373 |
| 历史最终 NequIP 返回 | 373 |
| 历史原生优化器明确收敛 | 339 |

重复率全请求 66.7%，语法可解析条件下 667/821（81.2%）。376 个原生图门通过的历史请求中另有三个在拓扑嵌入失败。返回最终结构的 373 条中 34 条优化器未收敛。没有从历史三阶段返回记录外推物理稳定性。 [历史原始逐条审计](../pgcd/results/historical_raw_metrics.jsonl) · [历史冻结解码结论](../../../slices_baseline_diagnostic_20261120/reports/P3_decode_diagnostics.md)

## 正式运行阻塞

本地检索范围为 dxl 项目与实验目录、已有 HF 缓存、/home 上有限深度及历史归档，检索 pytorch_model.pt、eform_bandgap.pt、MatterGPT、MatterGPT_dataset.zip 和当前 upstream 的 .pt/.ckpt/.pth/.zip 文件。找到与源码兼容的**本地诊断训练**权重和词表，未核实为作者发布。作者公开权重为 132 词、397 窗口、12 层、768 维，与锁定 v4.0.2 的 183 词、415 窗口、8 层、256 维及七类晶系输入不同。官方 v4.0.2 API 的资产仅 SLICES wheel 和 tarball，另有自动生成的源码下载；发布页没有匹配的 MatterGPT 二进制。未下载其他架构大权重。 [本地与远程身份](../audit/checkpoint_manifest.json) · [发布资产](../audit/github_v402_assets_raw.json) · [作者发布配置](https://huggingface.co/xiaohang07/MatterGPT/blob/main/config.json) · [SLICES v4.0.2](https://github.com/xiaohang007/SLICES/releases/tag/v4.0.2)

GPU3 未初始化。新五 seed 的 B0、B1、B5 均为 0 条实际运行，计划各 5,000 条，故无重建收益、置信区间、配对多样性、单位 GPU·h 合格率或正式 GO 证据。B4 对历史秩 2 的 17 个候选可能拦截，但实测 B4 对 B3 的产率增益未知。许可的下一道门是同版权重、配置、词表和 strict-load，再先跑少量 B0/B1/B5 工程样本。 [计划和五 seed](../pgcd/configs/protocol.json) · [GPU 入口](../pgcd/configs/run_gpu3.sh) · [逐请求结构评测](../pgcd/src/evaluate_generate.py)
