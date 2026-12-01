# FlowLLM 和 FlowMM 最小复现记录

| 组件 | 分级 | 实际执行 |
|---|---|---|
| FlowLLM 端到端 | **BLOCKED** | 未取得 LLaMA-2 的作者微调 checkpoint 和完整对应 RFM 权重，未生成文本或晶体 |
| FlowLLM 训练与配对 | **CODE VERIFIED** | 源码模板、训练脚本、先验数据字段和 FlowMM 训练 objective 明确。作者验证 CSV 的 LFS 指针含内容 SHA、声明大小 18,275,740 字节。读取其实际 LFS CSV 前 32 KiB 确认含 `cif_initial`、`cif`、组成、形成能、带隙 |
| FlowMM 官方数学 | **CODE VERIFIED** | 在 compute-2 CPU 运行冻结函数体 `FlatTorus01.logmap/expmap`、投影积分器和一组周期跨界样例。最大误差 2.78e−17；包级初始化需额外 `igl`，只计算这些原始数学定义 |
| FlowMM 作者模型 | **BLOCKED** | 缺可核验作者权重。训练 loss 和 sampling ODE 源码已审计，未执行作者模型 forward、loss 或 CIF 性能样本 |

官方 `mp20_llama.yaml` 中 `root_path` 是 `data/mp_20_llama`，而仓库路径为 `data/mp20_llama`。未修改作者配置。作者验证样本仅视为数据格式证据，无完整队列运行。两阶段的“公开实现”与“可用预训练组合”将继续独立列。

[原论文](https://arxiv.org/html/2410.23405v1) · [流模块数值证据](../data_audit/official_math.json) · [作者数据访问记录](../logs/public_dataset_small_access.log) · [LFS 文件响应](../logs/flowllm_lfs_data_http.txt)
