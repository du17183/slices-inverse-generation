# P38 最终判断

**GO_FOR_P39_PILOT。** 冻结的 C2 在历史配对请求中增加合理与唯一结构数量，同时收窄了合理端点间几何分布。真实合法动作干预给出有限条件下的因果对比，不能把整个 C2–C0 多样性差额归给某个 Token 或生成阶段。P39 在本轮未运行。

- 概率空间分析复现 600 个历史请求的 249,000 个采样 ID，覆盖 111,281 个首 EOS 前含终止的真实位置。模型原概率、Mask 后和 top-k/p 最终分布单列。
- 冻结结构距离 C0 0.4512、C2 0.3508。辅助角度距离 C0 0.3240、C2 0.2185。四段去混杂关联 BH q 最小 0.7703，不足以认定丢失起点。
- 受控干预 442 分支、90 个独立前缀，共 336 个合理终点。达到预设联合门的事件为 EOS。同字符串读出、成功端点匹配、失败路径和独立重抽均归档。
- GPU3 固定权重推理和回放合计 2.70 分钟（0.04498 GPU·h）。第一次回放的 import 故障发生在 CUDA 之前，另外保留 5.06 秒的外层占用计时。CPU 重构 worker 导入碰撞经恢复冻结包路径解决，GPU 样本没有重跑。模型权重未训练。

[历史审计](P38_historical_data_audit.md) · [局部概率](P38_probability_space_analysis.md) · [四段关系](P38_generation_stage_attribution.md) · [反事实](P38_counterfactual_intervention.md) · [候选判定](P38_adaptive_sampling_proposal.md)
