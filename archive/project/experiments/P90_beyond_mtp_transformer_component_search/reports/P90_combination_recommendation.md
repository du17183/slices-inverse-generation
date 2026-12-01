# 组合与复验放行

| A | B | A 对 MLE | B 对 MLE | AB | 交互 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| QKNorm | SwitchMoE | -0.33 [-2.13, +1.54] | -0.33 [-2.44, +1.89] | — | — | NOT RUN |
| TalkingHeads | SwitchMoE | -11.67 [-14.64, -8.63] | -0.33 [-2.44, +1.89] | — | — | NOT RUN |
| CoPE | FineSharedMoE | +1.67 [-1.41, +4.93] | -0.67 [-4.63, +3.04] | — | — | NOT RUN |
| SwitchMoE | CausalMoD | -0.33 [-2.44, +1.89] | -4.67 [-7.29, -1.96] | — | — | NOT RUN |
| NormFormer | CausalMoD | +0.67 [-2.76, +3.90] | -4.67 [-7.29, -1.96] | — | — | NOT RUN |
| QKNorm | FixedCoverage | -0.33 [-2.13, +1.54] | — | — | — | NOT RUN |
| FineSharedMoE | FixedCoverage | -0.67 [-4.63, +3.04] | — | — | — | NOT RUN |

第二阶段待独立授权。只在单组件先验证达标后冻结 9011/9012/9013、500 请求/Seed/臂。完整2×2保持 C2、评价器及数据不变。用配对批估计交互 I=YAB−YA−YB+Y0，同时报告 Seed 级区间及成本。FixedCoverage 的 P89 单独运行。
