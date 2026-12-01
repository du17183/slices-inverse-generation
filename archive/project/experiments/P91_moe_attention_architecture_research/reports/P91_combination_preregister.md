# 组合准入与后续复验

| A | B | A 对 MLE | B 对 MLE | AB | 交互 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| QKNormLate | SwitchMass | -2.00 [-3.38, -0.72] | +0.67 [-2.90, +4.10] | — | — | NOT RUN |
| TalkPostLate | SharedResidual | +2.33 [-0.92, +5.08] | -1.33 [-4.46, +1.54] | — | — | NOT RUN |
| CoPE | SwitchMass | — | +0.67 [-2.90, +4.10] | — | — | NOT RUN |
| SharedResidual | FixedCoverage | -1.33 [-4.46, +1.54] | — | — | — | NOT RUN |
| QKNormLate | FixedCoverage | -2.00 [-3.38, -0.72] | — | — | — | NOT RUN |

只有各组件独立达标并在 9111/9112/9113 获得各 500 个独立 C2 请求的复验后才有组合依据。完整 2×2 保持 C2、评价器和数据不变。用配对批估计 I=YAB−YA−YB+Y0，同时报告 Seed 级区间及成本。FixedCoverage 的 P89 是单独证据。
