# P49｜最终判定 STOP

**STOP**。Seed 42，7 个权重 × 两个 C0/C2 单元 × 每单元 500 条。

| 解码 | 点估计门 | 主统计门 | 另一解码非劣门 | Holm p |
|---|---|---|---|---|
| C0 | False | False | False | 1.00000 |
| C2 | False | False | False | 1.00000 |

| 护栏 | 通过 |
|---|---|
| novel:C0:M2 | False |
| geometry_ratio:C0:M2 | True |
| novel:C0:M4 | False |
| geometry_ratio:C0:M4 | True |
| novel:C0:M5 | False |
| geometry_ratio:C0:M5 | True |
| proxy:C0 | False |
| novel:C2:M2 | False |
| geometry_ratio:C2:M2 | True |
| novel:C2:M4 | True |
| geometry_ratio:C2:M4 | True |
| novel:C2:M5 | False |
| geometry_ratio:C2:M5 | True |
| proxy:C2 | False |
| cost | True |

完整 20 问的架构、因果与出发点见[架构](P49_architecture_implementation.md)及[因果审计](P49_causal_and_teacher_forcing_audit.md)。位置效应见[结构分析](P49_structural_prediction_analysis.md)。M4/M5、C0/C2、形成能与材料产出差见[生成](P49_generation_results.md)，几何和训练外见[匹配](P49_diversity_novelty_analysis.md)，成本与等时点见[效率](P49_compute_efficiency.md)。

Level B 通过结构指标 []，主生成模式 []，明确护栏伤害 []。三 seed 复核资格只在 GO 时成立。单 seed 即使通过也仅支持进一步验证，直接迁移不构成独立新机制。
