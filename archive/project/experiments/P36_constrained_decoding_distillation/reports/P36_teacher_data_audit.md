# P36 教师样本审计

【已直接核查】336 条原始请求来自 84 个训练条件。对首 EOS 读出、C2 受理、SLICES 解析、原生周期图和冻结 SLI2Cry/NequIP S+L 端点分别记录。结构身份由约化组成分桶、StructureMatcher 双向匹配（ltol=.2，stol=.3，angle_tol=5）及首 EOS 文本复核。留出参考只执行身份排除（Val 238、Test 238），条件标签未进入教师训练池。结构匹配对照的训练参照含 P26 冻结 1903 组。无终点的合法序列仅在约化组成与全部留出、其他 D1 均不相交且非基础设施失败时保留，因此在冻结保组成合同下可以排除结构重复。它们仍按 D4 记录为重构失败。[候选与身份](../data/teacher_candidate_manifest.json) · [失败及结构端点](../runs/teacher/outcomes.json) · [审计实现](../src/labels36.py)

| 级别 | 隔离前 | 可入训练/留档 |
| --- | --- | --- |
| D1 | 333 | 328 |
| D2 | 319 | 314 |
| D3 | 333 | 328 |
| D4 | 14 | 14 |
| D5 | — | 2 |

D1 中 14 条无法作为 Positive-only RFT 的成功样本。原始 D1、D2 的率按全部 336 请求计分别为 99.11% 和 94.94%。失败从未用生成补位。留出命中与去重明细全部保留。

| 排除候选 | 处理 | 留出组 |
| --- | --- | --- |
| teacher:C2:086 | PARSE_OR_C2_FAIL | [] |
| teacher:C2:154 | DUPLICATE | [] |
| teacher:C2:164 | DUPLICATE | [] |
| teacher:C2:203 | DUPLICATE | [] |
| teacher:C2:249 | HELDOUT_GEOMETRY | [['test', 'cif_1454']] |
| teacher:C2:312 | PARSE_OR_C2_FAIL | [] |
| teacher:C2:313 | PARSE_OR_C2_FAIL | [] |
| teacher:C2:334 | HELDOUT_GEOMETRY | [['test', 'cif_1454']] |

教师样本足够验证当前单种子范围，涵盖的是已抽训练条件。C2 受理可以与三维重构失败同时出现。[计数回执](../data/teacher_data_receipt.json) · [概率带](../runs/teacher/probability_manifest.csv)
