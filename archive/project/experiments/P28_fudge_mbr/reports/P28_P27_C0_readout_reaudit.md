# P28 对 P27 首 EOS 的结构重评

**确认 C0 读出错误。P27 的等算力 STOP 保留，C0 的固定监督量结论更新。** 冻结权重和 560 条已存 token 均在 SHA 后重读。C0 共 280 条，其中 250 条有合法非空首 EOS 前缀并通过入口，余下失败保留在分母。C2 280 条逐原始 token 对账并复用原端点。

P16 的采样返回 x[:,1:]，输入 BOS 已在其中移除。P15 readout 把所有 “<” 删除却保留首 EOS 后的其他 token。官方 SLICES strategy 4 的 parser 直接按 ASCII 空格切分晶系编码、元素和整数边三元组，不处理 LM 的 BOS/EOS/PAD。P28 只在首 EOS 截断，保留晶系编码及三个位置的边方向。验证全部 ID 在固定 183 词内，正文任何新生成 BOS 都拒绝。无 EOS 时 C0 标记失败。C2 的历史满窗无 EOS 行逐个比对了原字符串，其判定和身份按冻结规则保留。新结果用原 P14 的图、NequIP S+L 重构、几何阈值及 P27 的双向 StructureMatcher。

| 范围 | 臂 | 解码 | 请求 | 解析前→后 | 合理前→后 | 合理唯一前→后 | 代理命中 | 代理 MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | T0 | C0 | 56 | 0→0 | 0→0 | 0→0 | 0 | 未定义 |
| center | T0 | C0 | 28 | 0→0 | 0→0 | 0→0 | 0 | 未定义 |
| all | T0 | C2 | 56 | 56→56 | 55→55 | 55→55 | 12 | 0.7488 |
| center | T0 | C2 | 28 | 28→28 | 27→27 | 27→27 | 6 | 0.7359 |
| all | T1 | C0 | 56 | 0→42 | 0→14 | 0→14 | 2 | 0.8131 |
| center | T1 | C0 | 28 | 0→22 | 0→8 | 0→8 | 0 | 0.9358 |
| all | T1 | C2 | 56 | 56→56 | 47→47 | 47→47 | 3 | 0.9058 |
| center | T1 | C2 | 28 | 28→28 | 23→23 | 23→23 | 0 | 0.9495 |
| all | T2 | C0 | 56 | 0→40 | 0→13 | 0→13 | 1 | 1.0695 |
| center | T2 | C0 | 28 | 0→18 | 0→10 | 0→10 | 1 | 1.1245 |
| all | T2 | C2 | 56 | 56→56 | 44→44 | 44→44 | 6 | 0.9610 |
| center | T2 | C2 | 28 | 28→28 | 24→24 | 24→24 | 4 | 1.0275 |
| all | T3 | C0 | 56 | 0→52 | 0→16 | 0→16 | 1 | 0.8793 |
| center | T3 | C0 | 28 | 0→27 | 0→11 | 0→11 | 1 | 0.8478 |
| all | T3 | C2 | 56 | 56→56 | 49→49 | 49→49 | 7 | 0.8910 |
| center | T3 | C2 | 28 | 28→28 | 26→26 | 26→26 | 3 | 0.8972 |
| all | T0equal | C0 | 56 | 0→52 | 0→23 | 0→23 | 4 | 0.7946 |
| center | T0equal | C0 | 28 | 0→25 | 0→11 | 0→11 | 1 | 0.9283 |
| all | T0equal | C2 | 56 | 56→56 | 47→47 | 47→47 | 7 | 0.8406 |
| center | T0equal | C2 | 28 | 28→28 | 24→24 | 24→24 | 1 | 0.9705 |

| C0 | 修复后状态分布（56 条/臂） |
| --- | --- |
| T0 | EOS_MISSING 28、SYNTAX_FAIL 25、PARSER_FAIL 3 |
| T1 | NATIVE_GRAPH_REJECTED 28、FULL_ENDPOINT 14、SYNTAX_FAIL 4、PARSER_FAIL 10 |
| T2 | NATIVE_GRAPH_REJECTED 27、FULL_ENDPOINT 13、SYNTAX_FAIL 6、PARSER_FAIL 9、EOS_MISSING 1 |
| T3 | NATIVE_GRAPH_REJECTED 36、FULL_ENDPOINT 16、SYNTAX_FAIL 2、EOS_MISSING 1、PARSER_FAIL 1 |
| T0equal | FULL_ENDPOINT 23、PARSER_FAIL 4、NATIVE_GRAPH_REJECTED 29 |

中心目标的同随机请求块配对 bootstrap 结果如下。区间不包含训练种子间变异。

| 比较 | 解码 | 合理唯一差 pp | 95% CI pp |
| --- | --- | --- | --- |
| T1−T0 | C0 | 28.57 | [+14.29, +46.43] |
| T1−T0equal | C0 | -10.71 | [-32.14, +10.71] |
| T1−T0 | C2 | -14.29 | [-28.57, -3.57] |
| T1−T0equal | C2 | -3.57 | [-25.00, +17.86] |

C0 中心 T1 8/28，而短预算 T0 0/28，证明原 C0 全零结论有读出偏差。等算力直接训练 11/28，C2 则保持 T1 23/28、T0equal 24/28、T0 27/28。T1 的主目标代理命中在 C0/C2 仍均为零。结构恢复与形成能控制需分别解释，单种子证据不足以反转放行。所有 Outcome 均保留历史身份和新证据路径。

[原始 token 对账](../p27_readout_reaudit/token_reconciliation.csv) · [逐请求 560 条](../p27_readout_reaudit/all_outcomes.json) · [分层前后结果](../p27_readout_reaudit/metrics.json) · [历史读出](../../../p15_20261122/src/infer.py#L119) · [原生结构验证](../../../scripts/evaluate.py#L65)
