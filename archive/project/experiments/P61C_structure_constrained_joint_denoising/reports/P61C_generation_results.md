# 固定请求数正式结果

【已直接核查】冻结六个对照臂各 500 条，实际每臂生成 480 条，完成重构评分 460 条。第 24 批已生成但尚无整批评分收据，第 25 批未发出。单独列出未计分项，不用未观察值替代结果。共同初始 C2 池完成 500 条，全部在线预算流在中断前已独立结算。main:A0:0465 日志打开后超过 337.4 秒仍未返回，随后终止本轮进程，避免继续持卡空等。冻结的后端样本计时值 90 秒，超时未使该样本及时返回，确切卡点未核查。

所有已知失败保留。32 工程、64 开发和正式样本互不纳入。C0 仅作冒烟兼容诊断，原始 C0 合理 19/32，C0 起点的 A5 合理 20/32。

| 臂 | 请求 | C2 回放通过 | CIF 重构成功 | 合理 | 合理唯一 | 训练集外合理唯一 | 相对共同池新增 | 代理 MAE | 有效命中/请求 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 500 | 500 | 487 | 486 | 457 | 397 | 共同初始池 | 0.4308 | 225/500 |
| A0 | 460 | 458 | 453 | 451 | 425 | 363 | 345 | 0.4461 | 199/460 |
| A1 | 460 | 375 | 366 | 365 | 346 | 315 | 268 | 0.4364 | 166/460 |
| A2 | 460 | 406 | 397 | 395 | 376 | 345 | 297 | 0.4291 | 179/460 |
| A3 | 460 | 443 | 433 | 431 | 411 | 380 | 332 | 0.4378 | 185/460 |
| A4 | 460 | 458 | 445 | 444 | 424 | 393 | 344 | 0.4424 | 190/460 |
| A5 | 460 | 452 | 441 | 439 | 419 | 388 | 340 | 0.4374 | 188/460 |

| 臂 | C2 首故障数（含无法编辑的起点） | 后端状态 |
| --- | --- | --- |
| base | 无 | FULL_ENDPOINT=487, RECONSTRUCTION_FAIL=13 |
| A0 | EOS_MISSING=2 | FULL_ENDPOINT=453, RECONSTRUCTION_FAIL=5, EOS_MISSING=2 |
| A1 | U_WRONG_TYPE=6, V_UNDECLARED=39, V_WRONG_TYPE=16, LABEL_WRONG_TYPE=10, EOS_UNCOVERED=14 | FULL_ENDPOINT=366, U_WRONG_TYPE=6, V_UNDECLARED=39, V_WRONG_TYPE=16, LABEL_WRONG_TYPE=10, RECONSTRUCTION_FAIL=8, EOS_UNCOVERED=14, NATIVE_GRAPH_REJECTED=1 |
| A2 | V_UNDECLARED=39, EOS_UNCOVERED=15 | FULL_ENDPOINT=397, V_UNDECLARED=39, RECONSTRUCTION_FAIL=8, EOS_UNCOVERED=15, NATIVE_GRAPH_REJECTED=1 |
| A3 | EOS_UNCOVERED=17 | FULL_ENDPOINT=433, EOS_UNCOVERED=17, RECONSTRUCTION_FAIL=9, NATIVE_GRAPH_REJECTED=1 |
| A4 | V_UNDECLARED=1, U_UNDECLARED=1 | FULL_ENDPOINT=445, RECONSTRUCTION_FAIL=11, NATIVE_GRAPH_REJECTED=2, V_UNDECLARED=1, U_UNDECLARED=1 |
| A5 | EOS_UNCOVERED=8 | FULL_ENDPOINT=441, RECONSTRUCTION_FAIL=9, NATIVE_GRAPH_REJECTED=2, EOS_UNCOVERED=8 |

一份冻结 MatterGPT 与 MDLM 权重各自的训练 Seed 均为 42。区间只描述此冻结权重对新请求的变化。

[未完成请求账本](../metrics/fixed_n_unfinished.csv) · [原始生成](../generation/main/) · [逐请求后端结果](../reconstruction/main/) · [完整统计](../metrics/final_statistics.json)
