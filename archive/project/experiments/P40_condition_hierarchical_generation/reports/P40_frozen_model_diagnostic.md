# P40 冻结前向、长序列及计算成本

【已直接核查】H20 GPU3 UUID GPU-REDACTED，持卡 270.141 秒，0.075039 GPU·h，退出码 0。两权重各 64 个结构的教师强制各八种条件，16 个结构批，共 128 次物理模型前向。另以原生权重完成 1,536 条生成，活跃段 201.864 秒，38,381 次物理批 next-token forward。CPU 24 workers 固定 P30 后端实际总墙 421.98 秒，含调度与批间开销。

| 解码 | 请求 | 合理 | 每条件去重后唯一之和 | 生成 GPU 秒 | 24-worker 批墙秒之和 | CPU 解析 service 秒 | CIF/代理 service 秒 | 匹配秒 | 唯一/比较口径分钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 768 | 232 | 229 | 95.58 | 88.84 | 2.97 | 782.32 | 5.73 | 72.26 |
| C2 | 768 | 565 | 560 | 106.29 | 239.50 | 5.25 | 4095.89 | 15.69 | 92.95 |

速率以生成活跃时间、CPU 单元批墙和匹配计时求和，未计冷启动、跨批调度部分、其余 CPU 分析。串行 service 不等于 CPU 并行墙钟，不能据本表追溯更改 P16/P30 吞吐门。 [GPU 账本](../data/gpu_held.json) · [生成批计数](../data/generation_gpu_receipt.json) · [CPU 计时](../data/reconstruction_receipt.json) · [资源释放](../logs/processes_after.csv)

## 长度与终止

每个模型 64 个验证结构，按真实被预测长度排序，每四分位 16 条。正文加首 EOS 报每 Token NLL，EOS 报单位置 NLL。组间长度与节点、边、元素同变，仅探索。

| 权重 | 长度四分位 | 预测位置范围 | NLL/token | EOS NLL |
|---|---:|---|---:|---:|
| raw | 1 | 52–104 | 0.953 | 0.862 |
| raw | 2 | 104–134 | 0.684 | 0.518 |
| raw | 3 | 134–172 | 1.190 | 1.168 |
| raw | 4 | 172–348 | 1.365 | 1.513 |
| standardized | 1 | 52–104 | 1.736 | 2.213 |
| standardized | 2 | 104–134 | 1.538 | 1.574 |
| standardized | 3 | 134–172 | 1.786 | 2.874 |
| standardized | 4 | 172–348 | 1.976 | 3.685 |

【由数据推断】长序列有更多端点和闭合负担。P22 的闭合特征在控制长度、节点后对 EOS 难度有有限增量，partial R² .0266，绝对 R² 仍为负。后续课程未放行。本轮不足以要求改长上下文、换 Tokenizer 或重训。 [EOS 难度](../../P30_constrained_curriculum/reports/P30_eos_difficulty_audit.md#L3-L9) · [序列似然](../data/teacher_likelihood.csv)

归档包含原始字符串、解析/重构错误和端点，隐藏状态与未截断 logits 有 NPZ 身份与位置定位。CPU 两次初始数据审计错误（字段和常量相关）有记录，修正阶段未重跑 GPU。 [全请求](../data/all_request_outcomes.csv) · [张量清单](../data/teacher_probe_receipt.json) · [日志](../logs/)
