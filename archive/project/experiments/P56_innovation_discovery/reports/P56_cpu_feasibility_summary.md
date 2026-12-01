# CPU 执行回执

| 路线 | 实际执行 | 状态 |
|---|---|---|
| A | 原生 51M 权重严格加载。在 3 个 70 词已有前缀上首尾干预、冻结门关闭，另做合成递推/分块、节点地址运输和缺地址保护 | 工程 CPU PASS。官方 Hopper 复合缓存和数值合同 BLOCKED |
| B | 真实固定四边事件的根和一跳多重电压图、局部映射与要素分层，64 个整数变换单测 | 表示合同 PASS，样本门 FAIL，未拟合不足的数据 |
| C | 3,000 现有请求，分组四折风险及成本拟合、4 个预算、6 种队列。全池先复现冻结去重 | 离线 PASS，强基线增量 FAIL，真实端到端 GPU 未验 |

0 GPU·h。远程 compute-2 CPU，nvidia-smi 仅资源读取。图表样本为已存统计和内存变换，无新生成、新重构或 DFT。训练只有轻量 CPU 风险回归（任务允许），未训练 MatterGPT。保留源获取失败和表示汇总失败日志。

[CPU 预验](../logs/preflight.log) · [A 数学参考](../hybrid_architecture/cpu.json) · [B 数据](../structured_representation/cpu.json) · [C 数据](../adaptive_inference/cpu.json)
