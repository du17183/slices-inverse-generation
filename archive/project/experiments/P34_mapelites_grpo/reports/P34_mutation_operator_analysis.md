# P34-A｜SLICES 专用变异接口

【已直接核查】M0 Fresh 保持唯一条件和原生 415 Token 窗口。M1 以半长为目标选最接近的完整边三元组末尾。M2 均匀在 25%、50%、75% 先选长度目标，再找合法完整边边界。边界一律在首 EOS 前，prefix 状态从 BOS 后重放，恢复 header、声明节点、覆盖位集、最近已读端点和周期边；逐位核对 P30 mask 与 P15 原状态机。父代没有完整边截点时换选同档其他已有 Cell，仍失败才 Fresh 并留痕。

【已直接核查】Prefix Completion 保持冻结的属性、晶系、温度 0.9、Top-k 50、Top-p 0.9 及 C2 后继集合。P33 验证过的双流 KV 合同逐段 prefill。前缀 KV 按真实长度提交，生成后续时按剩余窗口计算 mask。复制前缀、prefill 的模型填充槽和生成 token 分别登记。

【已直接核查】M3 作为未执行比较，可以对同一批冻结温度范围内的基线与 QD 变异采用等抽样温度及独立 seed，先比较温度本身的有效率与序列成本。本轮 Q0–Q5 全部保持同温度，避免将温度变化混入前缀操作。 [变异实现](../src/map_pilot34.py) · [CPU 合同](../data/map_cpu_gate.json) · [P33 缓存验证](../../P33_exact_speculative_decoding/reports/P33_parser_kv_rollback_audit.md)

【已直接核查】192 条真实变异均保留从先前档案选出的父代前缀，没有回退。Q4/Q5 各 96 次变异，各有 94 条合理，所有合理子代的约化组成与父代相同。两臂分别产生 29/26 条结构重复、17/14 个新 Cell。完整边后切点已经固定整个元素声明段，之后只能改动边和其周期标签。[父子对账](../data/mutation_parent_links.csv) · [分臂计数](../data/mutation_readback.json)
