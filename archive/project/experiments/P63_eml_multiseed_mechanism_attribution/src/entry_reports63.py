"""Render P63 audit and frozen training design from local evidence."""
from p63 import H,read


def report(name,body):
    p=H/f'reports/P63_{name}.md'
    p.write_text(body.rstrip()+'\n')


def main():
    meta=read('manifests/input_lock.json')
    audit=read('metrics/p62_reaudit.json')
    bench=read('metrics/benchmark.json')
    plan=read('configs/plan.json')
    paths='\n'.join(f"| {p} | {v['groups']} | {v['sha']} | [{p}]({v['path']}) |" for p,v in meta['views'].items())
    report('data_and_initialization_audit',f"""# 数据与共同起点

| 划分 | K=2 认证组 | SHA256 | 文件 |
|---|---:|---|---|
{paths}

逐组比对元素、周期边、图证书和轨道。两视图不同、长度相同、末端有且仅有一个 EOS、位置范围合法。训练、验证、测试间的图轨道没有重叠。P62 两份 SHA 清单全部通过。[回放证据](../logs/preflight_cpu_v3.log) · [输入锁](../manifests/input_lock.json)。

冻结 A0 使用和 A1–A6 共同的 P17 M1 起点，SHA256 为 {meta['initial']['sha']}。P62 额外的 FROZEN 是 P14 外部起点，两个身份分别记录。A6 只加入 P46 默认 K=2 头，初始化后主干推理头仍与起点一致。[起始权重]({meta['initial']['path']})。

使用 101、102、103。扫描历史 experiments 中训练 seed、配置、锁和预注册字段。唯一粗筛命中来自 P56 摘录的 101/128 结构计数。可核查记录内没有这三个训练 Seed。生成 block RNG 独立派生并与 P62 以及本轮其他面板交叉验重。材料数据划分仍固定。[历史扫描路径](../logs/historical_seed_scanned_paths.txt) · [命中原文](../logs/historical_seed_matches.txt)。
""")
    raw=audit['bootstrap']
    report('P62_statistical_reaudit',f"""# P62 历史统计复算

| P62 C2 方法 | 总请求 | 合理 | 合理唯一 | 训练集外合理唯一 | 相对普通多视图 MLE 差 | 配对原区间 | 配对居中区间 |
|---|---:|---:|---:|---:|---:|---|---|
| A1 多视图 MLE | 500 | 450 | 412 | 371 | 0 | — | — |
| A3 TLS | 500 | 478 | 436 | 392 | {raw['A3']['point']:.2f} pp | {raw['A3']['raw'][0]:.2f} 至 {raw['A3']['raw'][1]:.2f} | {raw['A3']['centered'][0]:.2f} 至 {raw['A3']['centered'][1]:.2f} |
| B2 EML | 500 | 480 | 436 | 393 | {raw['B2']['point']:.2f} pp | {raw['B2']['raw'][0]:.2f} 至 {raw['B2']['raw'][1]:.2f} | {raw['B2']['centered'][0]:.2f} 至 {raw['B2']['centered'][1]:.2f} |

复用封存匹配证据，按 125 个共同请求组进行 4000 次配对重抽，每次统计至少出现一次的冻结结构类。先用原始算法复现原区间，再报告居中和不放回敏感性。500 请求全集结果一致。缩减到 100 请求时 EML 点效应仍为正，跨子样本范围覆盖零。分位区间偏离观察点来自重复组导致结构类丢失。固定结构输入倒序重匹配使 A1 由 371 变为 372，TLS 与 EML 不变。[逐项数值](../metrics/p62_reaudit.json)。

P46 的标准 K=2 相对同曝光 MLE 提升 C2 合理唯一率 9.67 pp，区间 [4.64, 14.69]，C0 差 −4.20 pp，区间 [−8.94, 0.54]。P46 冻结起点在训练集外产出有优势。历史终点、初始化和请求与本轮分开比较。[P46 判定](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P46 记忆化分析](../../P46_mtp_k2_replication/reports/P46_novelty_and_memorization_analysis.md)。
""")
    report('unique_yield_statistics',"""# 训练集外唯一产出统计合同

分母为所有 500 个请求。分子为通过原合理性规则、经双向 StructureMatcher 判定后构成的唯一晶体类，且在 1903 个结构的已审计训练库无匹配。词序变化不会增加结构数，未知参考和匹配失败留有记录。

按配对四请求组抽样，计算重抽样覆盖的结构类并保留固定分母。附固定规模不放回和顺序敏感性。StructureMatcher 容差关系可能非传递，用冻结请求编号顺序认定代表。异步结果到达顺序不进入正式归类。反序结果只作敏感性。测试覆盖同臂差零、重复、已知差、失败保留、固定类排列。[CPU 测试](../tests/test_unique63.py) · [日志](../logs/tests_cpu_v2.log) · [预注册](P63_preregistered_analysis.md)。
""")
    report('hard_min_implementation',"""# Hard-Min 实现

对两视图按全部有效 token 求和，包含 EOS，忽略填充。每组取最小完整字符串 NLL，使用两视图平均有效长度在整个 batch 求和作公分母。torch.min(dim=1) 在同值时将梯度全给第一视图。两视图都参与前向。共同曝光包含未获梯度的视图，由实际完整前反向记录开销。[实现](../src/loss63.py) · [梯度测试](../tests/test_loss63.py)。
""")
    report('fixed_best_implementation',f"""# Fixed-Best 实现

冻结起点只对 1847 个训练晶体的已认证双视图评分。替代视图严格较低才选替代，同值选原始。替代胜出 {bench['fixed_alternative']}，同值 {bench['fixed_ties']}。A4 匹配两视图曝光并固定梯度来源，独立训练。高效版只访问已选视图，独立实测每步 {plan['benchmark_fixed_efficient_s']:.5f} 秒，另有一次性冻结评分 {bench['train_fixed_forward_s']:.2f} 秒。高效版测成本。[训练索引](../manifests/fixed_best_train.json) · [账本](../metrics/benchmark.json)。
""")
    report('gradient_correctness',f"""# 损失、初始化与梯度验证

标准 EML 为完整序列 log-sum-exp 加均匀视图权重，τ=1。目标等价于最小 NLL + log(2) − log(1+exp(−|差值|))，单视图梯度权重为 softmax(−NLL)。这是 K=2 认证集合内的条件边缘化。等长视图使用和 MLE 相同的外层组权重，维持原模型的 token 产生分布和解码规则。

CPU 测试逐位匹配 P62 B2 损失和梯度，也检查 EOS/填充、最小值同值、固定索引反传。GPU 冒烟各臂 24 更新并检查参数变化。A5 重新载入完整参数与优化器状态，逐位比较参数。冻结主干因果性比对结果为 {bench['causal_max_abs']}。[测试源](../tests/test_loss63.py) · [GPU 日志](../logs/benchmark_gpu0.log) · [账本](../metrics/benchmark.json)。
""")
    report('training_configuration',"""# 冻结训练配置

| 臂 | 改动 | 实际输入 |
|---|---|---|
| A0 | 冻结 P17 M1 | 无新训练 |
| A1 | 原序 MLE | 原序两次 |
| A2 | 视图均值 MLE | 原序与等价替代各一次 |
| A3 | 动态 Hard-Min | 与 A2 同 tape |
| A4 | 固定优胜 | 与 A2 同 tape，已选视图反传 |
| A5 | 标准 EML | 与 A2 同 tape，τ=1 |
| A6 | P46 标准 K2 | 与 A1 同 tape，额外第二目标 |

每个训练臂 2000 次 AdamW 更新，16 晶体组和 32 序列，学习率 1e-4、矩阵 decay 0.1、β=(0.9,0.95)、梯度裁剪 1、BF16 autocast、FP32 参数，无梯度累积。相同 seed 共享洗牌和 dropout 初态。A6 主/辅助各 1/2，第二目标只在有效位置计算。保留 0、250、500、1000、1500、2000 步。等活跃时间首次穿越的快照另行标记。正式使用第 2000 步，A0 使用同一冻结权重。[训练源码](../src/train63.py) · [封存](../configs/formal.sha256)。
""")
    report('training_budget',f"""# 训练与推理预算预估

| 臂 | GPU0 冒烟后 18 步均值 秒/步 |
|---|---:|
"""+'\n'.join(f"| {a} | {x['mean_step_s']:.5f} |" for a,x in bench['pilot'].items())+f"""

GPU0 冒烟实耗 {plan['benchmark_gpu_s']:.2f} 秒。训练预测 {plan['estimated_train_gpu_s']/3600:.4f} GPU·h，生成预测 {plan['estimated_gen_gpu_s']/3600:.4f} GPU·h。硬封顶 4 GPU·h，独立占用守卫只允许 compute-2 物理 0、5。配置包括 21,000 正式请求、4,200 等活跃 GPU 时间请求、2,100 单 Seed 诊断请求。冒烟另有 40 个工程请求。CPU 重构固定 36 个 worker、每请求 90 秒。[预算锁](../configs/plan.json) · [实测预估](../metrics/benchmark.json)。
""")


if __name__=='__main__':
    main()
