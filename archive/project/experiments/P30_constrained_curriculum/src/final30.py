"""Consolidate the P30 verdict after independent execution and verification."""
from pathlib import Path
from statistics import median

from io30 import A,B,D,HERE,SEEDS,read,rows
from report30 import delta,f,save,table


def main():
    checked=read(HERE/"data/integrity.json")
    assert checked["passed"]
    ad=read(HERE/"data/A_statistics.json")
    bd=read(HERE/"data/B_statistics.json")
    decision=read(HERE/"data/decision.json")
    m=ad["metrics"]
    perf=ad["performance"]
    g=bd["generation"]
    ta=read(A/"data/pipeline_receipt.json")
    tb=read(B/"receipt.json")
    sw=read(A/"data/worker_sweep.json")
    code=read(HERE/"data/mask_gate.json")
    gen=ad["contrasts"]["C2-C0"]
    source=A/"failed_attempt_001/logs"
    io_overhead=(source/"gpu_exit.txt").stat().st_mtime-(source/"gpu_selected.csv").stat().st_mtime
    failed_approx=io_overhead/3600.
    total=decision["gpu_hours_successful"]
    a_s=ad["subgroups"]
    a1=perf["C2"]["q_unique"]/perf["C0"]["q_unique"]
    base_b=bd["validation_pooled"]
    early={x:sum(g[f"{s}:{x}:C0"]["early"] for s in SEEDS) for x in D["B_arms"]}
    uniques={x:sum(g[f"{s}:{x}:C2"]["unique"] for s in SEEDS) for x in D["B_arms"]}
    tbl=table(["方向","改变对象","独立对照","主要证据","论文定位"],[
        ["A", "固定权重之后的 SLICES 生成", "C0/C1/N1/N2/C2/C3",
         f"C2 相对 C0 合理 {delta(gen['reasonable'],True)} pp；24 worker 合理唯一 {a1:.2f}×",
         "应用算法。精确掩码复用与并行管线按系统优化分别计量"],
        ["B", "训练批顺序", "随机/长度/图闭合 EOS",
         f"S2 相对长度终止 NLL {delta(base_b['S2-S1'])}。三种子出入见报告",
         "终止难度离线识别和课程消融，训练贡献须以正式结果裁决"]])
    save("algorithm_comparison",f"""# 两条计算机算法线的独立评价

{tbl}

A 改变推理时的输出支持。针对 SLICES 的可寻址索引、动态边状态和闭合最低剩余预算是领域特化。已有语法和语义约束解码普遍采用增量解析和动态词表掩码。缓存相同允许集合不能作为新生成分布的证据。B 的离线 E3 OOF 难度只决定训练批次顺序，EOS 与全序列依然采用原交叉熵，这明确了随机与长度课程的反事实对照。

若 A、B 都被独立放行，可在锁定相同模型初始化、同数据、同 token 预算和新 RNG 后进入 J0=S0+C0、J1=S0+C2、J2=S2+C0、J3=S2+C2 的 2×2。交互效应为 (J3−J2) − (J1−J0)。判断终点为固定计算预算下的合理唯一结构，并保留每批真实耗时及多样性护栏。本阶段完成的模型×解码评价属于独立 B 线比较，未据此放行联合训练或宣称协同。

[已有方法](P30_decoding_novelty_analysis.md) · [批次和折外审计](P30_eos_difficulty_audit.md) · [判定](P30_decision.md)
""")
    gate_table=table(["路线","冻结条件","判定"],[
        [key,k,"通过" if ok else "未通过"] for key in ("A","B") for k,ok in decision[key]["gates"].items()])
    vals=bd["validation_diffs"]
    hard=table(["训练 Seed","S2−S0 EOS NLL","S2−S1 EOS NLL","S2−S1 Hard EOS NLL","C0 提前 EOS S0/S1/S2",
                "C2 合理唯一 S0/S1/S2"], [
        [s,delta(vals[f"{s}:S2-S0"]["all"]),delta(vals[f"{s}:S2-S1"]["all"]),delta(vals[f"{s}:S2-S1"]["hard"]),
         " / ".join(str(g[f"{s}:{k}:C0"]["early"]) for k in D["B_arms"]),
         " / ".join(str(g[f"{s}:{k}:C2"]["unique"]) for k in D["B_arms"])] for s in SEEDS])
    masks={v["mode"]:median(r["mask_ns"]/v["tokens"] for r in v["repeats"]) for v in code["replay_180"]}
    work_ratio=masks["frozen"]/masks["interval_plus_lru"]
    gp=rows(A/"data/gpu_parity_timing.csv")
    gpu_old=median(float(r["wall_s"]) for r in gp if r["fast"]=="False" and r["fused"]=="False")
    gpu_new=median(float(r["wall_s"]) for r in gp if r["fast"]=="True" and r["fused"]=="True")
    budget_table=table(["区段","GPU","耗时 s","GPU·h"],[
        ["A 成功作业","compute-1/1",f(ta["cuda_seconds"],2),f(ta["cuda_seconds"]/3600,5)],
        ["A 首轮导入失败估计","compute-1/1",f(io_overhead,2),f(failed_approx,5)],
        ["B 九训练和生成","compute-1/3",f(tb["cuda_seconds"],2),f(tb["cuda_seconds"]/3600,5)],
        ["成功合计","两张卡各自作业累加",f(total*3600,2),f(total,5)]])
    save("decision",f"""# P30 最终裁决

**P30-A {decision['A']['status']}。P30-B {decision['B']['status']}。未启动 714 更新扩展或联合训练。**

## A | C2 有效结构和吞吐

- C0/C2/C3 的合理结构分别为 **{m['C0']['reasonable']}/{m['C2']['reasonable']}/{m['C3']['reasonable']} / 300**，合理唯一为 **{m['C0']['unique']}/{m['C2']['unique']}/{m['C3']['unique']} / 300**。C2−C0 合理率差 {delta(gen['reasonable'],True)} pp。Seed 42/43/44 的 C2−C0 合理增量为 {', '.join(str(a_s["C2"][str(s)]["reasonable"]-a_s["C0"][str(s)]["reasonable"]) for s in SEEDS)} 个/100。
- 24 worker 实测 C0/C2/C3 为 **{f(60*perf['C0']['q_unique'],2)} / {f(60*perf['C2']['q_unique'],2)} / {f(60*perf['C3']['q_unique'],2)} 个合理唯一结构/分钟**。相同 CPU 工位下 C2/C0 为 {a1:.2f}×。C2/C3 重构服务总和分别 {m['C2']['reconstruct_s']:.1f}/{m['C3']['reconstruct_s']:.1f} 秒，C2 前缀候选约束耗时 {perf['C2']['mask_s']:.2f} 秒。节点和闭合筛查是轻段，重构服务是主要 CPU 负载；并行后 GPU 生成、读权重、队列 drain 共同决定整段墙钟。54 请求缩放从单 worker {sw[0]['wall_s']:.2f}s 到 24 workers {sw[-1]['wall_s']:.2f}s，口径不能直接转用到全部请求。
- C3 相对 C2 的合理率差 {delta(ad["contrasts"]["C3-C2"]["reasonable"],True)} pp，完整流水线时长比 {perf["C3"]["pipeline_wall_s"]/perf["C2"]["pipeline_wall_s"]:.2f}×。按合理唯一/分钟，{"保留 C2 作为效率优先策略" if perf["C2"]["q_unique"]>=perf["C3"]["q_unique"] else "C3 在本次流水线吞吐上也有优势"}。
- 缓存使 CPU 掩码微基准由 {masks['frozen']:.0f} 降到 {masks['interval_plus_lru']:.0f} ns/token（{work_ratio:.2f}×），实际双请求 GPU 组合消融从 {gpu_old:.3f} 到 {gpu_new:.3f}s。{code['prefixes']:,} 个真实前缀与 {code['stress_checks']:,} 个人工边界检查均保持合法集合。现有 GCD、PICARD、XGrammar 已覆盖通用思想。论文的算法点应聚焦 SLICES 的端点可寻址与闭合预算，区间复用与 24 worker 属于可复核的系统优化。

- 多样性是 A 的独立止损项。C0 到 C2 的复合结构距离 {m['C0']['structural_distance']:.4f}→{m['C2']['structural_distance']:.4f}（{m['C2']['structural_distance']/m['C0']['structural_distance']:.1%}），低于预先冻结的 90%。元素距离保留 {m['C2']['composition_distance']/m['C0']['composition_distance']:.1%}，训练集外合理唯一结构增至 {m['C2']['novel_unique']}。按任务和种子匹配至同样端点数后仍见几何集中。C2 可作为产出强对照，整体算法 GO 未通过。

## B | EOS 课程独立判定

{hard}

S2−S0 和 S2−S1 的固定三种子留出验证组配对结果分别为 {delta(base_b['S2-S0'])} 和 {delta(base_b['S2-S1'])} nat。C0 提前 EOS 合计 S0/S1/S2 为 {early['S0']}/{early['S1']}/{early['S2']} / 300。C2 合理唯一合计 {uniques['S0']}/{uniques['S1']}/{uniques['S2']} / 300，合计为各模型内去重计数相加。论文本节保留 E3 对真实 EOS NLL 的可复核离线价值，课程收益按三种子方向、Hard 组及生成结果判断。物性结果仍为形成能代理。

{gate_table}

## 论文取舍

A 的 SLICES 专用闭合预算约束解码可作为核心实验方向和强基线，汇报同权重六臂消融、吞吐与几何多样性的取舍。把它提升为已验收的独立算法贡献仍需解决几何护栏。B 可以作为第二算法候选的有对照淘汰证据。若需两项经验证的算法核心创新，继续寻找独立第二方法，当前 EOS 难度课程没有足够证据；单独把通用缓存或多进程吞吐当作第二算法贡献也缺乏依据。封存 Test 未用于读出调参或停止。方向 A 的独立性是新采样 RNG，结论覆盖原 P14 九个任务 checkpoint。

{budget_table}

首轮 GPU 约 {io_overhead:.1f}s 是按锁定卡到退出日志估计，CPU spawn 导入失败前已完成小规模 GPU 等价检查，主结果请求为零。其证据独立保存，实际累计（含首轮估计）约 {total+failed_approx:.5f} GPU·h。两张卡均确认释放。两项总计 {checked['unique_request_ids']} 条可追踪请求。

[六臂结果](P30_constrained_decoding_comparison.md) · [并行吞吐](P30_parallel_throughput.md) · [三种子报告](P30_seed_stability.md) · [失败证据](../../P30_constrained_decoding/failed_attempt_001/) · [完整性](../data/integrity.json)
""")
    md=f"""# P30 SLICES 约束解码与 EOS 课程

**A {decision['A']['status']}。B {decision['B']['status']}。** 三种子九个模型各 357 更新。A 与 B 各完成 1,800 个原始请求。所有历史权重、源码及评价规则只读复用。两张 H20 成功作业合计 {total:.5f} GPU·h，另有约 {failed_approx:.5f} GPU·h 的 P30-A 导入失败证据。实验后卡已释放。

| 交付 | 文件 |
| --- | --- |
| A 约束源码及相关工作 | [状态机与历史审计](reports/P30_C2_algorithm_audit.md) · [先例与创新边界](reports/P30_decoding_novelty_analysis.md) |
| A 产出与性能 | [六臂对照](reports/P30_constrained_decoding_comparison.md) · [Parser 微基准](reports/P30_incremental_parser_performance.md) · [GPU/CPU 吞吐](reports/P30_parallel_throughput.md) |
| B OOF 与训练 | [难度审计](reports/P30_eos_difficulty_audit.md) · [训练与公平预算](reports/P30_curriculum_training_results.md) · [EOS 曲线](reports/P30_eos_prediction_analysis.md) |
| B 生成与统计 | [C0/C2 逐组结果](reports/P30_C0_C2_generation_results.md) · [多样性](reports/P30_diversity_analysis.md) · [训练种子比较](reports/P30_seed_stability.md) |
| 综合 | [算法对比](reports/P30_algorithm_comparison.md) · [裁决](reports/P30_decision.md) · [机器 CSV](reports/P30_experiment_summary.csv) |
| 证据 | [A 的原始卷](../P30_constrained_decoding/) · [B 的批次清单](data/batch_manifest.json) · [B 的训练、生成及端点](curriculum/runs/) · [校验清单](SHA256SUMS) |

所有形成能数值均为固定代理评价。未扩展到 714 更新，未开始联合训练，未将 P14 开发语料冒充作者完整 Alex-20。
"""
    with (HERE/"README.md").open("x") as fh:
        fh.write(md)
    with (A/"README.md").open("x") as fh:
        fh.write("# P30-A 原始六臂证据\n\n主报告在 [P30_constrained_curriculum](../P30_constrained_curriculum/README.md)。\n\n"
                 "已保存六臂逐批原始 token、所有后处理状态、资源遥测、54 请求计时复跑和首次失败记录。\n"
                 "数据校验见 [SHA256SUMS](SHA256SUMS)。\n")

if __name__=="__main__":
    main()
