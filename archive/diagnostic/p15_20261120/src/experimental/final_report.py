"""Render the P1.5 decision from fully preserved phase receipts and paired outcomes."""
from collections import Counter
from datetime import datetime
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
data=root/"results/p15"
b=data/"clean_baseline_gpu"
c=data/"rule_comparison_gpu"
reports=root/"reports"
s=json.loads((b/"summary.json").read_text())
m=json.loads((c/"unified_metrics.json").read_text())
good=dict()
for arm in ("M0","M1"):
    x=json.loads((c/f"novelty_{arm}/summary.json").read_text())
    assert x["reference_count"]==1903 and not x["reference_failures"]
    good[arm]=x["statuses"]["FULL_STRUCTURE_RETURNED"]

paired=m["paired"]["M1-M0"]
secondary=json.loads((c/"topology_secondary_metrics.json").read_text())
arms=("M0","M1")
n0,n1=[m[a]["n"] for a in arms]
assert n0==n1==200
assert (root/"logs/C_GPU_CPU_evaluation_exit.txt").read_text().strip()=="0"
gu="GPU-REDACTED"
start,end=[datetime.fromisoformat((root/f"logs/GPU_{k}.txt").read_text().strip()) for k in ("start","end")]
time=(end-start).total_seconds()
assert 0<=time<=720

with (c/"unified_metrics.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==400
rule_fails=[r for r in rows if r["arm"]=="M1" and r["status"] in ("RULE_DEAD_END","BUDGET_INCOMPLETE")]
assert all(int(r["rule_nodes"])-int(r["rule_nodes_covered"])==1 for r in rule_fails)
assert all(r["audited_graph_valid"]=="False" for r in rule_fails)

def cell(arm,key):
    d=m[arm]
    return f"{d[key]}/{d['n']}"

def effect(key):
    diff,lo,hi=paired[key]
    return f"{100*diff:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]"

def outline():
    specs=[
        ("采样端点留存",["200/200","200/200"],"同一预算"),
        ("文法有效",[cell(a,"grammar_valid") for a in arms],effect("grammar_valid")),
        ("原生解析",[cell(a,"native_parse_valid") for a in arms],effect("native_parse_valid")),
        ("官方图门",[cell(a,"native_gate") for a in arms],effect("native_gate")),
        ("审计图有效",[cell(a,"audited_graph_valid") for a in arms],effect("audited_graph_valid")),
        ("节点覆盖",[cell(a,"covered") for a in arms],"未知记入全分母"),
        ("绕行秩 3",[cell(a,"rank3") for a in arms],"未知记入全分母"),
        ("重复边候选",[cell(a,"duplicate_rows") for a in arms],"仅有效索引可判，分母为全部请求"),
        ("完整结构产率",[cell(a,"decode_success") for a in arms],effect("decode_success")),
        ("过门后完整重建",[f"{m[a]['decode_success']}/{m[a]['decode_given_gate_denominator']}" for a in arms],"条件分母"),
        ("几何晶系命中（0.01 Å）",[cell(a,"geometric_system_match") for a in arms],effect("geometric_system_match")),
        ("几何晶系命中（仅完整结构）",[f"{m[a]['geometric_system_match']}/{m[a]['decode_success']}" for a in arms],"条件分母，受选择影响"),
        ("完整结构唯一",[f"{good[a]['unique_representatives']}/{good[a]['endpoints']}" for a in arms],"结构匹配"),
        ("去重结构相对训练参考新颖",[f"{good[a]['unseen_unique']}/{good[a]['unique_representatives']}" for a in arms],"无外部全库结论"),
        ("唯一约化组成",[str(m[a]["n_compositions"]) for a in arms],"完整结构中"),
        ("GPU 生成均摊",[f"{m[a]['generation_request_mean_s']:.4f} 秒" for a in arms],"每请求"),
    ]
    table="| 指标 | M0 原生 | M1 规则 | 配对差或分母说明 |\n|---|---:|---:|---|"
    return table+"\n"+"\n".join(f"| {key} | {v[0]} | {v[1]} | {comment} |" for key,v,comment in specs)

def write_append(path,text):
    with path.open("a") as f:
        f.write("\n"+text+"\n")

gate=m["M1"]["audited_graph_valid"]/200>=.95 and len(rule_fails)/200<.05
assert gate, "Do not render prewritten NO-GNN decision unless the registered criterion holds."
failure_counts=Counter((r["arm"],r["decode_status"]) for r in rows)
full_failure_ids=[r["candidate_id"] for r in rows if r["decode_status"] in ("FAILED","REFINEMENT_FAILED","WORKER_ERROR")]
summary="""## 真实对照｜PASS

""" + outline() + f"""

配对单位为 10 个生成批种子。每双属性目标内重抽两批，20,000 次，percentile 95% 区间。M0 和 M1 共用一个训练 checkpoint。两臂各实际执行 4,150 次模型批次前向、83,000 个候选 token 步，同配对温度和过滤参数。M1 的 {len(rule_fails)} 个端点都到预算时只差一个未覆盖节点。三条进入无合法继续 token 的晚期分支，一条用尽预算，原始输出全保留。

完整结构的表示不变周期等价状态为 M0 {m["M0"]["topology"]}、M1 {m["M1"]["topology"]}。解码状态（含拒绝）为 {dict(failure_counts)}。原生放行但明确失败的请求为 {full_failure_ids}。几何晶系命中在 0.001、0.01、0.05、0.10 Å 的全请求计数分别为 M0 {m["M0"]["sensitivity"]}、M1 {m["M1"]["sensitivity"]}。这组端点均由机器学习势重建，未进行 DFT 验证。

GPU 资源核验后计时 {time:.0f} 秒，约 {time/3600:.4f} GPU·h。物理卡为 compute-2 GPU0，UUID `{gu}`，结束仍只有原有两进程。CPU {m["M0"]["decode_given_gate_denominator"]+m["M1"]["decode_given_gate_denominator"]} 条图门候选统一并行重建墙钟 {m["joint_decode_wall_seconds"]:.1f} 秒。采样批实际计时段的求和与并行重建墙钟合计约 {(m["M0"]["generation_request_mean_s"]+m["M1"]["generation_request_mean_s"])*200+m["joint_decode_wall_seconds"]:.1f} 秒，未计训练、读出分析与冷启动。没有重跑父实验 1,000 条解码。

[逐请求统一评价](../results/p15/rule_comparison_gpu/unified_metrics.csv) · [配对数值](../results/p15/rule_comparison_gpu/unified_metrics.json) · [原始 400 条](../results/p15/rule_constrained_generation.csv)。
"""
summary += f"""
## 表示不变拓扑收益与异常

两臂在全 200 个请求中都只有 10 条证实周期图等价，描述性配对差 {secondary["delta_pp_95CI"][0]:+.1f} pp，95% 区间 [{secondary["delta_pp_95CI"][1]:+.1f}, {secondary["delta_pp_95CI"][2]:+.1f}]。M1 解码端点增加，但同口径的周期图等价结构总数没有增加。十个批次的等价率差都为零，因此当前重抽区间退化为 [0,0]。这个结果只描述已观测的批次，不能证明两臂在新条件或新 checkpoint 下等效。已完成端点中的等价率分别为 10/81 和 10/194，分母是受采样干预影响的集合。这一比例不能当作单个结构变差的因果估计。

两个 M1 结构失败的身份、落点及可追溯异常见 [失败账本](../results/p15/rule_comparison_gpu/topology_secondary_metrics.json)。这些失败属于计算与几何路径证据。
"""
write_append(reports/"P15C_rule_constraint.md",summary)
text=f"""# P1.5｜最终决定

**以 M1 作为后续强规则基线，当前 PGPF 全量训练 NO-GO。** 审计图率从 {cell("M0","audited_graph_valid")} 到 {cell("M1","audited_graph_valid")}，配对差 {effect("audited_graph_valid")}。最重要的全请求结构产率从 {cell("M0","decode_success")} 到 {cell("M1","decode_success")}，配对差 {effect("decode_success")}。按冻结门，M1 审计图率 ≥95%，覆盖相关余量仅 {len(rule_fails)}/200，未触发 M2/M3。两种 GNN 的额外效果均为 INCONCLUSIVE。

## 十项结论

| 项 | 状态 | 结论 |
|---|---|---|
| 1. 官方与旧独立图门差异 | PASS | 243 条全含完全重复边。241 条去重后满足新数学合同，另有一条零位移自环和一条整数绕行子群指数 2。官方 3 条已放行端点还漏查原生基函数 −1 返回值。 |
| 2. 有效 CIF 验证 | PASS | 20/20 从 CIF 原生编码后通过数学图门，20/20 完整重建。19/20 匹配已知结构，表示不变拓扑 15/20，原始标签严格对齐 0/20。 |
| 3. 纯规则解决量 | PASS | 同权重、10 个配对批种子各 200 请求。完整结构增量 {m["M1"]["decode_success"]-m["M0"]["decode_success"]} 条，审计图增量 118 条。旧 1,000 条离线回放 867 次能找到首次拦截，和真实效应分开。 |
| 4. 纯规则是否足够 | PASS（图门） | 98% 审计图有效。剩余 2% 都在固定预算结束时只有一个未覆盖节点。几何晶系和重提取拓扑保持另有缺口。每 200 个请求两臂均只得到 10 个表示不变拓扑等价端点。 |
| 5. 普通 GNN 额外价值 | INCONCLUSIVE | M1 已满足预先门槛，M2 未实现或训练。 |
| 6. 周期平移标签 GNN 额外价值 | INCONCLUSIVE | M3 未实现或训练，无证据比较两种图网络。 |
| 7. 是否进入 PGPF 全量训练 | FAIL（准入） | 现阶段无需新增图网络验证图合法率。不能以 M1 的收益证明 PGPF 有效或无效。 |
| 8. 几何晶系问题 | PASS（已观察） | 0.01 Å 全请求命中 M0 {cell("M0","geometric_system_match")}、M1 {cell("M1","geometric_system_match")}。M1 完整端点中只命中 {m["M1"]["geometric_system_match"]}/{m["M1"]["decode_success"]}，高图有效率无法代替几何晶系控制。 |
| 9. 是否重开 RAPO | FAIL（准入） | 本次仅确认图可用性、几何和拓扑口径。没有新增跨评价器物性或偏好可信度证据。 |
| 10. 下一阶段顺序 | PASS（方案） | 先复核原生晶格基返回码和 4 个预算失败，比较终止前保留连接槽位的纯规则最小改动。之后按多个独立训练种子重复 M0/M1，并先分离几何拟合、弛豫和近邻图重提取对拓扑与晶系的影响。仅当真实残差不能靠规则修复，再设计 GNN 对照。 |

## 数据、预算和局限

2,383 个 CIF 中 4 对通过结构等价检查，去重后 2,379。新划分 1,903/238/238，未发现识别出的等价结构跨划分。B3 的验证 CE 为 {s["best_val_CE"]:.5f}，独立测试 CE 为 {s["test_CE"]:.5f}。属于仓库附带小规模数据，证据不覆盖 Alex-20 全量复现。C 的 10 个种子是采样批种子，未重复训练 checkpoint。

GPU 用时 {time:.0f} 秒，约 {time/3600:.4f} GPU·h。训练与推理只在授权 GPU0，SLI2Cry 在 compute-2 CPU。先前本项目 CPU 训练尝试保留原日志，以切换 GPU 为停止原因。首个 GPU 启动的路径身份预检在 CUDA 前停下，修正身份核验后执行成功。父结果和基座未写回。

[图检查审计](P15A_checker_reconciliation.md) · [干净基线](P15B_clean_baseline.md) · [统一评价和配对 CI](P15C_rule_constraint.md) · [SHA256](../FILES_SHA256SUMS)。
"""
with (reports/"P15_final_decision.md").open("x") as f:
    f.write(text)
print("complete with NO-GO for additional graph training",time)
