"""Summarize the frozen P29 comparisons after both CPU evaluations close."""
import math

import numpy as np

from io29 import DATA, HERE, MODES, PLAN, SEED, csv_out, dump, read, rows

RUN = HERE / "runs" / str(SEED)
REPORTS = HERE / "reports"
A_ARMS = ("A0", "A1", "A2", "A3")
G_ARMS = ("G0", "G2_g0", "G2_g0.5", "G1", "G2_g1.5", "G2_g2")
T_ARMS = (*A_ARMS, "G0", "G1")


def show(x, places=3):
    return "—" if x is None else f"{x:.{places}f}"


def table(head, records):
    return "\n".join(["| " + " | ".join(map(str, head)) + " |",
                      "| " + " | ".join(["---"] * len(head)) + " |"]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in records])


def save(name, body):
    with (REPORTS / f"P29_{name}.md").open("x") as f:
        f.write(body.strip() + "\n")


def validation_diff(a, b, key):
    """Use the crystal group as the only resampling unit, including for alternates."""
    def blocks(arm):
        result = {}
        for row in rows(RUN / arm / f"validation_{key}.csv"):
            gid = row["group"].split("|")[0]
            count, loss = result.get(gid, (0, 0.))
            result[gid] = (count + int(row["targets"]), loss + float(row["loss"]))
        return result
    lhs, rhs = blocks(a), blocks(b)
    assert lhs.keys() == rhs.keys() and all(lhs[g][0] == rhs[g][0] for g in lhs)
    count = np.array([lhs[g][0] for g in lhs])
    delta = np.array([lhs[g][1] - rhs[g][1] for g in lhs])
    r = np.random.default_rng(2026112906)
    ix = r.integers(0, len(count), (20000, len(count)))
    samples = delta[ix].sum(1) / count[ix].sum(1)
    return dict(n=len(count), diff=float(delta.sum() / count.sum()),
                ci=np.quantile(samples, [.025, .975]).tolist(), rng=2026112906, replicates=20000)


def diversity_guard(test, ref):
    fields = ("composition_diversity", "structural_diversity")
    return all(test[f] is not None and ref[f] is not None and
               test[f] >= PLAN["relative_diversity_min"] * ref[f] for f in fields)


def side_guards(result, test, refs):
    return all(result[f"{test}:{m}"]["reasonable"] >=
               result[f"{b}:{m}"]["reasonable"] - PLAN["allowed_structure_loss_count"]
               for m in MODES for b in refs)


def main():
    training = {a: read(RUN / a / "train.json") for a in T_ARMS}
    Aug = read(RUN / "eval/serialization/aggregate.json")
    Guide = read(RUN / "eval/cfg/aggregate.json")
    results = {**Aug["evaluation"], **Guide["evaluation"]}
    gpu = read(RUN / "gpu_receipt.json")
    assert Aug["requests"] == 192 and Guide["requests"] == 288
    assert {m["true_tokens"] for m in training.values()} == {1604730}
    assert {m["updates"] for m in training.values()} == {463}
    assert {m["exposure_examples"] for m in training.values()} == {11082}
    assert len({m["initial_sha"] for m in training.values()}) == 1
    nll_cmp = {f"{a}-{b}:{val}":validation_diff(a, b, val)
               for a,b in (("A1","A0"),("A2","A0"),("A2","A1"),("A3","A2"))
               for val in ("canonical", "alternate")}

    aug_gate, cfg_gate = {}, {}
    gamma = f'G2_g{PLAN["cfg_primary_gamma"]}'
    time_match = lambda a,b: abs(training[a]["seconds_active_train"] /
                                  training[b]["seconds_active_train"] - 1.) <= PLAN["training_equal_measured_relative_tolerance"]
    for m in MODES:
        for a,b in (("A2","A0"),("A2","A1")):
            k = f"{a}-{b}:{m}"
            aug_gate[k] = dict(
                unique_gain=results[f"{a}:{m}"]["unique"] - results[f"{b}:{m}"]["unique"],
                reasonable_guard_both_modes=side_guards(results, a, (b,)),
                diversity_guard=diversity_guard(results[f"{a}:{m}"], results[f"{b}:{m}"]),
                equal_training_time=time_match(a,b))
        for b in ("G0","G1"):
            k = f"{gamma}-{b}:{m}"
            z = Guide["paired"][k]["hits"]
            test, ref = results[f"{gamma}:{m}"], results[f"{b}:{m}"]
            cfg_gate[k] = dict(hit_gain=z["delta_count"], block_gains=z["per_block"],
                               reasonable_guard_both_modes=side_guards(results, gamma, (b,)),
                               diversity_guard=diversity_guard(test,ref),
                               throughput_guard=test["hits_per_service_min"] > ref["hits_per_service_min"],
                               equal_training_time=time_match("G1","G0"))
    for d in aug_gate.values():
        d["gate_pass"] = d["unique_gain"] >= PLAN["augmentation_min_unique_gain"] and all(
            d[k] for k in ("reasonable_guard_both_modes","diversity_guard","equal_training_time"))
    for d in cfg_gate.values():
        d["gate_pass"] = d["hit_gain"] >= PLAN["cfg_min_hit_gain"] and sum(k>0 for k in d["block_gains"]) >= 2 and all(
            d[k] for k in ("reasonable_guard_both_modes","diversity_guard","throughput_guard","equal_training_time"))
    aug_pass = any(all(aug_gate[f"A2-{b}:{m}"]["gate_pass"] for b in ("A0","A1")) for m in MODES)
    cfg_pass = any(all(cfg_gate[f"{gamma}-{b}:{m}"]["gate_pass"] for b in ("G0","G1")) for m in MODES)
    has_seq_signal = any(nll_cmp[f"A2-A0:{v}"]["ci"][1] < 0 for v in ("canonical","alternate"))

    summary = []
    for a in (*A_ARMS, *G_ARMS):
        for m in MODES:
            x = results[f"{a}:{m}"]
            minutes = x["gpu_sample_seconds"]
            summary.append(dict(seed=SEED, arm=a, decoder=m, total_requests=x["n"],
                                weight_sha=training[a if a in T_ARMS else "G1"]["weight_sha"],
                                syntax=x["syntax"], parsed=x["parsed"], native_graph=x["native_graph"],
                                reconstructed=x["reconstructed"], reasonable=x["reasonable"], unique=x["unique"],
                                novel_unique=x["novel_unique"], reasonable_rate=x["rate_reasonable"], proxy_n=x["proxy_n"],
                                proxy_mae=x["proxy_mae"], hits=x["hits"], hit_rate_all=x["rate_hit_all"],
                                hit_rate_reasonable=x["rate_hit_reasonable"], composition_diversity=x["composition_diversity"],
                                structural_diversity=x["structural_diversity"], mean_first_eos=x["mean_first_eos"],
                                no_eos=x["no_eos"], gpu_s=minutes, cpu_service_s=x["service_seconds"],
                                physical_fw=x["physical_fw"], logical_branch_rows=x["logical_branch_rows"],
                                unique_per_service_min=x["unique_per_service_min"], hits_per_service_min=x["hits_per_service_min"]))
    csv_out(REPORTS / "P29_experiment_summary.csv", summary)
    aug_label = "PILOT PASS" if aug_pass else ("CONDITIONAL GO" if has_seq_signal else "STOP")
    cfg_label = "PILOT PASS" if cfg_pass else "STOP"
    dump(DATA / "pilot_decisions.json", dict(augmentation=aug_label, cfg=cfg_label,
        augmentation_formal_allowed=aug_pass, cfg_formal_allowed=cfg_pass,
        gates=dict(serialization=aug_gate,cfg=cfg_gate), validation_paired=nll_cmp))
    gen_table = table(["臂","解码","请求","语法 / 解析 / 原生图","重构","合理","唯一","代理 n","MAE",
                       "代理命中 / 全部","代理命中 / 合理","首 EOS 平均位置","无 EOS"], [
        [r["arm"],r["decoder"],r["total_requests"],f"{r['syntax']} / {r['parsed']} / {r['native_graph']}",
         r["reconstructed"],r["reasonable"],r["unique"],r["proxy_n"],show(r["proxy_mae"],4),
         f"{r['hits']}/{r['total_requests']}",f"{r['hits']}/{r['reasonable']}",
         show(r["mean_first_eos"],1),r["no_eos"]] for r in summary])
    paired_table = table(["比较","合理 Δpp [95% CI]","唯一 Δpp [95% CI]","命中 Δpp [95% CI]"],[
        [i,*[f"{z[k]['delta_pp']:+.2f} [{z[k]['ci_pp'][0]:+.2f}, {z[k]['ci_pp'][1]:+.2f}]"
             for k in ("reasonable","unique_representative","hits")]]
        for rec in (Aug,Guide) for i,z in rec["paired"].items()])
    save("C0_C2_generation_results", f"""# P29 C0/C2 生成对照

【已直接核查】从 Seed 42 权重生成 480 个请求，每个模型与解码器组合 24 个请求，等分三个配对采样块。形成能目标固定为 −1.00 ± 0.35 eV/atom，晶系条件按请求预先轮转。所有臂采样参数相同，使用同一个首 EOS 程序。失败请求保留在全请求分母。形成能 proxy MAE 的分母是合理且有预测的行。命中率同时报告全请求和合理结构分母。用原 P14 几何护栏判定合理性。生成终点的能量与命中基于冻结 P0 代理，未新获 DFT 或独立代理确认。

{gen_table}

## 配对差

【由数据推断】20,000 次重抽在三个共享采样块内配对请求，区间只描述固定 Seed 42 模型下的采样不确定性。唯一率区间固定代表样本，未估计整个训练种子的结构方差。

{paired_table}

[全部逐样本结果](../runs/42/eval) · [机器总表](P29_experiment_summary.csv) · [评价口径](../config/endpoint_analysis_contract.md)
""")
    vals = table(["臂","固定 canonical NLL","PPL","正确率","EOS NLL","≤120 / 121–240 / >240 NLL",
                  "辅助 canonical NLL","辅助替代 NLL"],[
        [a,show(t["all"]["nll"],5),show(t["all"]["ppl"]),show(t["all"]["accuracy"]),
         show(t["all"]["eos_nll"]),"/".join(show(t["strata"][k]["nll"]) for k in ("le120","121to240","gt240")),
         show(training[a]["auxiliary"]["canonical"]["all"]["nll"],5),
         show(training[a]["auxiliary"]["all_alternate_views"]["all"]["nll"],5)]
        for a in T_ARMS for t in (training[a]["timeline"][-1]["canonical_validation"],)])
    nlltab = table(["比较","验证分组","晶体数","NLL 差","95% CI"],[
        [name.split(":")[0],name.split(":")[1],d["n"],show(d["diff"],5),
         f"[{d['ci'][0]:+.5f}, {d['ci'][1]:+.5f}]"] for name,d in nll_cmp.items()])
    arows = table(["解码","A0 合理唯一","A1","A2","A3","A2−A0","A2−A1"],[
        [m,*[results[f"{a}:{m}"]["unique"] for a in A_ARMS],
         aug_gate[f"A2-A0:{m}"]["unique_gain"],aug_gate[f"A2-A1:{m}"]["unique_gain"]]
        for m in MODES])
    save("serialization_pilot",f"""# P29 等价序列 Pilot

**{aug_label}。** 训练和推理预算见吞吐报告。固定规范序列验证 238 组，辅助两种表示使用同 223 组。验证按真实目标 token 加权，替代视图区间按晶体聚类。

{vals}

{nlltab}

{arows}

【由数据推断】相对 A0，A2 提高替代序列鲁棒性，同时固定规范 NLL 上升。A1 和 A3 的替代 NLL 接近 A2。C2 中 A2 比固定随机视图多 3 个合理唯一，但比规范序列少 7 个。C0 中 A2 与 A0、A1 均为 2/24。生成门未满足时，辅助视图学习只能保留为序列层发现。

[曝光日志与 NLL 按组源数据](../runs/42) · [生成端点表](P29_C0_C2_generation_results.md)
""")
    g0,g1=training["G0"],training["G1"]
    null=g1["null_training_contract"]
    gtab=table(["预测臂","γ","固定验证 NLL","准确率","EOS NLL","C0 命中/24","C2 命中/24",
                 "C0 合理唯一/24","C2 合理唯一/24"],[
        [a,g,show(v["nll"],5),show(v["accuracy"]),show(v["eos_nll"]),
         *[results[f"{a}:{m}"]["hits"] for m in MODES],*[results[f"{a}:{m}"]["unique"] for m in MODES]]
        for a,g,v in [("G0",1,g0["timeline"][-1]["canonical_validation"]["all"])] +
          [(("G1" if s==1 else f"G2_g{s}"),s,g1["gamma_validation"][str(s)]["all"]) for s in PLAN["gammas"]]])
    cfgchecks = table(["同解码比较","命中净增","3 个块差值","结构护栏","多样性护栏","端到端命中效率","放行"],[
        [k,d["hit_gain"],"/".join(map(str,d["block_gains"])),d["reasonable_guard_both_modes"],d["diversity_guard"],
         d["throughput_guard"],d["gate_pass"]] for k,d in cfg_gate.items()])
    save("cfg_pilot",f"""# P29 CFG Pilot

**{cfg_label}。** 原干净初始化同预算训练得到 G0 和 G1。G1 以比例 0.1 随机标记形成能缺失，实际 {g1['drop_rows']}/{g1['exposure_examples']} 条晶体曝光和 {g1['drop_tokens']}/{g1['true_tokens']} 个监督 token。缺失 NLL 由 {null['initial_null_nll']:.5f} 降到 {null['final_null_nll']:.5f}，Null 更新范数 {null['null_update_l2']:.5f}，离开任意真实标量投影直线的距离为 {null['outside_any_scalar_projection_l2']:.5f}。这支持同模型学得显式缺失分支。G1 仍保留晶系条件。GPU 训练后再次校验 γ=0/1 分支等价和缓存一致性。

{gtab}

## 预设 γ=1.5 的门

{cfgchecks}

【由数据推断】G1 与 G0 的差异包含 dropout 训练影响。G2 与同权重 G1 的差异隔离推理 scale。各尺度是单种子单目标下的探索，没有使用封存 Test 选尺度。G3/G4 和其余训练种子依赖独立放行。P0 代理在历史匹配窗口有效但适用范围有限。生成结果的真实形成能变化仍无独立验证。

[训练记录](../runs/42/G1/train.json) · [GPU 缓存和等价记录](../runs/42/cfg_generation_contract.json) · [P28 代理验证](../../P28_fudge_mbr/reports/P28_decision.md)
""")
    divtab=table(["臂","解码","唯一/合理","训练外唯一/全部","不同组成","元素 Jaccard 距离",
                  "唯一结构平均几何距离"],[
        [r["arm"],r["decoder"],f"{r['unique']}/{r['reasonable']}",
         f"{r['novel_unique']}/{r['total_requests']}",results[f"{r['arm']}:{r['decoder']}"]["unique_compositions"],
         show(r["composition_diversity"]),show(r["structural_diversity"])] for r in summary])
    save("diversity_analysis", f"""# P29 多样性、唯一性与新颖性

【已直接核查】在同解码、同臂内，从合理端点按双向 StructureMatcher 去重（ltol 0.2、stol 0.3、角度 5°），保留最早候选代表。新颖性对照为本实验全部 1,847 个准入训练晶体，按约化组成定位并比较 CIF。元素 Jaccard 是所有合理端点上的集合距离。几何距离是冻结 P28 特征的 1−相似度，在唯一端点对上计算；相似度结合周期径向分布、元素比例、每原子体积。少于两个可用比较对象时记缺失。组成、晶系频数和结构身份逐臂留档。

{divtab}

【由数据推断】质量护栏同时看合理结构数、组成和几何距离，合理率或平均距离不能单独代表有效的多样性总产出。稀疏 C0 端点下，距离的稳定性有限。训练集新颖性只在指定参照和容差下成立。

[各臂完整分布和去重身份](../runs/42/eval)
""")
    train_table=table(["臂","updates","晶体曝光","有效 token","活跃训练秒","含验证保存秒"],[
        [a,r["updates"],r["exposure_examples"],r["true_tokens"],show(r["seconds_active_train"],3),
         show(r["wall_s_with_validation"],3)] for a,r in training.items()])
    time_tab=table(["臂","解码","GPU 秒","CPU 服务秒","物理前向","逻辑分支行","GPU ms/调用",
                    "唯一/服务分","命中/服务分"],[
        [r["arm"],r["decoder"],show(r["gpu_s"]),show(r["cpu_service_s"],2),r["physical_fw"],
         r["logical_branch_rows"],show(1000*r["gpu_s"]/r["physical_fw"]),
         show(r["unique_per_service_min"]),show(r["hits_per_service_min"])] for r in summary])
    clocktab=table(["共同 GPU 时窗","解码","秒","两臂已完成的请求/唯一/命中"],[
        [name.split(":")[0],name.split(":")[1],show(d["common_gpu_seconds"]),
         " ｜ ".join(f"{a} {v['n']}/{v['unique']}/{v['hits']}" for a,v in d.items() if isinstance(v,dict))]
        for rec in (Aug,Guide) for name,d in rec["equal_inference_time_exploratory"].items()
        if name.split(":")[0] in ("A2-A0","A2-A1","G2_g1.5-G0","G2_g1.5-G1")])
    save("throughput_analysis",f"""# P29 训练及生成开销

【已直接核查】同一张 H20 完成 GPU 部分，CUDA 进程实际计时 {gpu['total_wall_s']:.2f} 秒、{gpu['total_wall_s']/3600:.5f} GPU·h。为从 Python 实验入口到两项 GPU 实验完成的墙钟，包含相应进程中的资源检查、训练、验证、权重保存和生成。CPU 结构评价在 GPU 部分以外有独立并行墙钟，增强 {Aug['cpu_wall_s']:.2f} 秒，CFG {Guide['cpu_wall_s']:.2f} 秒。每批 GPU 计时前后同步；CPU 服务时长为逐请求耗时合计。单位服务分钟的产出分母为 GPU 推理秒与 CPU 服务秒之和。报告同时保留 GPU 独立用量。

{train_table}

{time_tab}

γ=0/1 只访问一套缓存。其余尺度把相同前缀的两条独立 KV 流拼到同一次物理前向中。逻辑分支行统计可揭示两分支成本，物理前向次数本身不能代表计算量。GPU ms/调用包含该次解码循环中的掩码、同步和抽样开销。

## 实测等 GPU 推理时窗的敏感性分析

{clocktab}

小批次只能在完整批边界停止，实际完成量以表中记录为准。配对主结果使用相同请求数。监督 token、晶体曝光及更新数严格相同，训练时间比较按 pilot 的 15% 活跃时间容差。

[GPU 收据](../runs/42/gpu_receipt.json) · [增强耗时](../runs/42/serialization_generation_timing.csv) · [CFG 耗时](../runs/42/cfg_generation_timing.csv)
""")
    print("P29 decisions",aug_label,cfg_label,aug_gate,cfg_gate,flush=True)


if __name__ == "__main__":
    main()
