"""Publish complete report tables from verified P30 receipts."""
from collections import defaultdict
from itertools import combinations
from statistics import median
import math

from io30 import A,ARMS,B,D,HERE,MODES,SEEDS,TASKS,csv_out,dump,read,rows

OUT=HERE/"reports"


def f(x,places=3):
    return "—" if x is None else f"{x:.{places}f}"


def table(columns,data):
    line=lambda v:"| "+" | ".join(map(str,v))+" |"
    return "\n".join([line(columns),line(["---"]*len(columns)),*(line(r) for r in data)])


def delta(x,percent=False):
    q=100 if percent else 1
    places=2 if percent else 4
    return f"{q*x['diff']:+.{places}f} [{q*x['ci'][0]:+.{places}f}, {q*x['ci'][1]:+.{places}f}]"


def save(name,body):
    with (OUT/f"P30_{name}.md").open("x") as stream:
        stream.write(body.strip()+"\n")


def ratios(t,b,cut):
    return all(t[k] is not None and b[k] is not None and t[k]>=cut*b[k]
               for k in ("composition_distance","structural_distance"))


def results_a(rec):
    m=rec["metrics"]
    perf=rec["performance"]
    c=rec["contrasts"]
    subs=rec["subgroups"]
    gates=dict(
        structure=c["C2-C0"]["reasonable"]["ci"][0]>0,
        all_seeds=all(subs["C2"][str(s)]["reasonable"]>subs["C0"][str(s)]["reasonable"] for s in SEEDS),
        all_tasks=all(subs["C2"][t]["reasonable"]>=subs["C0"][t]["reasonable"]-5 for t in TASKS),
        throughput=perf["C2"]["q_unique"]>=D["A_validity_guard"]["Q_unique_min_ratio"]*perf["C0"]["q_unique"],
        diversity=ratios(m["C2"],m["C0"],D["A_validity_guard"]["diversity_min_ratio"]),
        exact_mask=read(HERE/"data/mask_gate.json")["pass_gate"],
        workers_no_change=all(not r["discordant_clusters"] for r in read(A/"data/worker_sweep.json")))
    status="GO" if all(gates.values()) else ("CONDITIONAL GO" if gates["structure"] and gates["all_seeds"]
                                           and gates["diversity"] else "STOP")
    report=table(["臂","全请求","词法","解析","原生图","重构","合理","唯一","新颖唯一","平均正文长度",
                  "首 EOS 完成节点闭合","死路","被掩码原 top-1 / 掩码步"],[
        [a,m[a]["requests"],m[a]["syntax"],m[a]["parsed"],m[a]["native"],m[a]["reconstructed"],
         m[a]["reasonable"],m[a]["unique"],m[a]["novel_unique"],f(m[a]["eos_at"],1),
         m[a]["eos_legal"],m[a]["dead"],f"{m[a]['n_blocked']}/{m[a]['n_masked']}"] for a in ARMS])
    comparisons=table(["增量","合理 pp [95% CI]","唯一 pp [95% CI]","提前 EOS pp [95% CI]"],[
        [nom,delta(res["reasonable"],True),delta(res["unique"],True),delta(res["early"],True)]
        for nom,res in c.items()])
    strata=table(["子组","请求/臂","C0 合理/唯一","C1","N1","N2","C2","C3"],[
        [k,subs["C0"][k]["requests"],*[f"{subs[a][k]['reasonable']}/{subs[a][k]['unique']}" for a in ARMS]]
        for k in [*map(str,SEEDS),*TASKS,*(f"{t}:{s}" for t in TASKS for s in SEEDS)]])
    div=table(["臂","元素构成距离","几何—组成组合距离","不同组成数","形成能代理命中","代理 MAE"],[
        [a,f(m[a]["composition_distance"]),f(m[a]["structural_distance"]),len(m[a]["actual_compositions"]),
         f"{m[a]['hits']}/{m[a]['eform_request_denominator']}",f(m[a]["property_mae"])] for a in ARMS])
    save("constrained_decoding_comparison",f"""# P30-A 独立六臂验证

**{status}。** 读出后完整保存六臂 1,800 个请求。冻结 P14 三任务各 100 个同条件槽位，共 9 个任务权重和三个训练种子。每任务权重有 3 个新配对抽样块。每块 11–12，全部解码保持 415 位。主要判定采用合理和合理唯一结构，所有失败留在 300 分母。

{report}

{comparisons}

{strata}

{div}

配对 Bootstrap 在任务、权重、同 RNG 块内重抽请求，10,000 次。区间刻画这些冻结权重下的请求不确定性。唯一率区间使用固定代表样本身份。同一 checkpoint 内按冻结晶系和目标配对，全部臂同用 P28 首 EOS 和 P14 原生重构。形成能代理列仅覆盖两类带该条件的任务，带隙代理未重跑。

[逐请求、训练权重 SHA 与全部重构状态](../../P30_constrained_decoding/runs) · [机器统计](../data/A_statistics.json)
""")
    return dict(status=status,gates=gates)


def performance_a(rec):
    m=rec["metrics"]
    p=rec["performance"]
    receipt=read(A/"data/pipeline_receipt.json")
    bench=rows(A/"data/gpu_parity_timing.csv")
    cpu=read(HERE/"data/mask_gate.json")
    update=read(HERE/"data/append_ablation.json")
    sweep=read(A/"data/worker_sweep.json")
    ph=table(["微基准","同一轨迹 tokens","中位 wall s","检查 ns/token","更新 ns/token",
              "区间复用","LRU 命中"],[
        [v["mode"],v["tokens"],f(median(x["seconds"] for x in v["repeats"])),
         f(median(x["mask_ns"] for x in v["repeats"])/v["tokens"],1),
         f(median(x["update_ns"] for x in v["repeats"])/v["tokens"],1),
         v["repeats"][0]["interval"],v["repeats"][0]["cached"]] for v in cpu["replay_180"]])
    group=defaultdict(list)
    for r in bench:
        group[r["fast"],r["fused"]].append(r)
    as_np=table(["区间/LRU","合并 D2H","中位 GPU wall s","候选计算 wall s","前缀更新 wall s"],[
        [a,b,f(median(float(x["wall_s"]) for x in r)),f(median(float(x["mask_cpu_s"]) for x in r)),
         f(median(float(x["update_cpu_s"]) for x in r))] for (a,b),r in group.items()])
    save("incremental_parser_performance",f"""# 增量状态、候选区间与批量同步

【已直接核查】1,800 条 P16 历史轨迹的 {cpu['prefixes']:,} 个真实前缀逐点与冻结 C2 的 token 集合一致，另过 {cpu['stress_checks']:,} 个边界状态/预算组合。端点覆盖集合、头部、节点、重复边计数和阶段逐步核对。测试包括实际非 C2 前缀与非法路径，静态字段及每条样本各自管理。P28 首 EOS 之后的填充/续写仍作为冻结采样轨迹保留。没有跳过必要的动态合法性检查。

同一 27 条 128-token 轨迹的增量更新＋EOS readiness 与每步全文重放完全一致。增量中位 {f(update['incremental']['median_seconds'],5)} s，每步从头重建中位 {f(update['full_prefix_rebuild']['median_seconds'],5)} s。生产参考 C2 原先已经增量运行，全文重建只用于消融。

{ph}

`types_only` 仅比较词法集合构建后映射到紧凑 ID 的表示成本，原词表类型构造本已冻结。区间编译共享 atom/label 词类，单样本区间与不同样本 LRU 分开计数。此回放的候选堆峰 {cpu['heap_peak_bytes']/2**20:.2f} MiB（tracemalloc），共 {cpu['cache_entries']} 个签名。C2 readiness 的 n 和 covered 比较原本为 O(1)。本版在 image 到 edge 时增量维护位集，缓存只影响候选集合计算时间。

{as_np}

GPU 2×2 消融在三任务代表性两请求块上分别关闭和开启区间/LRU、合并设备→主机读取。全 415 个 ID 和所有冻结 trace 逐项一致。C0 在三任务抽查中完整前向和 KV 路径的 ID 完全相同。优化仍每一步计算同样的 Transformer logits 与采样步骤。GPU 主验证共享 P17 KV 路径，C2 候选编译与批量同步的效应不等于 CPU 重构并发效应。

[CPU 验证和计时](../data/mask_gate.json) · [单步重放消融](../data/append_ablation.json) · [GPU 对照](../../P30_constrained_decoding/data/gpu_parity_timing.csv)
""")
    replay=read(HERE/"data/integrity.json")["worker_endpoint_replay"]
    geometry_check=table(["Workers","共同重构端点","JSON SHA 完全一致","双向几何配对","能量最大绝对差 eV/atom"],[
        [r["workers"],r["common_full_endpoints"],r["exact_endpoint_json"],r["bidirectional_matched"],
         f(r["max_energy_abs_ev_atom"],8)] for r in replay])
    gpu=table(["臂","样本/GPU s","计算 token/GPU s","首 EOS token/GPU s","检查/请求","mask/update s",
               "重构服务 s","匹配 s","峰分配 GiB"],[
        [a,f(p[a]["samples_per_gpu_s"]),f(p[a]["calculated_tokens_per_gpu_s"],0),f(p[a]["useful_tokens_per_gpu_s"],0),
         f(p[a]["checks"]/m[a]["requests"],1),f(p[a]["mask_s"])+"/"+f(p[a]["update_s"]),
         f(m[a]["reconstruct_s"],1),f(m[a]["match_wall_s"],2),f(p[a]["peak_allocated"]/2**30,3)] for a in ARMS])
    sc=table(["Workers","冷启动 s","重构批墙钟 s","匹配 s","核槽利用率","任务平均等候 s",
              "各进程峰 RSS 之和 GiB","合理/唯一","失败重试","请求/s"],[
        [r["workers"],f(r["warming_s"]),f(r["wall_s"]),f(r["matcher_s"]),f(r["cpu_slot_util"]),
         f(r["mean_wait_s"]),f(r["peak_worker_rss_sum_kib"]/2**20),f"{r['reasonable']}/{r['n_unique']}",
         r["retry_count"],f(r["q_requests_per_s"])] for r in sweep])
    wall=table(["臂","24-worker E2E wall s","合理/秒","唯一/秒","唯一/分钟","加权资源时","唯一/资源时"],[
        [a,f(p[a]["pipeline_wall_s"]),f(p[a]["q_valid"]),f(p[a]["q_unique"]),f(60*p[a]["q_unique"]),
         f(p[a]["cost_h"],5),f(p[a]["q_cost"],1)] for a in ARMS])
    tele=rows(A/"logs/gpu_telemetry.csv")
    use=[int(x["utilization"]) for x in tele]
    peak=max(int(x["memory_mib"]) for x in tele)
    save("parallel_throughput",f"""# GPU/CPU 解耦吞吐

【已直接核查】全 1,800 请求端到端用实测 24-worker、有界至多 {receipt['queue_high_water']} 请求的队列。每个臂实际从开始装载权重，到 GPU 生产与 CPU 重构都完成，再加最终结构匹配时长。计时不包含共享冷启动 {receipt['warming_s']:.2f} s，也可从收据单列。每个 Arm 的流水线墙钟来自实测重叠执行，匹配串接在尾部。没有将串行 CPU 服务秒当成墙钟。

{wall}

Q_cost 用臂内 GPU 占用墙钟（含排队和 CPU drain）加 0.01×实耗 CPU core-hour，0.01 是报告的规划归一系数，实际价格和能耗未测。另报独立 GPU 和 CPU 时钟，变更价格可重算。

{gpu}

GPU1 NVML 约 1 Hz 采样 {len(use)} 点，平均利用率 {sum(use)/len(use):.1f}%，峰值显存 {peak} MiB，混合了初始化、解码及等待。平均约束检查以非 ended 的运行中前缀计。语法/图解析、实际重构与前缀掩码更多时钟见机器表。解释瓶颈时同时考察服务总量、是否可并行和卡在主流水线的实测忙碌时间。

## 固定 54 请求复跑

按 C0/C2/C3 各任务、各权重取最小和中位 Candidate ID。每个 worker 数都处理同一批原始 token，保留所有拒绝。冷启动单列，墙钟从任务入队到结束。CPU 利用率为进程 CPU 秒除以 worker 数 × 实际任务墙秒；RSS 为每个执行进程自身峰值加总的上界。

{sc}

{geometry_check}

不同 worker 下的请求状态偏差已逐项保存，全部作业按固定原重构超时记录，未重试个别失败。小轨迹扩展绝对墙钟不等于整批 300 请求倍率。

[24-worker 原始流水线收据](../../P30_constrained_decoding/data/pipeline_receipt.json) · [扫描轨迹和进程数指标](../../P30_constrained_decoding/data/worker_sweep.json) · [GPU 遥测](../../P30_constrained_decoding/logs/gpu_telemetry.csv)
""")


def results_b(rec):
    gen=rec["generation"]
    val=rec["validation"]
    comp=rec["validation_diffs"]
    end=str(D["updates"])
    guard=D["B_guard"]
    heads=[(str(s),a) for s in SEEDS for a in D["B_arms"]]
    gates=dict(better_random=all(comp[f"{s}:S2-S0"]["all"]["diff"]<0 for s in SEEDS),
               better_length=all(comp[f"{s}:S2-S1"]["all"]["diff"]<0 for s in SEEDS),
               pooled_both=all(rec["validation_pooled"][p]["ci"][1]<0 for p in ("S2-S0","S2-S1")),
               hard=all(comp[f"{s}:S2-{a}"]["hard"]["diff"]<0 for s in SEEDS for a in ("S0","S1")),
               sequence=all(val[f"{s}:S2"][end]["all"]["full_nll"]<=
                            val[f"{s}:{a}"][end]["all"]["full_nll"]+guard["full_nll_max_increase"]
                            for s in SEEDS for a in ("S0","S1")),
               premature=all(sum(gen[f"{s}:S2:C0"]["early"] for s in SEEDS)<
                             sum(gen[f"{s}:{a}:C0"]["early"] for s in SEEDS) for a in ("S0","S1")),
               C2=all(gen[f"{s}:S2:C2"]["unique"]>=gen[f"{s}:{a}:C2"]["unique"]-guard["C2_unique_max_loss_pp"]
                      for s in SEEDS for a in ("S0","S1")),
               diversity=all(ratios(gen[f"{s}:S2:C2"],gen[f"{s}:{a}:C2"],guard["diversity_min_ratio"])
                             for s in SEEDS for a in ("S0","S1")))
    has_eos=all(gates[k] for k in ("better_random","better_length","pooled_both","hard","sequence"))
    tractable=all(gates[k] for k in ("premature","C2","diversity"))
    status="GO" if has_eos and tractable else ("CONDITIONAL GO" if has_eos else "STOP")
    t=table(["种子","臂","更新","曝光","真实 token","模型 token","训练活跃 s","含验证和保存 s","峰 GiB"],[
        [s,a,r["updates"],r["exposures"],r["tokens"],r["padded"],f(r["active_s"]),f(r["wall_s"]),
         f(r["peak_allocated"]/2**30)] for s,a in heads for r in (rec["training"][f"{s}:{a}"],)])
    ins=read(HERE/"data/batch_manifest.json")
    first=table(["seed","臂","首轮首四分之一长度","EOS 难度平均","节点数"],[
        [s,a,f(r["first_quartile_mean_length"],2),f(r["first_quartile_mean_score"],4),
         f(r["first_quartile_mean_nodes"],2)] for s,a in heads for r in (ins[s][0]["receipt"][a],)])
    save("curriculum_training_results",f"""# P30-B 训练与预算核对

【已直接核查】三种子三臂、九个训练共完成。Seed 42 三臂先完成相同组、更新数和损失有限性工程门，再按同一合同扩展 43/44。所有数据曝光、精度、优化器、更新表及初始化在种子内匹配。学习率和损失逐 step、验证每 40 步附近且固定 epoch 末统一评估。

{t}

{first}

[原始批次 Manifest](../data/batch_manifest.json) · [三种子模型、训练日志、验证文件](../curriculum/runs) · [Seed 42 工程收据](../curriculum/pilot_gate.json)
""")
    prediction=table(["种子","臂","时点","完整 NLL","终止 NLL","终止 top-1","margin","Brier ×1000",
                      "ECE ×1000","Easy / Medium / Hard EOS NLL"],[
        [s,a,k,f(q["all"]["full_nll"],5),f(q["all"]["eos_nll"],5),f(q["all"]["eos_top1"],4),
         f(q["all"]["margin"],4),f(1000*q["all"]["brier"],5),f(1000*q["all"]["ece"],5),
         "/".join(f(q[b]["eos_nll"],4) for b in ("easy","medium","hard"))]
        for s,a in heads for k,q in val[f"{s}:{a}"].items()])
    save("eos_prediction_analysis",f"""# Teacher forcing 的 EOS 能力曲线

【已直接核查】238 个固定验证晶体，每条包含一个真正 EOS。正文与首 EOS 算序列 NLL，排除 padding。终止 margin 是真 EOS 位置对最强非 EOS logit 的差。Brier 与 10 槽 ECE 基于未填充的所有位置二元 EOS 事件，可反映过早预测；终止阳性子集 Brier 单独存机器表。按 OOF 的 train 阈值划成难度三组。

{prediction}

[逐组验证和统计](../data/B_statistics.json)
""")
    per_seed=table(["seed","比较","终止 NLL Δ [95% CI]","Hard Δ [95% CI]","C0 过早 EOS Δ [pp]",
                    "C2 合理唯一 Δ [pp]"],[
        [s,a+"−"+b,delta(comp[f"{s}:{a}-{b}"]["all"]),delta(comp[f"{s}:{a}-{b}"]["hard"]),
         delta(rec["generation_diffs"][f"{s}:{a}-{b}:C0"]["early"],True),
         delta(rec["generation_diffs"][f"{s}:{a}-{b}:C2"]["unique"],True)]
        for s in SEEDS for a,b in (("S2","S1"),("S2","S0"),("S1","S0"))])
    pool=table(["比较","三种子固定效应 Δ NLL [95% CI]"],[(k,delta(x)) for k,x in rec["validation_pooled"].items()])
    save("seed_stability",f"""# EOS 难度课程分训练种子判定

{per_seed}

{pool}

【由数据推断】验证区间按晶体组配对重抽。合并先对同一验证组的三个训练种子求差平均。生成区间按每个训练模型下的共享采样块配对，固定结构去重代表样本。每个训练日程只有三个种子，不能把 100 请求当作 100 个训练重复。三种子 EOS 预测与 C0 提前终止及 C2 唯一结构使用独立判定口径。

[全部差异](../data/B_statistics.json)
""")
    g=table(["seed","臂","解码","语法/解析/图","重构","合理","唯一","过早 EOS","合法 EOS",
             "均长度","C2 掩码步/屏蔽 EOS","形成能代理 MAE","命中/全部","命中/合理","GPU 秒","CPU 解析/重构秒",
             "唯一/串行服务分"],[
        [s,a,m,f"{q['syntax']}/{q['parsed']}/{q['native']}",q["reconstructed"],q["reasonable"],q["unique"],q["early"],
         q["eos_legal"],f(q["eos_at"],1),f"{q['n_masked']}/{q['eos_rejected']}",f(q["property_mae"],4),
         f"{q['hits']}/100",f"{q['hits']}/{q['eform_reasonable_denominator']}",f(q["gpu_s"]),
         f(q["parser_s"])+"/"+f(q["reconstruct_s"]),f(q["unique_per_serial_service_min"])]
        for s,a in heads for m in MODES for q in (gen[f"{s}:{a}:{m}"],)])
    meter=read(B/"cpu_receipt.json")
    wall=table(["seed","臂","CPU 24-worker 并行墙钟 s"],[(r["seed"],r["model_arm"],f(r["cpu_wall_s"])) for r in meter["arms"]])
    save("C0_C2_generation_results",f"""# P30-B 课程后 C0/C2 完整生成

【已直接核查】共 1,800 请求，每 seed×臂×解码 100，10 个配对批。所有目标固定为 −1 eV/atom，命中半宽 0.35。合理分母使用冻结几何护栏。C0 提前 EOS 定义为首 EOS 处尚未以完整边覆盖所有节点，包含未进入完整边状态；缺 EOS 单列于逐条数据。C2 执行同一语法与预算、同样的首 EOS 读出。物性 MAE 为合理且有 P0 输出的子集。形成能是代理。

{g}

{wall}

GPU 推理和 CPU 后处理重叠调度，不把并行时长均摊给 C0/C2。各解码分别报串行服务单位速率，24-worker 实际墙钟在臂内两解码合计实测。

[全部逐请求与端点](../curriculum/runs) · [统计](../data/B_statistics.json)
""")
    d=table(["seed","臂","解码","唯一/合理","训练外唯一/全部","元素距离","结构距离"],[
        [s,a,m,f"{q['unique']}/{q['reasonable']}",f"{q['novel_unique']}/100",f(q["composition_distance"]),
         f(q["structural_distance"])] for s,a in heads for m in MODES for q in (gen[f"{s}:{a}:{m}"],)])
    size_match=read(HERE/"data/A_diversity_size_matched.json")
    shape=size_match["reference"]
    pm=size_match["C2_downsampled"]
    save("diversity_analysis",f"""# 结构多样性、唯一性、新颖性

【已直接核查】P30 两方向均在冻结容差 ltol=.2、stol=.3、angle_tol=5 下双向去重，按约化组成建桶。P14 本地训练库 1,903 个 P26 A-train CIF 作为新颖性参照。元素集合 Jaccard 在合理端点间比较，三维多样性为按 P28 周期径向分布、元素比例、每原子体积加权的距离，按唯一结构对计算。重复量与距离分开解释。

{d}

【由数据推断】A 中 C0/C2 的结构距离分别为 {shape['C0']['components'][-1]:.4f}/{shape['C2']['components'][-1]:.4f}，构成和体积距离变化较小，主要差额来自 RDF 距离 {shape['C0']['components'][0]:.4f} 降至 {shape['C2']['components'][0]:.4f}。按 C0 的任务和训练种子配额，从 C2 的唯一端点等量抽取 {pm['count']} 个端点，2,000 次几何距离中位 {pm['median'][-1]:.4f}，经验范围 [{pm['empirical_range'][-1][0]:.4f}, {pm['empirical_range'][-1][1]:.4f}]。这是事后描述性复核，未改变 90% 门槛。C2 的端点原子数中位 {shape['C2']['size_median']:.0f} 对 C0 的 {shape['C0']['size_median']:.0f}，两种策略筛出的结构组成及几何分布不同。指纹距离描述几何集中程度，结合绝对唯一数一起判断。

A 的六臂结果见独立解码报告。相同晶体多次出现仍是不同请求，但只记首个合理唯一代表。未成功重构的请求留在全体分母。

[A 汇总](P30_constrained_decoding_comparison.md) · [A 等量复核](../data/A_diversity_size_matched.json) · [B 逐臂分布](../data/B_statistics.json)
""")
    return dict(status=status,gates=gates)


def main():
    a=read(HERE/"data/A_statistics.json")
    b=read(HERE/"data/B_statistics.json")
    ad=results_a(a)
    performance_a(a)
    bd=results_b(b)
    a_gpu=read(A/"data/pipeline_receipt.json")
    b_gpu=read(B/"receipt.json")
    vals=[]
    for key,v in a["metrics"].items():
        vals.append(dict(route="A",model="P14",seed="42/43/44",decoder=key,
           **{k:v[k] for k in ("requests","reasonable","unique","novel_unique","early","hits","property_mae","composition_distance","structural_distance")},
           gpu_s=a["performance"][key]["gpu_generation_s"],cpu_work_s=v["cpu_process_s"]))
    for key,v in b["generation"].items():
        seed,arm,dec=key.split(":")
        vals.append(dict(route="B",model=arm,seed=seed,decoder=dec,**{k:v[k] for k in
                    ("requests","reasonable","unique","novel_unique","early","hits","property_mae","composition_distance","structural_distance")},
                    gpu_s=v["gpu_s"],cpu_work_s=v["cpu_process_s"]))
    csv_out(OUT/"P30_experiment_summary.csv",vals)
    dump(HERE/"data/decision.json",dict(A=ad,B=bd,joint_executed=False,
         gpu_hours_successful=(a_gpu["cuda_seconds"]+b_gpu["cuda_seconds"])/3600))
    print("P30 decisions",ad,bd,flush=True)

if __name__=="__main__":
    main()
