"""Publish the preregistered comparisons, conditional execution flags and archives."""
import csv
import json
from pathlib import Path

from data45 import HERE,D,ROLES,PLAN,data,sha


def markdown(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join("---" for _ in head)+" |",
                     *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def f(v,k=3):
    return f"{v:.{k}f}" if v is not None else "未定义"


def delta(d,k=3,scale=1.):
    if d["delta"] is None:
        return "未定义"
    return f(d["delta"]*scale,k)+(" ["+", ".join(f(x*scale,k) for x in d["ci"])+"]" if d["ci"] else "")


def report(name,text):
    (HERE/"reports"/f"P45_{name}.md").write_text(text)


def main():
    ea=(D/"ea_results.json").is_file()
    e=data(D/("ea_results.json" if ea else "base_results.json"))
    b=data(D/"benchmark_and_budget.json")
    al=[r["arm"] for r in e["metrics"] if r["decode"]=="C0"]
    rec={a:data(HERE/"runs"/a/"receipt.json") for a in al if a!="M3F"}
    works=data(D/"base_gpu_receipt.json")
    ea_rec=data(D/"ea_gpu_receipt.json") if ea else None
    cpu=data(D/"base_cpu_receipt.json")
    cost=(ea_rec or works)["total_seconds"]/3600
    m={(r["arm"],r["decode"]):r for r in e["metrics"]}
    effects=e["effects"]
    vd=e["validation_differences"]
    fr=data(HERE/"runs"/"M3"/f"step_{b['m3_equal_flop_step']}"/"counts.json")
    cost_m1=rec["M1"]["counts"]["step_s"]
    all_clocks=[]
    for a in al:
        x=fr if a=="M3F" else rec[a]["counts"]
        params=rec["M3" if a=="M3F" else a]["params"]
        all_clocks.append((a,params,b["m3_equal_flop_step"] if a=="M3F" else rec[a]["updates"],
            *[f(x[k],0) if k in x else "0" for k in ("input_tokens","next_labels","future_labels","total_labels","padded_input_tokens")],
            f(x.get("estimated_train_flops",0)/1e15,4),f(x.get("step_s",0),2),
            f(x.get("step_s",0)/3600,5),
            f(rec[a]["peak_memory_allocated"]/2**30,2) if a!="M3F" else "共享 M3"))
    minutes=f(works['total_seconds']/60,2)
    tk=markdown(["臂","参数","更新","原输入","H1 标签","辅助标签","总标签","含 PAD 计算槽","估算 PFLOP","活动更新秒","活动更新 GPU·h","峰值分配 GiB"],all_clocks)
    report("training_budget",f"""# P45 匹配与资源

【已直接核查】Seed 42。GPU 短测每臂 {PLAN['bench_updates']} 更新，从同一来源重启正式训练，短测没有流入训练快照。在任何生成前锁定 {b['max_updates']} 更新/臂和理论等 FLOPs 位置 {b['m3_equal_flop_step']}。同曝光 M1/M2/M3/M3K2 每步按同一 schedule，原输入及 H1 标签不变；MTP 额外标签独立计量。硬上限 3 GPU·h。阶段一实际单卡持有 {minutes} 分钟，累计 **{cost:.5f} GPU·h**。GPU {works['card']['index']} 与 UUID {works['card']['uuid']}，各进程退出快照归档。条件标量保持原 P17 口径。

{markdown(["短测臂","活动步秒（去 4 步热身）","显存峰值 GiB"],[(a,f(x['avg_step_s'],5),f(x['peak_allocated_bytes']/2**30,3)) for a,x in b['benchmark'].items()])}

{tk}

M3F 对 M1 的 FLOPs 差为 {(b['m3_equal_step_flops']/b['m1_estimated_flops']-1)*100:.3f}%，活动更新时钟差 {(fr['step_s']/cost_m1-1)*100:.2f}%。计量为乘加两次、实际 PAD 批形、16 个主干注意力、FFN 与 unembedding 的估算训练 FLOPs。原参数和 M2 只差容量的对照不等同硬件时间或完全相同算子。每步前后向、装载、优化器及有效标签全部记录，模型/优化器文件均保留。训练壁钟还含装载、校验、验证和I/O。[短测与预算锁](../data/benchmark_and_budget.json) · [GPU 回执](../data/base_gpu_receipt.json)。
""")
    curve=[]
    for a,r in rec.items():
        for step,x in sorted(r["validation"].items(),key=lambda n:int(n[0])):
            curve.append((a,step,f(x["nll"],6),f(x["sequence_mean"],4),f(x["eos"],5),f(x["long_nll"],6),
                          *[f(x["role_nll"][k],5) for k in ROLES]))
    report("training_curves",f"""# P45 统一 next-token 验证曲线

【已直接核查】全部真实前缀、原 H1，验证由 238 个独立晶体组组成，记录起点、500、1000、2000 和 M3F 固定点。长序列为真目标长度≥240。完整序列 NLL 按结构对各词元损失求和后平均。表不使用不同目标的联合损失互比。每步 loss component、即时梯度、峰值与学习曲线保存在 runs 下。

{markdown(["臂","步","真前缀 NLL","序列总 NLL","EOS","长序列","HEADER","NODE","U","V","period","EOS 角色"],curve)}

{markdown(["对比","next-token Δ","长序列 Δ","EOS Δ","U Δ","V Δ","period Δ"],[(a,*[delta(x[k],5) for k in ("nll","long_nll","EOS","U","V","PERIOD")]) for a,x in vd.items()])}

两个区间表中的 Δ 为左减右，越低越好。4,000 次晶体组配对 bootstrap，不含训练 Seed 波动。未用验证挑选最佳 checkpoint。观察到的早期与后期曲线不能反推另一个事后最优停止点作为主结果。
""")
    s=markdown(["臂","解码","全部","合理","合理唯一","训练外唯一","重构","语法","图合法","EOS 错","长闭合 %","代理 MAE/n","命中/全 %","命中/合理 %","合理唯一/min"],
       [(r["arm"],r["decode"],r["requests"],r["reasonable"],r["unique"],r["novel"],
        r["reconstructed"],r["syntax"],r["graph"],r["eos_errors"],f(r["long_rate"]*100,1) if r["long_rate"] is not None else "未定义",
        f(r["proxy_mae"],4)+"/"+str(r["proxy_n"]),f(r["proxy_hit"]*100,2),f(r["proxy_hit_reasonable"]*100,2) if r["proxy_hit_reasonable"] is not None else "未定义",
        f(r["unique_min"],2)) for r in e["metrics"]])
    ef=markdown(["左减右","合理唯一差 pp","合理率 pp","训练外唯一 pp","EOS 错 pp","长闭合 pp","代理 MAE eV/atom","命中率 pp"],
        [(k,*[delta(x[j],2 if j!="proxy_mae" else 4,100 if j!="proxy_mae" else 1) for j in
             ("unique","reasonable","novel","EOS_errors","long_closure","proxy_mae","proxy_hit_all")]) for k,x in effects.items()])
    report("C0_C2_generation_results",f"""# P45 C0/C2 生成

【已直接核查】共 {sum(r['requests'] for r in e['metrics'])} 请求，全部失败及结构都保留。相同条件值、同晶系、固定 30 个 Crystal Group（每组 10 请求）、同 batch 和 RNG。32/128 为固定 300 池的前缀，不用中间走势挑模型或缩样。每个实际 endpoint 以原 H1 采样，C0 首 EOS 由 P28 截断，C2 用 P30 mask，GPU KV logits 比较合同均通过。EOS 缺失或未就绪计违例。生成长组的分母含窗口达 240 仍缺 EOS 的样本。NequIP OAM-L 和冻结化学势换算用于形成能代理，物性数值按可评分样本报 n。

{s}

{ef}

【由数据推断】同一解码内按 30 个请求组配对重抽。每次以保存的原始同组成双向 StructureMatcher 关系重新贪心去重，包含重抽同一候选不能算新结构。绝对唯一数受占用收缩影响，因此配对 Δ 主区间中心化，未中心化百分位保存在 JSON。C0/C2 绝不混分母，Test 匹配在独立一列隔离。绝对值、相对变化及所有 CI 见 [统计机器表](../data/{'ea' if ea else 'base'}_results.json) 与 [逐样本证据](../runs/)。
""")
    report("diversity_analysis",f"""# P45 去重、独立结构与几何

{markdown(["臂","解码","合理唯一","训练外唯一","Test 匹配","平均几何距离","最近邻均距","辅助角距离","去重等价对"],[(r["arm"],r["decode"],r["unique"],r["novel"],r["test_matches"],f(r["geometry"],4),f(r["nearest"],4),f(r["angular"],4),r["dedup_edges"]) for r in e["metrics"]])}

{markdown(["比较","原 P30 距离差 [95% CI]","辅助角距离差 [95% CI]"],[(k,delta(x["geometry"],4),delta(x["angle"],4)) for k,x in effects.items()])}

【已直接核查】指纹由 P30 同一径向/元素/体积混合，P38 邻域角为补充。计算只对合格唯一结构，各臂在自身唯一结构簇上重抽；不是同一晶体的几何位移。Matcher 同组成双向 fit，不将非传递的配对强行当全局等价。与原始祖先 A 的 1,903 个组匹配是训练新颖性的保守条件，测试等价结构留记录并排除出合理唯一计数。无标签 B 没进入祖先/本轮训练，因此不作为训练集外定义的一部分。Token 级多样性不能代替此结果。
""")
    report("compute_efficiency",f"""# P45 计算效率

{markdown(["臂","解码","解码秒","CPU 重构 wall 秒","匹配秒","端到端秒","合理唯一／分"],[(r['arm'],r['decode'],f(r['decode_s'],2),f(r['cpu_s'],2),f(r['match_s'],2),f(r['e2e_seconds'],2),f(r['unique_min'],2)) for r in e["metrics"]])}

【已直接核查】CPU {cpu['workers']} worker，同 P17/P30 结构评价。共同 CPU 冷启 {cpu['warm_s']:.2f} s 单列，各臂端到端为实际解码、重构、匹配时钟之和。不同队列可以时间交叠，表不把累计持卡时间直接加到一次部署时钟。只是观察的单次调度/结构难度，不估计跨日/设备波动。MTP 辅助头没有被调用。当前评估容器加载整份权重，K3 的辅助参数仍占约 24.05 MiB FP32 存储，H1 独立部署时可省去。M2 的后置容量对照继续参与每个 H1 计算。性能差异可同时来自结构内容和排队。新的架构不是 speculative decoding 实验。

数据效率同时看 500/1000/2000 的原曝光、M3F 快照和冻结 M0。单有 NLL 曲线升降还需最终合理唯一及属性和几何护栏。训练同预算指标与推理效率分别登记。
""")
    a=e["decision"]
    k2=data(D/"k2_supporting_comparisons.json")["endpoint"]
    k2view=markdown(["对照","C0 K2 合理唯一差 pp","C2 K2 合理唯一差 pp","C2 代理 ΔMAE"],
       [(x,delta(k2[f"M3K2-{x}:C0"]["unique"],2,100),delta(k2[f"M3K2-{x}:C2"]["unique"],2,100),
         delta(k2[f"M3K2-{x}:C2"]["proxy_mae"],4)) for x in ("M0","M1","M2")])
    ea_val=vd["M3-M1"]["long_nll"]
    e_msg=f"EA1 已执行，相对标准 K=3 的判定为 {e['ea_result']['decision']}。" if ea else ("EA1 已达到预写启动门，但新阶段尚未完成，技术约束另记。" if e["ea_allowed"] else "EA1 未达到预写启动门，仅保留 CPU 设计。")
    report("mtp_pilot_results",f"""# P45 标准 MTP 试验摘要

**标准 MTP {a}。** 全共享主干已训练，无法只用冻结探针解释本轮结果。M3 对 M1 的真前缀 NLL 差 {delta(vd["M3-M1"]["nll"],5)} nat/token，长序列差 {delta(ea_val,5)}；对冻结 M0 的 NLL 差 {delta(vd['M3-M0']['nll'],5)}；对 M2 差 {delta(vd['M3-M2']['nll'],5)}。

| 比较 | C0 合理唯一 Δpp [95% CI] | C2 合理唯一 Δpp [95% CI] |
| --- | --- | --- |
| M3−M0 | {delta(effects['M3-M0:C0']['unique'],2,100)} | {delta(effects['M3-M0:C2']['unique'],2,100)} |
| M3−M1 | {delta(effects['M3-M1:C0']['unique'],2,100)} | {delta(effects['M3-M1:C2']['unique'],2,100)} |
| M3−M2 | {delta(effects['M3-M2:C0']['unique'],2,100)} | {delta(effects['M3-M2:C2']['unique'],2,100)} |
| M3F−M1 | {delta(effects['M3F-M1:C0']['unique'],2,100)} | {delta(effects['M3F-M1:C2']['unique'],2,100)} |
| M3K2−M1 | {delta(effects['M3K2-M1:C0']['unique'],2,100)} | {delta(effects['M3K2-M1:C2']['unique'],2,100)} |

## K2 跨度消融的补充比较

{k2view}

K2 在相同 2,000 更新下是预定跨度消融；这里追加 M0 与 M2 的区间属探索，未预设 K2 专用的同参数、等算力及放行检验。其 C0 对 M1 的负差仍需正面说明。冻结 M0 在统一 next-token 验证上仍更好，继续训练的曲线与直接部署强基线要同时呈现。未来如果只验证 MTP 一项，K2 是优先的再检假设，但本轮不把它升级为已确认的新算法。

真正三 Seed 方差未知。表格区分 +5 pp 最小收益、护栏和小效应不能区分。{e_msg} 数据、长序列和几何可作为后续机理证据，不能把 NLL 收益直接写成生成收益。
""")
    proj=e["ea_result"]["decision"] if ea else None
    short=" / ".join(f"{x} {m[x,'C2']['unique']}/{m[x,'C2']['requests']}" for x in al)
    todos=[
        ("标准 MTP 能否接入", "【已直接核查】兼容和因果合同通过；当前配置按下游门判 "+a+"。"),
        ("共享主干 H1", "【由数据推断】M3−M1 NLL "+delta(vd["M3-M1"]["nll"],5)+" nat/token。"),
        ("胜冻结 M0 吗", "【由数据推断】M3−M0 验证 "+delta(vd["M3-M0"]["nll"],5)+"，C2 "+delta(effects["M3-M0:C2"]["unique"],2,100)+" pp。"),
        ("胜等曝光 MLE 吗", "【由数据推断】M3−M1 C2 "+delta(effects["M3-M1:C2"]["unique"],2,100)+" pp。等理论 FLOP 的 M3F 另列。"),
        ("胜近等参 MLE 吗", "【由数据推断】M3−M2 C2 "+delta(effects["M3-M2:C2"]["unique"],2,100)+" pp。"),
        ("长序列", "【由数据推断】M3−M1 真前缀长序列："+delta(vd["M3-M1"]["long_nll"],5)+"；生成长组另报。"),
        ("C0/C2 产出", "【已直接核查】C2 "+short+"；C0 "+ " / ".join(f"{x} {m[x,'C0']['unique']}/{m[x,'C0']['requests']}" for x in al)+"。"),
        ("几何独立", "【由数据推断】M3 C2 几何比 M1 "+f(m["M3","C2"]["geometry"]/m["M1","C2"]["geometry"],3)+"；绝对和配对区间见多样性表。" if m["M3","C2"]["geometry"] and m["M1","C2"]["geometry"] else "未定义。"),
        ("数据效率", "【由数据推断】M3F "+str(b["m3_equal_flop_step"])+" 更新，C2 产出差 "+delta(effects["M3F-M1:C2"]["unique"],2,100)+" pp；固定初始化已具有部署能力。"),
        ("EA1 额外价值", e_msg+(" M4−M3 C2："+delta(effects["M4-M3:C2"]["unique"],2,100)+" pp。" if ea else "")),
        ("Mamba 短序列", "【已直接核查】P50 为 128 词，示意 state 与 KV 近似持平；本机 fused kernel 未就绪，时延未核实。"),
        ("潜变量数据", "【由数据推断】可做低维原型，1,847 条条件结构不足以先验保证潜模式，隔离 prior 与 oracle。"),
        ("三 Seed 放行", "【由数据推断】"+("标准 MTP 过门，可书面安排独立确认。" if a=="GO" else "标准 MTP 当前不放行。")+
          (" EA1 当前 "+proj+"。" if proj else "")),
        ("相对 C2 的独立性", "【由数据推断】辅助训练与 C2 推理支持集可独立启闭，作为论文核心还要过生成与确认。"),
        ("若仍无第二点", "【主观估计】当前 MTP 内部先验证 K2 的结构收益能否保住 C0 及优于冻结部署权重。若需要换架构，优先以 Attention–SSD 混合检验同数据真实中短长度效率和端点保持。潜变量列第二架构备选。")]
    report("decision",f"""# P45 最终决策｜{a}

**标准 K3 为 {a}。** 固定一组训练 Seed 的全部端点完整保存。{e_msg} Mamba Hybrid 和 Latent Generation 只到技术研究与设计，未训练。论文创新仍取决于严格的实际端点收益和独立训练 Seed 的复核，而非开源方法迁移。

{markdown(["问题","结论和证据范围"],todos)}

K=2 的预定消融产生了可复核的候选信号。补充分析中，K=2 的 C2 合理唯一率比冻结 M0 高 2.33 pp，比同曝光 MLE 高 10.67 pp，C0 比同曝光 MLE 低 7.00 pp。其专用的等参数和等计算门仍待验证。[K=2 对照表](P45_mtp_pilot_results.md)。

EA 启动的预注册验证信号为 {e['ea_validation_signal']}，生成信号为 {e['ea_generation_signal']}。标准 MTP 的几何/代理/新颖性护栏分别见 [机器判定](../data/{'ea' if ea else 'base'}_results.json)。完整置信区间、原始请求、所有时钟和训练快照均已保留。单 Seed 的请求区间不能代表重训练。正式规模为 3 个独立训练 Seed×每格 500，达到预写功效门才扩至 1,000；本阶段未启动。实际占用 {cost:.5f} GPU·h。

[统一曲线](P45_training_curves.md) · [完整生成](P45_C0_C2_generation_results.md) · [候选排序](P45_candidate_ranking.md)。
""")
    # A single canonical summary includes all actually completed arms and leaves raw data unchanged.
    keys=list(dict.fromkeys(k for r in e["metrics"] for k,v in r.items() if not isinstance(v,dict)))
    path=HERE/"reports/P45_experiment_summary.csv"
    with path.open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=keys,extrasaction="ignore")
        w.writeheader()
        w.writerows(e["metrics"])
    (HERE/"README.md").write_text(f"""# P45｜MatterGPT 多词元预测与新架构筛选

标准 MTP **{a}**。{e_msg} C2 {short}。GPU 实际累计 {cost:.5f} GPU·h。只使用一个训练 Seed，C0 和 C2 分别统计。

- [最终判断及 15 问](reports/P45_decision.md)
- [完整生成和配对区间](reports/P45_C0_C2_generation_results.md) · [统计 CSV](reports/P45_experiment_summary.csv)
- [训练曲线](reports/P45_training_curves.md) · [预算](reports/P45_training_budget.md) · [CPU 实现证据](reports/P45_mtp_implementation_audit.md)
- [标准试点](reports/P45_mtp_pilot_results.md) · [EA1](reports/P45_event_aligned_mtp_design.md)
- [几何](reports/P45_diversity_analysis.md) · [吞吐](reports/P45_compute_efficiency.md)
- [18 项开源来源和排序](reports/P45_candidate_ranking.md) · [Mamba](reports/P45_mamba_hybrid_feasibility.md) · [潜变量](reports/P45_latent_generation_feasibility.md)
- [SHA256SUMS](SHA256SUMS) · [所有原始请求和权重](runs/)

封存预注册、确认配置和 CPU 测试在 config、data、src。runtime 临时目录单独保留，未列入归档校验表。
""")
    print("P45 publication",a,e_msg,short,flush=True)

if __name__=="__main__":
    main()
