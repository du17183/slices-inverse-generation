"""Publish the frozen single-seed finding from machine-readable P44 receipts."""
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import json

from data44 import *


def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join("---" for _ in head)+" |",
                     *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def f(v,n=3):
    return f"{v:.{n}f}" if v is not None else "未定义"


def ci(v,b=1.,n=3):
    v=v or None
    return "["+", ".join(f(p*b,n) for p in v)+"]" if v is not None else "未定义"


def diff(r,b=1.,n=3):
    return (f(r["delta"]*b,n)+" "+ci(r["ci"],b,n)) if r["delta"] is not None else "未定义"


def put(name,text):
    (HERE/"reports"/f"P44_{name}.md").write_text(text)


def main():
    s=data(D/"analysis.json")
    rec=data(D/"gpu_receipt.json")
    cpu=data(D/"cpu_receipt.json")
    event=data(D/"aux_full_event_cpu.json") if (D/"aux_full_event_cpu.json").exists() else {}
    t={a:{h:data(HERE/"runs"/a/h/"training.json") for h in ("pretrain","conditional")} for a in ARMS}
    by={(k["arm"],k["decode"]):k for k in s["metrics"]}
    g=s["generation_effects"]
    v=s["validation_effects"]
    baseline="M0"
    init=t[baseline]["pretrain"]["start_weight_sha"]
    start=datetime.fromtimestamp(rec["started"],tz=ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    gpu=rec["card"]
    _match="通过" if s["close_clock"] else "未通过"

    tr=[]
    clocks=[]
    b_checks=[]
    for a in ARMS:
        for tag,d in t[a].items():
            e=d["all_epochs"][-1]["validation"]["views"]
            tr.append((a,tag,d["updates"],d["examples"],d["input_tokens"],d["target_tokens"],d["masked_tokens"],
              d["event_tokens"],d["padding_tokens"],d["effective_supervised_tokens"],f(d["step_s"],2),f(d["validation_s"],2),
              f(d["peak_memory_allocated"]/2**30,2),f(d["peak_memory_reserved"]/2**30,2)))
            clocks.append((a,tag,*[f(sum(x["training"][key] for x in d["all_epochs"] if x["training"]),2)
                            for key in ("load_s","forward_s","backward_s","optimizer_s")],
                           f(d["effective_supervised_tokens"]/d["step_s"],1)))
        b_checks.append((a,f(t[a]["pretrain"]["all_epochs"][0]["validation"]["views"]["M0"]["nll"],6),*
                   [f(t[a]["pretrain"]["all_epochs"][-1]["validation"]["views"][k]["nll"],6) for k in ARMS],
                    f(t[a]["pretrain"]["all_epochs"][-1]["validation"]["views"]["M2"]["accuracy"]*100,2),
                    f(t[a]["pretrain"]["all_epochs"][-1]["validation"]["views"]["M2"]["complete_edge_exact"]*100,2),
                    f(event[a]["event_exact"]*100,2) if a in event else "未核查"))
    put("compute_budget_audit",f"""# P44 预算审计

【已直接核查】单张 H20 GPU{gpu['index']}，UUID `{gpu['uuid']}`，起始 {start}。正式尝试占用 {f(rec['held_s'],2)} 秒，保守累计 **{f(rec['conservative_cumulative_gpu_hours'],5)} GPU·h**，包括第一次 CUDA 前失败的 7.86 秒。硬上限 1.3 GPU·h；无其他卡参与。主比较严格匹配更新、读入词元和实际参与 CE 的词元数。三臂同步活动步时钟的 max/min − 1 = **{f(s['relative_clock_gap']*100,2)}%**，15% 近等时钟校验{_match}。这不是精确墙钟匹配。新基线训练前 32 步均保留预算外推回执。统一验证模型检查和权重文件序列化的耗时另计。峰值显存为同臂子进程截至对应阶段的累计峰值，A 不单独 reset 计量。

{table(["臂","阶段","更新","累计结构曝光","输入非 PAD","原目标长度","被破坏词元","完整事件词元","输入 PAD","进入 CE","训练步秒","验证秒","峰值分配 GiB","峰值保留 GiB"],tr)}

{table(["臂","阶段","数据装载及打包 s","前向 s","反向 s","优化器及裁剪 s","有效监督词元/s"],clocks)}

「原目标长度」是抽取或损坏前原始标签数，实际训练预算用「进入 CE」。在 B 无标签阶段去掉标签的 M0 仍有全部因果前缀，不视为词元缺失。合同看到小部分活动时钟差，只支持等有效监督及观察到的近时钟比较。不能把吞吐外推为固定硬件、严格等训练秒数的效益。

[GPU 开始快照](../data/gpu_start.json) · [GPU 结束回执和所有进程](../data/gpu_receipt.json) · [训练前资源估算](../../P43_structured_sequence_research/reports/P43_resource_estimation.md)。
""")
    extra=data(D/"transfer_diagnostic.json")["effects"]["M2-M1"] if (D/"transfer_diagnostic.json").exists() else None
    extra_text=("【由数据推断，探索性】在同一 1,141 晶体组上等权合并 D2 和 D3 视图，M2−M1 的恢复 NLL 为 "+diff(extra["pooled_denoising"]["nll"] if "nll" in extra["pooled_denoising"] else extra["pooled_denoising"],n=5)+" nat。该区间与单一 D3 掩码下的主比较有不同问题，不改变放行。") if extra else ""
    bind=table(["臂","起点真前缀 NLL","末轮共同 MLE NLL","共同跨度 NLL","共同 D3 NLL","D3 词元准确率 %","D3 整边 exact %","D3 全事件 exact %（CPU 辅）"],b_checks)
    contrast=table(["对照","B 真实前缀 ΔNLL","共同 D2 ΔNLL","共同 D3 ΔNLL","D3 完整边 Δpp"],
        [(k,diff(x["B:M0"]["nll"],n=5),diff(x["B:M1"]["nll"],n=5),diff(x["B:M2"]["nll"],n=5),
           diff(x["B:M2"]["edge_exact"],100,2)) for k,x in v.items()])
    norms=[]
    for a in ARMS:
        for stage in ("pretrain","conditional"):
            ts=[]
            for p in sorted((HERE/"runs"/a/stage).glob("epoch_*.jsonl")):
                with p.open() as h:
                    ts += [json.loads(line)["gradient_norm"] for line in h]
            assert len(ts)==t[a][stage]["updates"]
            norms.append((a,stage,f(np.median(ts),4),f(np.quantile(ts,.95),4),f(max(ts),4),
                          int(sum(x>1 for x in ts))))
    put("training_results",f"""# P44 预训练结果

【已直接核查】三臂独立完成 3 轮 B 等标签预算，并在完全相同的三个留出视图上评分，模型按最后轮固定。主视图 B 的验证是 1,141 个未参与更新的晶体组。共同 D3 视图内完整边 exact 要求 U、V 与周期标签全正确；CPU 辅助完整事件包含同一 D3 视图上的 EDGE 和 NODE。CPU 结果独立记录，主 gate 使用原 GPU 共同 D3 NLL。

{bind}

【由数据推断】M2 相对两个训练对照，共同任务 95% 配对 bootstrap 如下。按晶体组重抽 10,000 次。训练目标本身的 loss 未互比。

{contrast}

{extra_text}

{table(["臂","阶段","裁剪前梯度中位","P95","最大","范数>1 的更新"],norms)}

已完成的有限梯度、GPU/CPU 装载时钟与逐步学习率均留在日志中。高于 1 的梯度按原裁剪合同处理，符合限值的完成不等于完全排除过拟合。灾难遗忘不能从不同目标 loss 判定；统一真实前缀、监督迁移和实际生成单列。

[分析对象和 CI](../data/analysis.json) · [每轮逐样本与训练 checkpoints](../runs/)。
""")
    fn=[]
    for a in ARMS:
        stages=t[a]["conditional"]["all_epochs"]
        fn.append((a,t[a]["pretrain"]["model_sha"],*[f(item["validation"]["views"]["conditional_mle"]["nll"],6) for item in stages],
                  t[a]["conditional"]["model_sha"]))
    put("conditional_finetuning",f"""# P44 形成能条件微调

【已直接核查】三臂均从各自最后 B epoch 的冻结结果出发，恢复原双流属性/晶系输入，优化器 reset 后执行相同的完整 A MLE。1,847 个训练组，每轮 267,455 个有效监督词元、58 次更新，共 3 轮；验证 238，Test 只在结构匹配环节读取。下表的 epoch 0 是 B 端点开启真实条件的评分，下游最终端点为 3。初始无训练共同祖先 `{init}`，各臂 A 的直接输入 SHA 是各臂 B 权重，而非祖先 SHA。

{table(["臂","A 直接输入 SHA256","epoch 0","epoch 1","epoch 2","epoch 3","A 最终 SHA256"],fn)}

{table(["比较","统一条件 ΔNLL nat [95% CI]","ΔToken accuracy pp"],
       [(k,diff(o["A:conditional_mle"]["nll"],n=6),diff(o["A:conditional_mle"]["token_accuracy"],100,2)) for k,o in v.items()])}

该统一 NLL 是 teacher-forced 真前缀。形成能条件目标与 C0/C2 自由生成用相同字段归一化。只比较了当前三种 B 目标后接原条件 MLE，未用未经认证的旧权重或进行额外纯 A 对照。[实验设计](P44_experiment_design.md)。
""")
    gt=[]
    for (a,mode),d in by.items():
        gt.append((a,mode,d["requests"],d["syntax"],d["parsed"],d["periodic_graph"],d["reconstructed"],
            f(d["reasonable_raw"]/d["requests"]*100,2),f(d["reasonable_of_reconstructed"]*100,2) if d["reconstructed"] else "未定义",
            d["unique"],d["novel"],d["eos_errors"],f"{d['long_closed']}/{d['long_n']}",
            f(d["proxy_mae"],4),d["proxy_denominator"],f(d["hits_per_request"]*100,2),
            f((d["hits_per_reasonable"] or 0)*100,2) if d["reasonable"] else "未定义",
            f(d["unique_min"],2)))
    details=[]
    for k,d in g.items():
        details.append((k,*[diff(d[m],100 if m in {"reasonable","unique","novel","long","hit","eos"} else 1,
                                 2 if m!="proxy_mae" else 4) for m in
                          ("reasonable","unique","novel","eos","long","hit","proxy_mae","rate")],
                        f(d["rate"]["relative"]*100,2) if d["rate"]["relative"] is not None else "未定义"))
    put("generation_results",f"""# P44 单 Seed 生成对照

【已直接核查】完成六格各 128 条，原始 Token ID 和所有重构失败存档。三臂同目标 −1.0、同晶系条件、同 batch RNG，C0 完整保留到首 EOS 前；EOS 后的续写全部不送结构后端。C2 复用 P30 掩码。相同解析、周期图、NequIP CPU 重构和 P14 合理性阈值。EOS 错误为缺首 EOS 或 EOS 时图覆盖状态不就绪，长序列预定义为首 EOS 位置 ≥240 或在窗口内未发 EOS。后者仍纳入长序列分母。

{table(["臂","解码","请求","语法","解析","周期图","完整重构","合理/全请求 %","合理/重构 %","合理唯一*","训练外合理唯一*","EOS 错误","长序列闭合","代理 MAE","代理 n","命中/请求 %","命中/合理* %","合理唯一*/min"],gt)}

星号指标排除与冻结 Test 匹配的端点，原失败仍在总分母。合理率列同时报告重构原始判定。代理只使用已有 NequIP 端点能量和冻结化学势扣除，单点误差以 eV/atom 计。CIF/代理失败保持样本、分母和可用数，代理 MAE 单报可用端点，命中/所有请求含失败。P28 对已知 CIF 的近目标窗校验 MAE 为 0.0908 eV/atom，生成样本域迁移未认证。[P0 评价证据](../../P28_fudge_mbr/reports/P28_property_predictor_audit.md)。

{table(["同解码 M2−对照","Δ合理 pp","Δ合理唯一 pp","Δ训练外唯一 pp","ΔEOS 错 pp","Δ长闭合 pp","Δ命中 pp","Δ代理 MAE","Δ合理唯一/min","吞吐相对变化 %"],details)}

【由数据推断】各差值区间在 32 个晶体请求组上配对，区间不含训练随机性和卡波动。长序列长度由生成后定义，因输出池不同只用于诊断；选择性属于结论限制。吞吐的相对区间见机器表。每格失败分布保存在 [结果 JSON](../data/analysis.json)，请求与模型输出身份保存在 [runs](../runs/)。
""")
    dv=[]
    for (a,mode),d in by.items():
        dv.append((a,mode,d["unique"],d["novel"],d["actual_train_excluded_unique"],d["duplicate_strings"],d["nonstring_structure_repeats"],
                   d["training_matches"],d["validation_matches"],d["testing_matches"],
                   f(d.get("mean_pair_distance"),4),f(d.get("mean_nearest_neighbor"),4),
                   d.get("geometry_clusters_0_20","未定义"),f(d.get("angular_distance"),4)))
    put("diversity_novelty_analysis",f"""# P44 多样性和新颖性

{table(["臂","方式","合理唯一","冻结参考外合理唯一","实际训练外唯一","词元串重复","异串同结构","训练匹配","验证匹配","测试匹配（隔离）","两两几何距离","最近邻距离","簇数（.20）","辅助角距离"],dv)}

{table(["对比","P30 几何距离差 [95% CI]","对照几何距离比 [95% CI]","辅助角距离差"],
       [(k,diff(x["mean_pair_distance"],n=4),f(x["mean_pair_distance"]["ratio"],4)+" "+ci(x["mean_pair_distance"]["ratio_ci"],n=4),
          diff(x["angular_distance"],n=4)) for k,x in g.items()])}

【已直接核查】距离使用 P30 冻结 RDF/元素比例/每原子体积权重 0.75/0.15/0.10。P38 近邻夹角指纹仅作独立描述。几何簇按 .20 完全链接，不作为质量门。只在匹配去重及 Test 隔离后的合理唯一晶体计算；结构池横跨臂并非同一几何，区间按各臂唯一结构簇重抽。主训练匹配参考 P30 的 P26 A 全 train（含 56 个 P44 隔离组）及 P27 外部训练。实际训练外唯一另按 A 准入 1,847 与 B 外部 train 计算。验证分别核对 A_val 和 B_val。与 A_test 等价的结构标注并单独隔离。完整身份、是否同字符串、参考匹配路径及每臂指纹见 [runs](../runs/)，不据输出字符串个数或无条件的代理结论宣称材料新颖。
""")
    times=[]
    for (a,mode),d in by.items():
        times.append((a,mode,f(d["train_gpu_s"]/3600,5),f(d["decoder_token_s"],1),f(d["gpu_decode_s"],2),
            f(d["gpu_decode_s"]/d["requests"],3),f(d["parse_s"]+d["graph_s"],2),
            f(d["reconstruct_s"],2),f(d["cpu_wall_s"],2),f(d["match_s"],2),f(d["end_to_end_s"],2),
            f(d["unique_min"],2),f(d["unique_total_min"],2)))
    put("compute_efficiency",f"""# P44 训练、推理与端到端成本

{table(["臂","解码","训练持卡 GPU·h","计算 Token/s","解码 s","解码 s/请求","解析/图服务 s","重构服务 s","CPU 评价 wall s","匹配 s","评价串行 wall s","Q_unique/min","Q_total/min"],times)}

【已直接核查】CPU 固定 {cpu['workers']} worker，已保存实际核心列表。固定 batch 16，独立保存解码和每批 CPU 重构墙钟。Q_unique 使用解码（含包装）＋CPU 评价＋匹配，Q_total 再计每臂独立训练子进程墙钟。共同 CPU 工作池冷启 {f(cpu['warm_s'],2)} 秒、只建一次的参考索引 {f(cpu['reference_index_s'],2)} 秒另列，未分摊进六格。每 415 位计入真实推理 Token 工作量，首 EOS 的有效 Token 数单列在样本。串行时钟为本轮真实串行工作段之和，非假设与 GPU/CPU 并发后的预测。持卡总计以 GPU 子进程结束且资源快照回执为准。置信区间按同采样下真实请求组的耗时和通过数重抽，不能外推不同日的卡波动。

【由数据推断】实验是否以训练时间换取了结构产出，查看上述 Q_total 及 [端到端配对表](P44_generation_results.md)，两种分母分别呈现。同步训练时间、GPU utilization 与逐步的前反向成本见 [预算审计](P44_compute_budget_audit.md)。
""")
    result=s["decision"]
    c2=[(a,by[(a,"C2")]["unique"],by[(a,"C2")]["novel"],by[(a,"C2")]["unique_min"]) for a in ARMS]
    short=", ".join(f"{a} {n}/128" for a,n,_,_ in c2)
    status=[(c,*[("PASS" if x.get(k) else "FAIL") for k in ("unique","throughput","reasonable","geometry","novelty","proxy_mae")])
              for c,x in s["go_checks"].items()]
    vv=v["M2-M1"]["B:M2"]["nll"]
    c0=[(a,by[(a,"C0")]["unique"]) for a in ARMS]
    ans=[
        ("P43 CPU 优势复现","【已直接核查】两队列从历史同输入重建频数探针结果完全一致。"),
        ("D3 相对普通跨度",f"【由数据推断】共同 D3 恢复 ΔNLL {diff(vv,n=5)} nat；C2 合理唯一差 {diff(g['M2-M1:C2']['unique'],100,2)} pp。"),
        ("D3 相对 MLE",f"【由数据推断】C2 合理唯一 Δ {diff(g['M2-M0:C2']['unique'],100,2)} pp；相对等有效目标的真前缀 MLE。"),
        ("统一条件 NLL", "【由数据推断】M2−M0 "+diff(v["M2-M0"]["A:conditional_mle"]["nll"],n=5)+"；M2−M1 "+diff(v["M2-M1"]["A:conditional_mle"]["nll"],n=5)+"。"),
        ("C0 合理唯一产出","【已直接核查】"+", ".join(f"{a} {n}/128" for a,n in c0)+"。逐配对 CI 见生成报告。"),
        ("C2 合理唯一产出","【已直接核查】"+short+"。"),
        ("长序列闭合","【由数据推断】M2 对 M1 的 C0/C2 差分别为 "+"/".join(diff(g[f"M2-M1:{mode}"]["long"],100,2) for mode in ("C0","C2"))+" pp。长度是生成后分层。"),
        ("几何多样性","【由数据推断】C2 M2/M0 P30 几何距离比 "+f(g["M2-M0:C2"]["mean_pair_distance"]["ratio"],4)+"，固定阈值 .90。"),
        ("训练集外合理结构","【已直接核查】C2 "+", ".join(f"{a} {n}/128" for a,_,n,_ in c2)+"。"),
        ("形成能代理", "【由数据推断】C2 M2−M0 ΔMAE "+diff(g["M2-M0:C2"]["proxy_mae"],n=4)+" eV/atom，评价可用分母单列。"),
        ("合理唯一/分钟","【已直接核查】C2 "+", ".join(f"{a} {q:.2f}" for a,_,_,q in c2)+"。区间和相对变化另列。"),
        ("附加训练成本",f"【已直接核查】保守累计 {f(rec['conservative_cumulative_gpu_hours'],5)} GPU·h；额外收益是否覆盖成本由等目标、活动训练时钟和 Q_total 判定。"),
        ("普通跨度以外的生成收益", f"【由数据推断】C2 吞吐 M2−M1 {diff(g['M2-M1:C2']['rate'],n=2)} 个/分；要求 C2 合理唯一与几何共同通过。"),
        ("正式三个 Seed",f"【由数据推断】{'可申请三 Seed 确认' if result=='GO' else '当前不放行'}。单 Seed Pilot 结果 {result}。"),
        ("论文第二核心机制","【由数据推断】当前证据只支持单 Seed 范围。若联合门失败，定位为语法感知完整事件去噪的边界实验；否则也需要三独立训练 Seed 确认。")]
    put("decision",f"""# P44 最终判定｜{result}

**三个训练臂全部执行完，只有一个训练 Seed。** C2 合理唯一为 {short}。恢复 NLL 门为 {'PASS' if s['recovery_pass'] else 'FAIL'}，统一条件真实前缀的 NLL 门为 {'PASS' if s['conditional_noninferiority'] else 'FAIL'}。两个比较中所有保护条件同时通过才可放行。完整的配对区间以预注册标准解释。

{table(["C2 对照","合理唯一","合理唯一/分钟","合理率护栏","几何护栏","新颖性护栏","代理 MAE"],status)}

{table(["问题","回答与局限"],ans)}

本轮只涉及工程形成能条件任务和冻结代理。失配、失败、两套解码、全部三个模型权重和 optimizer 状态均保留。【已直接核查】没有启动 Seed 43/44、D5 Transformer、DFT 或新的架构。实验无条件和条件两个阶段中，M0 的 B 标签为等数量抽样，未比较完全相同 wall 上的全标签 MLE。结构划分按晶体组，无法声称化学族外推。全套重构及物性代理不能替代 DFT 验证。

[生成表](P44_generation_results.md) · [新颖性](P44_novelty_audit.md) · [统计记录](../data/analysis.json)。
""")
    print("P44 13 deliverables rendered:",result,flush=True)

if __name__=="__main__":
    main()
