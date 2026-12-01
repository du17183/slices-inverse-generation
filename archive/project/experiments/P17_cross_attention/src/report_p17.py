"""Build the requested P17 reports from the frozen contrasts and complete logs."""
from datetime import datetime
import re
import statistics

from core import HERE, PLAN, ROOT, read

TASKS=("eform","bandgap","joint")
ARMS=("M0","M1","M2","M3","M4")
MAIN=(("M2","M1"),("M3","M2"),("M3","M1"),("M4","M1"),("M3","M4"))


def tab(header,rows):
    return "\n".join("| "+" | ".join(str(x).replace("|","\\|") for x in row)+" |"
                     for row in [header,["---"]*len(header),*rows])


def f(v,places=3):
    return "—" if v is None else f"{v:.{places}f}"


def percent(a,b):
    return f"{a}/{b} ({100*a/b:.1f}%)" if b else f"{a}/{b}"


def e(r,key="estimate",s=1):
    val=r[key]
    fields=("lo","hi") if key=="estimate" else ("relative_lo","relative_hi")
    if val is None:
        return "—"
    if r[fields[0]] is None:
        return f"{val*s:+.2f} [未定义]"
    return f"{val*s:+.2f} [{r[fields[0]]*s:+.2f}, {r[fields[1]]*s:+.2f}]"


def report(file,title,*parts):
    with (HERE/"reports"/file).open("x") as h:
        h.write("# "+title+"\n\n"+"\n\n".join(parts)+"\n")


def seconds(prefix):
    def stamp(what):
        p=HERE/"logs"/f"{prefix}_{what}.txt"
        s=p.read_text().strip().replace(",",".")
        return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+",r"\1",s))
    return (stamp("end")-stamp("start")).total_seconds()


def load_jsonl(path):
    import json
    return [json.loads(line) for line in path.read_text().splitlines()]


def format_checks(flags):
    return ", ".join(k for k,v in flags.items() if not v) or "通过"


def analysis():
    result=read(HERE/"data/final_results.json")
    index={(r["task"],r["train_seed"],r["model"],r["decoder"]):r for r in result["aggregate"]}
    effects={(r["task"],r["train_seed"],r["arm"],r["baseline"],r["decoder"],r["metric"]):r for r in result["effects"]}
    interaction={(r["task"],r["train_seed"],r["arm"],r["baseline"],r["metric"]):r for r in result["interactions"]}
    verdict=result["verdict"]
    full_evaluation=read(HERE/"data/full_evaluation_wall.json")
    bench=read(HERE/"data/benchmark_comparison.json")
    timings=[(n,read(HERE/"data"/f"benchmark_{n:02d}.json")) for n in (1,PLAN["reference_cpu_workers"])]
    gpu=[(g,seconds(f"formal_gpu{g}")) for g in (3,4) if (HERE/"logs"/f"formal_gpu{g}_end.txt").is_file()]
    gpuh=(seconds("pilot_gpu")+sum(v for _,v in gpu))/3600
    cache=read(HERE/"configs/kv_parity.json")
    mechanism_control=read(HERE/"data/condition_path_audit.json")
    def group(task,arm,dec,seed="ALL"):
        return index[task,seed,arm,dec]
    def eff(task,d,a,b,m,seed="ALL"):
        return effects[task,seed,a,b,d,m]
    def rows(tasks=TASKS):
        for t in tasks:
            for d in PLAN["decoders"]:
                for a in ARMS[:5 if t=="joint" else 4]:
                    yield t,d,a,group(t,a,d)

    train=result["training"]
    report("P17_training_results.md","P17 完整训练记录",
      "30 组各运行 500 次有效更新，M1–M3 三任务三 seed，M4 联合三个 seed。M0 无参数更新。保持训练集划分、序列 415、原生全 CE 和完全相同的任务内数据排列。三种子从各自 P14 checkpoint 初始化，fresh AdamW。每臂都用最终固定更新数的权重，测试集没有参与选择。",
      tab(["任务","seed","臂","参数量","首末 50 步 CE","验证正文+EOS CE 前后","训练秒","内部自检"],
          [[r["task"],r["train_seed"],r["model"],r["n_params"],f'{f(r["first50"],5)} → {f(r["last50"],5)}',
            f'{f(r["validation_start"],5)} → {f(r["validation_final"],5)}',f(r["wall_s"],2),format_checks(r["checks"])] for r in train]),
      "同任务同 seed 下所有臂训练排列 SHA 相同。每一步损失、LR、梯度范数均保留。联合任务注意力、价值分支、投影和门控的逐参数更新证据在各训练日志，验证 CE 用每个 checkpoint 独立同口径测试。训练损失降低和泛化改善分别判断。",
      "[训练表](../data/P17_training.csv) · [源码锁](../configs/formal_training_source.sha256) · [九组及模型文件](../runs)")
    prop_rows=[]
    for t,d,a,x in rows():
        prop_rows.append([t,d,a,percent(x["hit"],x["n"]),percent(x["hit"],x["reasonable"]),
            f'{f(x["formation_energy_per_atom_mae"])} (n={x["formation_energy_per_atom_mae_n"]})',
            f'{f(x["band_gap_mae"])} (n={x["band_gap_mae_n"]})'])
    hold=[]
    for t in TASKS:
        for a in ARMS[:5 if t=="joint" else 4]:
            blocks=[r for r in result["heldout"] if r["task"]==t and r["model"]==a]
            held=statistics.mean(r["content_eos_ce"] for r in blocks)
            changes=[statistics.mean(r["delta_ce_plus_half"][n] for r in blocks)
                     for n in range(len(blocks[0]["delta_ce_plus_half"]))]
            hold.append([t,a,f(held,6),", ".join(f(y,6) for y in changes)])
    mechanism=[]
    for seed in (42,43,44):
        for arm in ("M2","M3"):
            rec=next(r for r in train if r["task"]=="joint" and r["train_seed"]==seed and r["model"]==arm)
            for site,locations in rec["qa"].items():
                for region,item in locations.items():
                    attn=item["property_attention_mean"]
                    gate=item.get("gate_q05_q50_q95",[])
                    mechanism.append([seed,arm,site,region,item["tokens"],f(attn[0],3),f(attn[1],3),
                                      "/".join(f(g,3) for g in gate) if gate else "—"])
    report("P17_condition_analysis.md","条件控制、性质代理与在线激活",
      "固定目标为形成能 −1.0 eV/atom、带隙 2.0 eV 或联合。各自使用 ±0.35 冻结代理窗口，联合分子仍要求同一结构两项同时满足。合理结构内命中率的分母为全部合理结构，包括代理预测异常。MAE 只用对应目标存在、有可靠代理值的合理结构，其余保持在请求分母内。",
      tab(["任务","解码","模型","命中/全部","命中/合理","形成能 MAE / n","带隙 MAE / n"],prop_rows),
      "在 238 条冻结测试序列上，对标签逐项加 0.5，保持词前缀、另一标签、晶系和模型固定，记录正确序列正文加首个 EOS 的 CE 差。该测量反映分数对标签的敏感性。生成结果只有一个固定目标对，属性响应单调性未检验。",
      tab(["任务","模型","正确标签 CE 跨 seed 均值","单属性 +.5 后 CE 增量（原字段顺序）"],hold),
      "联合模型在验证集前 16 条已冻结序列的分位置层统计。注意权重为 head 和有效内容位置平均，门分位在对应位置的全部通道上汇总。单属性注意力权重恒为 1，联合条件两权重可不同。激活、梯度与属性控制效果各自报告。",
      tab(["seed","模型","属性层","位置范围","token n","形成能注意","带隙注意","Gate p05/p50/p95"],mechanism),
      "事后机制核查以每个联合 seed 固定 8 条验证序列的前 128 个位置为输入。单次只扰动 Memory 的一个属性，原始条件注入保持同一值。关闭扩展分支时复用当前模型训练后的基座。RMS 仅对正文与首 EOS 的 logits 计算。扰动响应说明实际条件路径参与计算，收益仍由主对照判断。",
      tab(["seed","臂","关闭分支 logit RMS","仅形成能 Memory +.5 的 logit RMS","仅带隙 Memory +.5 的 logit RMS"],
          [[r["seed"],r["arm"],f(r["turn_off_branch"]["logit_rms"],7),
            f(r["memory_only_plus_half_formation_energy_per_atom"]["logit_rms"],7),
            f(r["memory_only_plus_half_band_gap"]["logit_rms"],7)]
           for r in mechanism_control["controls"]]),
      tab(["联合配对","解码","整条 token 完全一致"],
          [[r["arm"]+"−"+r["baseline"],r["decoder"],percent(r["exact"],r["n"])] for r in mechanism_control["identity"]]),
      "形成能代理为冻结 NequIP OAM-L／元素参考，带隙为 HTS ALIGNN。在 P14 的 238 个参考 CIF 上，误差分别为 0.186083 eV/atom 和 0.232346 eV。此处测量固定代理约定下的命中，DFT 属性不在本轮验证范围。",
      "[逐请求预测](../data/P17_per_request.csv) · [条件扰动](../data/P17_heldout_conditions.csv) · [扩展路径核查](../data/condition_path_audit.json) · [冻结代理误差](../../../data/metadata)")
    report("P17_diversity_analysis.md","结构去重与多样性",
      "结构统一做 Niggli 约化和元素排序，使用原 matcher 参数 .2/.3/5° 和 primitive-cell 口径。每 task×seed×模型×解码器独立去重。跨 seed 总数为分别去重后的和。唯一代表对冻结 1,903 个训练结构匹配后给新颖数。同时给出组成和实际晶系频数。晶系采用 symprec .01 Å、角度 5°。",
      "几何指纹拼接 d/(V/N)^(1/3) 的周期成对距离 16 箱平方根归一化直方图、Niggli 胞边/体积立方根的对数排序及角度排序除以 180。邻居截止为归一化 2.5。对全部合理结构计算欧氏两两平均距离，重复候选也进分母。它只检查此几何表示下的分散程度。结构新颖性只针对冻结训练集。",
      tab(["任务","解码","臂","合理","唯一合理","训练集外唯一","几何指纹均距","指纹覆盖","不同约化组成数","实际晶系分布"],
          [[t,d,a,r["reasonable"],r["unique"],r["novel_unique"],f(r["fingerprint_mean_distance"]),
            r["fingerprint_valid_n"],len(r["composition_counts"]),
            ", ".join(f"{k}:{v}" for k,v in sorted(r["crystal_system_counts"].items()))] for t,d,a,r in rows()]),
      "[CSV 含完整组成频数](P17_experiment_summary.csv) · [每个端点的指纹、结构路径与失败](../data/P17_per_request.csv)")
    report("P17_C0_C2_comparison.md","固定解码、提前终止与计算效率",
      "所有模型均在同目标晶系、同采样 RNG 批以及温度 .9、top-k 50、top-p .9、415 步下运行。C0 为 P16 原始路径，C2 走 P16 固定词法与覆盖预算。没有为 P17 调整 C2 或重新标记其 P16 放行状态。每个模型×任务×种子各 100 请求，五个 batch20。",
      f"缓存采用状态：{cache['cache']}。独立 parity 的最大 logits 差 {max(z['prefix_logit_max'] for z in cache['checks']):.6g}，约束前后的 6 组配对完整 token 均逐位一致才启用。采样函数、随机种子及后处理保持一致。有限回放仅覆盖该组工程控制。",
      tab(["任务","解码","臂","语法","解析","覆盖","图过","重构","合理","合理唯一","均长 token","死前缀"],
          [[t,d,a,*[r[k] for k in ("syntax","parsed","coverage","graph","reconstructed","reasonable","unique")],
            f(r["token_mean"],1),r["dead"]] for t,d,a,r in rows()]),
      tab(["任务","解码","臂","GPU 秒","CPU 解析秒","CPU 图检查秒","CPU 重构秒","合理/服务分钟","唯一/服务分钟"],
          [[t,d,a,f(r["gpu_infer_s"],2),f(r["parse_s"]+r["syntax_s"],2),f(r["graph_s"],2),
            f(r["reconstruct_s"],2),f(r["reasonable_per_service_min"],2),f(r["unique_per_service_min"],2)] for t,d,a,r in rows()]),
      f"全量在 {full_evaluation['workers']} 个 CPU worker 流水线运行，墙钟 {full_evaluation['wall_s']:.1f} 秒，含等待 GPU。服务分钟是 GPU 批墙秒与 CPU 请求服务秒之和，和设备并行的用户等待时间有区别。",
      "GPU 墙秒按实际队列记账。4 卡起跑时空闲，退出快照有其他作业。未连续记录其介入时点，不能把两张卡之间的时间变化归因到模型计算量。",
      "串并行复核使用每组首批前两个原始请求，固定请求身份、相同 NumPy/主流程 RNG 和冻结重构环境。时间含工作池初始化。下表只统计此 156 样本基准的结构服务，完整流水线另给。",
      tab(["workers","请求数","实际 CPU 墙秒","合理结构","合理/CPU min","合理唯一","合理唯一/CPU min"],
          [[n,len(r["results"]),f(r["wall_s"],2),sum(z["reasonable"] for z in r["results"]),
            f(60*sum(z["reasonable"] for z in r["results"])/r["wall_s"],2),result["benchmark_unique"][str(n)],
            f(60*result["benchmark_unique"][str(n)]/r["wall_s"],2)] for n,r in timings]),
      f"串并行原生图、重构、合理状态匹配 {bench['match']}/{bench['n']}。训练与监控开销分账见原日志。",
      "[缓存门](../configs/kv_parity.json) · [全部计数与分阶段计时](P17_experiment_summary.csv) · [相同请求单 worker](../data/benchmark_01.json) · [24 worker](../data/benchmark_24.json)")
    effects_rows=[]
    for task in TASKS:
        for d in PLAN["decoders"]:
            for a,b in MAIN:
                if "M4" in (a,b) and task!="joint":
                    continue
                effects_rows.append([task,d,f"{a}−{b}",*[e(eff(task,d,a,b,k)) for k in (
                    "hit","hit_valid","reasonable","unique","formation_energy_per_atom","band_gap")]])
    report("P17_ablation_summary.md","同继续训练、同参数对照与解码交互",
      "20,000 次配对层级重抽先抽训练 seed，再在每个训练 seed 内抽五个配对采样批。同一复本配对重建分子和分母，避免把同权重的请求当作独立训练。相对变化定义为观测值之比减 1。基线零命中或有限复本不足 95% 时，相对区间留空。MAE 的差值为物理单位，其它指标为百分点。三个 seed 下总体区间属于小规模不确定度。",
      tab(["任务","解码","对照","全请求命中 pp","合理结构命中 pp","合理 pp","唯一 pp","形成能 MAE","带隙 MAE"],effects_rows),
      tab(["联合对照","C0/C2","合理中双命中相对变化%","seed42/43/44 合理命中差 pp"],
          [[f"{a}−{b}",d,e(eff("joint",d,a,b,"hit_valid"),"relative_pct"),
            ", ".join(f(eff("joint",d,a,b,"hit_valid",s)["estimate"],2) for s in (42,43,44))]
           for a,b in MAIN for d in PLAN["decoders"]]),
      tab(["联合对照","C2−C0 在模型差值上的交互 (双命中全部)","交互 (双命中合理)","交互 (合理产出)"],
          [[f"{a}−{b}",*[e(interaction["joint","ALL",a,b,k]) for k in ("hit","hit_valid","reasonable")]] for a,b in MAIN]),
      "M2−M1 对比新增的独立条件 Memory 与 Cross-Attention 共同结构。在 joint 下 M4 与 M3 参数总量相等，且同样可读条件，因此 M3−M4 补充了纯数量解释。所有附属模型和中间数据均有随附分层结果。",
      "[绝对与相对 CI，包含每 seed](../data/P17_paired_effects.csv) · [解码交互及区间](../data/P17_decoder_interaction.csv) · [论文判断](P17_decision.md)")
    cross=verdict["M2-M1"]
    gate=verdict["M3-M2"]
    budget="、".join(f"GPU{g} {v:.1f} 秒" for g,v in gpu)
    status=("CONDITIONAL GO" if any(v["passes"] for dec in (cross,gate) for v in dec.values()) else "STOP")
    def line(title,checks):
        if all(x["passes"] for x in checks.values()):
            return f"**{title}两种固定解码均通过联合条件门。** 继续按处理增益和算力确证。"
        ok=[d for d,x in checks.items() if x["passes"]]
        if ok:
            return f"**{title}仅 {', '.join(ok)} 通过。** 效应依赖解码策略，保持探索性。"
        return f"**{title}未通过联合条件门。** 保留结果，不以训练 loss 或单 seed 代替端点证据。"
    report("P17_decision.md","P17 结论与算法去留",
      "证据范围为 **MatterGPT v4.0.2 工程基线上的算法实验**。三训练 seed、固定目标。论文的完整 Alex-20 复现仍待原始归档。",
      f"**{status}。** 判定适用于当前插层、残差初始化、500 步预算和验证合同。",
      line("Cross-Attention",cross),
      line("Dynamic Gate",gate),
      tab(["联合条件比较","解码","双命中差/全部","双命中差/合理","未通过门"],
          [[name,d,e(eff("joint",d,*name.split("-"),"hit")),e(eff("joint",d,*name.split("-"),"hit_valid")),format_checks(status["checks"])]
           for name,by_dec in verdict.items() for d,status in by_dec.items()]),
      "额外训练的影响由 M1 对 M0 单列。同参数 M3 对 M4 检验普通残差能否达到相同收益。多样性结果见标准化结构指纹、组成与晶系表。C0/C2 的模型交互留有区间，先评估同一解码器内的模型差。",
      f"联合任务 M1−M0 的合理率差在 C0 为 {e(eff('joint','C0','M1','M0','reasonable'))} pp，在 C2 为 {e(eff('joint','C2','M1','M0','reasonable'))} pp。{sum(x['validation_final']>x['validation_start'] for x in train)}/{len(train)} 组继续训练后的验证正文加 EOS CE 上升。结构、条件命中与泛化 CE 的趋势分别记录。",
      "后续 Graph-aware Attention 可开展独立的 CPU 前缀合同。重点检验合法端点预测、终止时机、共同 C2 下每服务分钟的合法唯一图。固定 M0/M1 的对照角色，当前 P17 未提供叠加 Gate 或放大训练预算的依据。",
      f"Pilot 与正式实作合计 {gpuh:.4f} GPU·h。正式作业时段 {budget}。全部 7,800 条请求均保存，缺失、非法和失败保持在各层分母之内。历史文件与旧判定保持冻结。",
      "[消融、相对与绝对区间](P17_ablation_summary.md) · [多样性](P17_diversity_analysis.md) · [解码与耗时](P17_C0_C2_comparison.md)")
    with (HERE/"README.md").open("x") as g:
        g.write(f"# MatterGPT P17 多属性融合与动态门控\n\n**{status}。Pilot 完成，30 组继续训练和 7,800 条生成请求完整。** "
                f"GPU 合计 {gpuh:.4f} GPU·h。范围为 MatterGPT v4.0.2 工程基线。\n\n")
        for p in sorted((HERE/"reports").glob("P17_*")):
            g.write(f"- [{p.name}](reports/{p.name})\n")
        g.write("\n[逐请求结果](data/P17_per_request.csv) · [最终结构化结果](data/final_results.json) · [各轮和权重](runs) · [全部归档 SHA](SHA256SUMS)\n")


if __name__=="__main__":
    analysis()
