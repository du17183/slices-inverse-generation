"""Build P25 reports from measured, provenance-checked artifacts."""
from collections import Counter
import csv
import math
import statistics

from common25 import CFG,HERE,read,jsonl

REPORT=HERE/"reports"


def save(name,text):
    with (REPORT/name).open("x") as handle:
        handle.write(text.strip()+"\n")


def sci(value):
    return f"{value:+.3e}"


def interval(row,scale=1.):
    return f"{row['point']*scale:+.2f} [{row['ci95'][0]*scale:+.2f}, {row['ci95'][1]*scale:+.2f}]"


def less_reports(results):
    cpu=read(HERE/"data/cpu_contract.json")
    totals=results["costs"]
    l=["# P25 梯度、近似与稳定性","",
       "冻结 Joint M1 的 51,371,008 参数未改。Adam 全参数 FP32 一、二阶 moment 约 392 MiB，另有参数和梯度，此数未含运行时激活。现存 P17 权重没有 Adam 状态，候选折上的 LM head 由真实 Adam 更新产生两套 moment。Q1 为每样本正文和首 EOS CE，Q2 为评分或核验折中最长 25%，Q3 为首 EOS CE。",
       "",
       "| 范围 | 参数数 | 128 token 单条 CPU 前向+反向秒 | 对 head 排序 Spearman |",
       "|---|---:|---:|---:|"]
    keys=(("head_only","head"),("last_one_dual","last_one_dual"),("last_two_dual","last_two_dual"))
    for test,score in keys:
        d=cpu["parameter_timing"][test]
        l.append(f"| {test} | {d['params']:,} | {d['seconds_per_row']:.4f} | {cpu['spearman'][score]:.3f} |")
    l.append(f"| head 隐状态投影 rank 32 | {32*183:,} | 和原 head forward 共享本次样本，未单测 | {cpu['spearman']['head_rank32']:.3f} |")
    l.extend(["","范围诊断使用固定种子 42 上独立的 6 个 Query 和 18 个候选。采用 SGD 方向，仅比较范围和近似。head 解析梯度与实际 autograd 匹配。正式排名使用 93,696 个 head 参数的 Adam-aware 方向，随机 Rademacher 投影到 256 维，在内存生成投影特征，磁盘保存可追溯的分折分目标分数与选择身份。模型各折中间权重未作为新 checkpoint 发布。",
            "",
            "| 初始化 seed | CPU 特征秒 | 5 折 warmup 净秒 | 总秒 |","|---|---:|---:|---:|"])
    for seed,r in totals.items():
        l.append(f"| {seed} | {r['features_s']:.2f} | {r['head_warm_s']:.2f} | {r['seconds']:.2f} |")
    l.extend(["","实际缓存含真实监督 274,524 token。每个结构参与一次评分查询、一次干预核验、三次候选角色。每轮身份互斥，既有 M1 历史训练已见过这些组，当前交叉拟合隔离本轮评分和核验。","",
              "| 种子对 | Q1 排序 Spearman | 50% 选集 Jaccard，折平均 |",
              "|---|---:|---:|"])
    for r in results["stability"]:
        if r["query"]=="Q1" and r["fraction"]==0.5:
            l.append(f"| {r['left']} / {r['right']} | {r['spearman']:.3f} | {r['mean_jaccard']:.3f} |")
    l+=["","Q1 排序的低值触发跨 seed 门。Jaccard 描述集合而非因果贡献。Q2/Q3 单独记录，未择优代替 Q1。 [CPU 合同](../data/cpu_contract.json) · [成本与稳定性](../data/less_results.json)"]
    save("P25_less_gradient_analysis.md","\n".join(l))
    table=["# P25 数据选择实测","",
           "**STOP。** 先按预写门只做实际的 head 更新因果反事实：在相同 warm snapshot，以各臂候选的 mean gradient 构造同规格的一步 Adam-aware 变化，再在独立确认折计算真实损失。以下正值表示比对照多降低 Query NLL，单位 nat/token。95% 区间按晶体组、分折重抽 20,000 次。结构 bootstrap 不能给出未知训练 checkpoint 的随机效应。",
           "",
           "| seed | 50% Q1 比较 | D5 增量 [95% CI] |",
           "|---|---|---:|"]
    for r in results["contrasts"]:
        if r["query"]=="Q1" and r["fraction"]==.5:
            table.append(f"| {r['seed']} | D5−{r['baseline']} | {sci(r['delta'])} [{sci(r['ci95'][0])}, {sci(r['ci95'][1])}] |")
    table += ["","主种子 42 的 D5−D3 未过门。43 的 D5−D3 区间在正侧，44 的区间跨零。三个种子的主要优势限于一步局部更新对随机及长度分层。共有 5 折互斥角色，每比例的 D0 保留整折候选，D1 随机同数，D2 按长度四分位同比例，D3 从高 loss 选，D4 从高 norm 选，D5 使用 LR 加权 Adam 相似度。Q1/Q2/Q3 的 25%、50%、75% 全套数值及分折选集详表附后。",
              "",
              "| seed42，50%，D 线 | 选中长度平均 | 选中 CE 平均 | Q1 实测一步下降 |",
              "|---|---:|---:|---:|"]
    for k in ("D0","D1","D2","D3","D4","D5_Q1"):
        lengths=[r for r in results["selection_distribution"] if r["seed"]==42 and r["method"]==k and r["fraction"]==.5]
        est=next(r for r in results["absolute"] if r["seed"]==42 and r["method"]==k and r["query"]=="Q1" and r["fraction"]==.5)
        table.append(f"| {k} | {statistics.mean(r['mean_length'] for r in lengths):.2f} | {statistics.mean(r['mean_candidate_nll'] for r in lengths):.4f} | {sci(est['reduction'])} |")
    table += ["","各臂在该局部诊断内比较同一个优化器更新。参与平均的候选数与监督 token 数不同，D0 仅作全池参考。warmup 抽样次数、实际输出参数区间和候选身份保存。D 线未通过 CPU 门，因此没有等更新／等监督／等 GPU 小时的正式子集训练，也没有 C0/C2 生成结果。该缺口不会被局部代理替代。",
              "",
              "[结构组、种子和逐折账本](../data/) · [各比例全部对照](../data/less_results.json) · [原始实现](../src/less25.py)"]
    save("P25_data_selection_results.md","\n".join(table))


def negative_report():
    independent=read(HERE/"data/negative_independent_check.json")
    corpus=read(HERE/"data/negatives_full_42.json")
    l=["# P25 负样本质量与拒绝归因","",
       "对真实前缀的 Top-8 排除真实 token 后取首个有证书候选。端点越界、端点 Token 类型、周期平移符类型、未完成三元组或有未覆盖节点的提前 EOS 由两个实现独立确认。语言模型高概率本身不触发处罚。严格排除真实 token。随机臂在同位置抽取其他有证书候选。",
       "",
       "| M1 seed | 真实前缀位置 | U2 位置数 | gold 误标 | 冻结续写 | 可定位首错 | 独立合理 | 其他未定位失败 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in (42,43,44):
        audit=read(HERE/"data"/f"negative_cpu_{seed}.json")
        d=independent[str(seed)]["endpoints"]
        r,t=audit["rollout"],audit["top"]
        l.append(f"| {seed} | {t['positions']:,} | {t['labelled_positions']:,} | {t['false_gold_positives']} | {r['total']} | {r['localized']} | {d['reasonable']} | {d['n']-d['reasonable']-r['localized']} |")
    l += ["",f"Seed42 全训练池为 {corpus['groups']:,} 个结构、{corpus['positions']:,} 个真实位置、{corpus['labelled_positions']:,} 个高概率负位置及同数随机负位置，真实标签误标 0。全池 U2 负类型数量如下。",
          "",
          "| 证书 | U2 | U1 |",
          "|---|---:|---:|"]
    for k,n in corpus["labels_by_reason"].items():
        l.append(f"| {k} | {n:,} | {corpus['random_by_reason'].get(k,0):,} |")
    l += ["","192 个独立续写 CPU 端点审计中，33 个可定位位置均发生语法、裸 parser 或 native 周期图拒绝。另有仅凭重构失败或 native rank 无法定位的位置，保持未知且不处罚。允许重复边、正常 EOS 通过了合成阴性测试。采用训练池 32 token 真前缀与冻结模型条件续写，统计失效不删行。",
          "",
          "**C2 排除三个种子的 3,072/3,072 个抽查 U2 位置及同数随机候选。** 这为 C2 可能覆盖本轮训练目标提供直接机制证据。全池仍受等规则和代理口径限制，gold 零冲突无法证明未观察的所有合法变体均适用。局部逐结构恢复不外推为材料可合成。",
          "",
          "[三种子独立重构](../data/negative_independent_check.json) · [含失败的端点总表](../data/negative_rollout_endpoints/all_outcomes.jsonl) · [位置和 ID](../data/negatives_full_42.jsonl)"]
    save("P25_negative_sample_audit.md","\n".join(l))


def ul_reports(ul,gen):
    l=["# P25 Unlikelihood 等更新、等真实监督 Pilot","",
       "四臂共同从 Joint M1 seed 42 开始。原生模型和条件计算保留。U0 是正文及首真实 EOS 的 MLE。每臂 160 updates，1,920 条真实样本曝光、640 条固定 rollout 曝光，1,062,400 稠密位置、276,889 个 MLE 监督 token。唯一增加的信号是所列负位置。梯度由同一个 16 序列 forward 求出。",
       "",
       "| 臂 | 负监督数 | 训练秒 | 全 NLL / PPL | 长 NLL | EOS NLL | 真实 token 平均 p | 验证证书错误 / 34152 | 未命中真实 EOS / 238 | 验证错误重复 / 34152 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,t in ul["training"].items():
        m=t["final"]
        d=read(HERE/"data"/f"teacher_{arm}.json")["counts"]
        l.append(f"| {arm} | {t['cumulative']['labels']:,} | {t['train_s']:.3f} | {m['full']['nll']:.6f} / {m['full']['ppl']:.4f} | {m['long']['nll']:.6f} | {m['eos']['nll']:.6f} | {d['gold_p_sum']/d['n']:.6f} | {d['invalid']} | {d['missed_eos']} | {d['wrong_repeat']} |")
    l+=["","| 对照 | Δ全序列 NLL [95% CI] | ΔEOS NLL [95% CI] |","|---|---|---|"]
    for arm,r in ul["contrasts"].items():
        def visit(k):
            z=r[k]
            return f"{sci(z['estimate'])} [{sci(z['interval'][0])}, {sci(z['interval'][1])}]"
        l.append(f"| {arm} | {visit('full')} | {visit('eos')} |")
    l+=["","U3 的 130 个负监督曝光来自 13 个不同已定位续写均衡重复。640 总曝光保留未定位续写。U1/U2 同位置，因此 15,360 负监督次数相同。不同难度负候选概率不同，分布按类型列示。真正新过程构造的 GPU teacher-forcing 与 CPU rollout 不混入各臂更新时间，底部总卡账计入实际流程。训练运行在 U2 有限的小损失变化不作为改善生成的证据。",
        "",
        "64 个真实选取组加 64 个独立验证组上完成了一步冻结主干局部消融，比较负样本数 cap 2/4/8、λ 0.125/0.25 与按真实位置或按候选数归一。完整 13 个组合及负候选概率变化附表。未用该结果改本轮预写 λ、训练分母或选择更多剂量。",
        "",
        "[梯度剂量消融](../data/ul_local_ablation.json) · [逐臂记录](../data/ul_results.json) · [固定曝光账](../data/ul_exposure.json)"]
    save("P25_unlikelihood_pilot.md","\n".join(l))

    l=["# P25 C0/C2 配对生成","",
       "Unlikelihood 四臂沿用相同目标、七晶系请求与五个共享抽样块。每臂每解码器 100 条，共 800 条。合理几何、StructureMatcher 去重、新颖性、指纹多样性、形成能和带隙代理与 P16/P17 相同。属性是代理口径。缺失失败计入 100 请求。候选耗时分别报告固定 GPU 推理和含重构的串行服务。U0 第一个正式解码，首批偏慢，未交错模型臂复测速率，吞吐只作描述。短序列可合法，EOS 错误按证书另列。",
        "",
        "| 臂 | 解码 | 合理/100 | 唯一/合理 | 新颖/唯一 | 双命中/100（/合理） | 指纹距离 | 平均长度 | 重复四元组率 | 证书提前 EOS | 唯一/GPU分 | 唯一/串行服务分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in gen["metrics"]:
        l.append(f"| {m['arm']} | {m['decoder']} | {m['reasonable']} | {m['unique']}/{m['reasonable']} | {m['novel_unique']}/{m['unique']} | {m['hit']}（{m['hit']}/{m['reasonable']}） | {m['fingerprint_mean_distance']:.3f} | {m['raw_length_mean']:.2f} | {100*m['ngram_repeat4']:.2f}% | {m['early_eos_certified']} | {m['unique_per_gpu_min']:.2f} | {m['unique_per_service_min']:.2f} |")
    l += ["","| 配对对照 | 合理 Δpp | 唯一 Δpp | 双命中 Δpp |",
          "|---|---|---|---|"]
    for name,r in gen["contrasts"].items():
        l.append(f"| {name} | {interval(r['reasonable'],100)} | {interval(r['unique'],100)} | {interval(r['hit'],100)} |")
    l += ["","区间基于同臂共享请求和每 20 条一组配对的 5 块 bootstrap，不能代表训练种子不确定性。全部 C0/C2 列含完整词序列的长度及最终结构的多样性。D 线 CPU 放行失败，无生成评价。 [逐请求](../data/per_request.json) · [MAE、诊断和逐臂计时](../data/generation_comparison.json) · [KV 等价](../data/generation_cache_contract.json)"]
    save("P25_C0_C2_comparison.md","\n".join(l))


def summary(less,ul,gen):
    rows=[]
    for r in less["absolute"]:
        rows.append(dict(route="LESS",stage="cpu_reduction",metric=r["query"],
             seed=r["seed"],arm=r["method"],fraction=r["fraction"],value=r["reduction"]))
    for r in less["contrasts"]:
        rows.append(dict(route="LESS",stage="cpu_contrast",metric=r["query"],seed=r["seed"],
             arm="D5",baseline=r["baseline"],fraction=r["fraction"],value=r["delta"],
             lower=r["ci95"][0],upper=r["ci95"][1],n=r["groups"]))
    for r in less["stability"]:
        for k in ("spearman","mean_jaccard"):
            rows.append(dict(route="LESS",stage="stability",metric=k+"_"+r["query"],seed=r["left"],
              baseline=r["right"],value=r[k],fraction=r["fraction"]))
    for a,r in ul["training"].items():
        for m,v in r["final"].items():
            for k in ("nll","ppl","accuracy"):
                rows.append(dict(route="UL",stage="validation",metric=m+"_"+k,seed=42,
                   arm=a,n=v["tokens"],value=v[k]))
    for m in gen["metrics"]:
        for k,v in m.items():
            if isinstance(v,(int,float)) and k!="seed":
                rows.append(dict(route="UL",stage="generation",metric=k,arm=m["arm"],seed=42,
                   decoder=m["decoder"],n=m["n"],value=v))
    for name,r in gen["contrasts"].items():
        dec,comparison=name.split(":")
        arm,base=comparison.split("-")
        for k,v in r.items():
            rows.append(dict(route="UL",stage="generation_contrast",metric=k,arm=arm,seed=42,
              baseline=base,decoder=dec,n=v["blocks"],value=v["point"],lower=v["ci95"][0],upper=v["ci95"][1]))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (REPORT/"P25_experiment_summary.csv").open("x") as out:
        tab=csv.DictWriter(out,fieldnames=fields)
        tab.writeheader()
        tab.writerows(rows)


def main():
    less=read(HERE/"data/less_results.json")
    ul=read(HERE/"data/ul_results.json")
    gen=read(HERE/"data/generation_comparison.json")
    less_reports(less)
    negative_report()
    ul_reports(ul,gen)
    summary(less,ul,gen)


if __name__=="__main__":
    main()
