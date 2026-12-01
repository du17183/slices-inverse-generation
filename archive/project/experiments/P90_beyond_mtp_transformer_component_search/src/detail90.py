"""Summarize falsifiable mechanisms and measured costs after the primary report."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common90 import ROOT, D, ARMS, C, dump, read
from report90 import md, table, number, point, result, show

FAMILIES = {
    "注意力": ["QKNorm", "TalkingHeads", "Sigmoid"],
    "前馈和专家": ["SwiGLU", "GEGLU", "SwitchMoE", "FineSharedMoE", "DenseExperts"],
    "归一化和残差": ["NormFormer", "SandwichLN", "LayerScale"],
    "位置编码": ["CoPE", "FIRE", "ALiBi", "RoPE"],
    "动态深度": ["CausalMoD", "RecurrentDepth"],
    "嵌入和输出": ["FactorEmb", "TieHead"],
}

def batch_columns(name):
    path = ROOT / "training" / name / "updates.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]

def load_summaries(arm,updates):
    rows=[]
    for suffix,panel in [("1–200",updates[:200]),("1801–2000",updates[1800:2000])]:
        present=[row["route"] for row in panel if row.get("route")]
        if not present:
            continue
        for layer in range(len(present[0])):
            one=[r[layer] for r in present]
            if "load" not in one[0]:
                continue
            rec=np.asarray([r["load"] for r in one],dtype=float)
            avg=rec.mean(axis=0)
            rows.append([arm,suffix,layer+1,len(one),", ".join(number(100*z) for z in avg),
                         number(float(np.mean([v["entropy"] for v in one])) ,4),
                         number(float(np.mean([v.get("drops",0) for v in one])),5),
                         number(float(np.mean(np.any(rec<.01,axis=1)))*100),
                         number(float(np.mean(np.any(rec>.90,axis=1)))*100)])
    return rows

def diagnostics(gens, paired, decision, owners, shortlist):
    def d(arm,metric="joint",ref="MLE",proxy="ALIGNN"):
        return paired.get(f"selected/{arm}/{ref}",{}).get(f"{proxy}/{metric}")
    defs={}
    for name,methods in FAMILIES.items():
        eligible=[m for m in methods if m in gens]
        if not eligible:
            defs[name]="未得到完整正式生成证据。"
            continue
        best=max(eligible,key=lambda x:gens[x]["alignn"])
        s=gens[best]
        defs[name]=f"{best} 的 {s['alignn']:.2f}%，对 MLE {show(d(best))} pp。其余逐臂数据见家族表。"

    data=[]
    MOE=("MLE","SwitchMoE","FineSharedMoE","DenseExperts")
    cost_rows=[]
    for arm in gens:
        j=gens[arm]
        mine=batch_columns(arm)
        if arm in MOE:
            data.extend(load_summaries(arm,mine))
        chosen=j["step"]
        val=read(ROOT/"training"/arm/f"step_{chosen}.json") if mine else None
        times=[q["gpu_event_s"] for q in mine[50:]]
        cost_rows.append([arm,len(mine),number(float(np.median(times))*1000) if times else "—",
                         number(max((r["grad_norm"] for r in mine),default=None)),
                         number(val.get("validation",{}).get("nll") if val else None,4)])
    md("mechanism_evidence","# 训练曲线与专家负载\n\n"+table(
        ["方法","更新区间","流","更新数","平均负载 %","路由熵","丢弃比例",
         "有专家<1%的更新比例(%)","有专家>90%的更新比例(%)"],data)
       +"\n\n负载按照实际训练日志对 batch 更新取平均。1%/90% 是描述性的分布诊断，未参与放行。稀疏两组各自归一化，四个数字可能合计 200%。全激活的 DenseExperts 无相同意义的 top-k 丢弃。"
       +"\n\n专家是否按结构角色分化，见 [逐臂可见角色原始回执](../manifests/diagnostics/)。单 Seed 内的分工不代表跨 Seed 专长。\n\n"
       +table(["模型","有效更新","CUDA 更新中位 ms","最大裁剪前梯度范数","选步 NLL"],cost_rows))

    from collections import Counter
    roles=[]
    for m in ("SwitchMoE","FineSharedMoE"):
        f=D/"diagnostics"/f"{m}.json"
        if not f.exists():
            continue
        info=read(f)["visible_route_roles"]
        for layer,panel in info.items():
            depth=len(next(iter(panel.values()))["selected_counts"])
            for group in range(depth):
                totals=Counter()
                per={}
                for name,q in panel.items():
                    values=q["selected_counts"][group]
                    per[name]=np.asarray(values,dtype=float)
                    totals.update({j:int(n) for j,n in enumerate(values)})
                marginal=np.asarray([totals[j] for j in range(max(totals)+1)],dtype=float)
                total=marginal.sum()
                p0=marginal/total
                p0[~(p0>0)]=1.
                entropy=-float(np.sum((marginal/total)*np.log(p0)))
                for name,v in sorted(per.items()):
                    cnt=v.sum()
                    p=v/cnt
                    pp=np.pad(p,(0,len(p0)-len(p)))
                    pos=pp>0
                    kl=float(np.sum(pp[pos]*np.log(pp[pos]/p0[pos])))
                    roles.append([m,layer,group+1,name,int(cnt),", ".join(number(100*r) for r in pp),
                                  number(float(np.max(pp))*100),number(kl,4),number(entropy,4)])
    md("expert_specialization","# 已观测角色的专家利用率\n\n"+table(
       ["方法","流/块","路由组","已发生角色","Token","专家占比%","最大占比%","对本组边际 KL nats","本组边际熵 nats"],roles)
       +"\n\n来源为同一留出样本的可见历史角色，输入中无未来目标。KL 只描述当前权重下的角色分工。角色、位置和组成的相关性仍可能解释观察结果。训练负载及丢弃另见[机制](P90_mechanism_evidence.md)。")
    from flop90 import receipts
    workload=receipts()
    snapshots=workload["arms"]
    m=snapshots["MLE"]["tokens"]
    workrows=[]
    for arm,values in snapshots.items():
        for key,q in values.items():
            matrix_ratio=q["minimum_nominal"]/m["minimum_nominal"] if key=="tokens" else None
            workrows.append([arm,key,q["step"],q["main_tokens"],number(q["minimum_nominal"]/1e15,4),
                              number(q["full_rectangle_nominal"]/1e15,4),number(matrix_ratio,5)])
    md("moe_nominal_flops","# MoE 配对的算术工作量\n\n"+table(
       ["方法","保存点","更新步","主任务有效 Token","三角近似 PFLOP","矩形近似 PFLOP","等 Token 三角比率（MLE=1）"],workrows)
       +"\n\n用真实 D20000 tape 回放批长。每流输入另加一个条件位。Switch 与 FineShared 的每 token 线性激活宽度等同 MLE，外加两个 512×4 路由器。DenseExperts 执行四个完整专家。三角与矩形代表理想因果工作量和稠密矩阵工作量，均按线性算子前向与反向 3 倍估算。"
       +"\n\n不计路由选择、索引、归一化、优化器及 Tensor Core 填充。这个结果允许判断同激活预算的近似公平性。严格的 H20 实测 FLOP 对齐未运行，实际代价参考 CUDA 时钟、持卡与延迟。[账本](../manifests/P90_moe_nominal_flops.json)")

    reach=[]
    for arm,key in owners.items():
        rows=read(ROOT/"test"/"analysis"/f"rows_{key}.json")
        by_length={"≤128":[0,0],"129–256":[0,0],">256":[0,0]}
        for row in rows:
            tokens=row.get("tokens")
            length=len(tokens) if isinstance(tokens,list) else (tokens if isinstance(tokens,int) else 0)
            tag="≤128" if length<=128 else ("129–256" if length<=256 else ">256")
            by_length[tag][0]+=1
            by_length[tag][1]+=int(row["reasonable"])
        for name,(n,ok) in by_length.items():
            reach.append([arm,name,n,ok,number(100*ok/n) if n else "—"])
    depth=[]
    for arm in ("MLE","CausalMoD","RecurrentDepth"):
        if arm not in gens:
            continue
        q=batch_columns(arm)[1800:2000]
        per_layer=[float(np.mean([row["route"][i]["active"] for row in q])) for i in range(4)] if arm=="CausalMoD" else []
        gate=[float(np.mean([row["route"][i]["prob"] for row in q])) for i in range(4)] if arm=="CausalMoD" else []
        total=(12+sum(per_layer)) if per_layer else (18 if arm=="RecurrentDepth" else 16)
        depth.append([arm,number(total,3),str([round(100*x,2) for x in per_layer]) or "—",
                      str([round(float(x),4) for x in gate]) or "—",number(gens[arm]["decode_latency"],4)])
    md("length_and_depth","# 生成长度与动态计算\n\n"+table(
        ["模型","生成长度","全部请求","合理数","合理率 %"],reach)
       +"\n\n按输出长度分层用于诊断，长短是结果而非随机化输入。分组的教师强制引用准确率另见家族报告。"
       +"\n\n"+table(["模型","两流每 token 平均块数","路由块实际激活%","平均门概率","正式解码 s/请求"],depth)
       +"\n\n动态模型按末 200 次训练更新平均，共四个路由块。跳过的部分仍可能保留全量训练注意力运算。正式选步是 F0 时，解码成本来自冻结模型。")

    def listdiff(metric, ref):
        rows=[]
        for arm in gens:
            if arm in ("Frozen","FrozenT1.08","MLE","K2","DenseExperts"):
                continue
            p=d(arm,metric,ref)
            if p and p["pp"]>0:
                rows.append((arm,p["pp"],f"{arm} {show(p)}"))
        return "、".join(t for a,b,t in sorted(rows,key=lambda x:-x[1])) or "无"

    def ordered(x):
        return "、".join(x) or "无"
    rows=[]
    source=[]
    for arm,key in owners.items():
        c0=point("c0",key)
        c2=point("test",key,C["c0_n"])
        left=c0["ALIGNN"][0]
        right=c2["ALIGNN"][0]
        dleft=paired.get(f"c0/{arm}/MLE",{}).get("ALIGNN/joint")
        dright=paired.get(f"c2_subset/{arm}/MLE",{}).get("ALIGNN/joint")
        inter=paired.get(f"decoder_interaction/{arm}/ALIGNN/joint")
        rows.append([arm,C["c0_n"],number(left["joint"]),number(right["joint"]),
                     show(dleft),show(dright),show(inter),number(left["unique"]),number(right["unique"]),
                     number(c0["P0"][0]["joint"]),number(c2["P0"][0]["joint"])])
        q=gens[arm]
        ridge=q["px_ridge"]
        source.append([arm,q["n"],number(q["alignn_mae"],4),number(q["p0_mae"],4),
                       number(ridge.get("mae"),4),ridge.get("count","—"),number(q["alignn_coverage"]),
                       number(q["alignn_valid_hits"]),number(q["extended_novel"]),number(q["geometry"],4)])
    md("C0_C2","# 解码器对照与评分器\n\n"+table(
       ["方法","每模式请求","C0 ALIGNN%","C2 ALIGNN%","C0 对 MLE pp","C2 对 MLE pp","差上差 pp",
        "C0 合理唯一%","C2 合理唯一%","C0 P0%","C2 P0%"],rows)
       +"\n\n请求对齐到正式集合首 100 条。两个解码分母独立，差上差按相同请求簇计算，并非比较 100 条 C0 与完整 300 条 C2。"
       +"\n\n"+table(["正式 C2 方法","全部请求","ALIGNN MAE","P0 MAE","仅组成 Ridge MAE","Ridge 可评价数",
                         "ALIGNN 覆盖%","覆盖内命中%","扩展库外%","几何平均距离"],source)
       +"\n\n表二基于完整 300 条，请求分母用于联合等比例。MAE 仅在评分器成功的合理结构上计算，Ridge 的输入只有组成与已冻结特征。")
    reversal=[]
    for m in gens:
        a=paired.get(f"c0/{m}/MLE",{}).get("ALIGNN/joint")
        b=paired.get(f"c2_subset/{m}/MLE",{}).get("ALIGNN/joint")
        if a and b and a["pp"]>0 and b["pp"]<0:
            reversal.append(f"{m}（C0 {show(a)}，C2 {show(b)}）")
    only=[m for m,z in decision.items() if z["decision"]=="PREDICTION IMPROVEMENT ONLY"]
    survivors=ordered(shortlist)
    lines=[
        "原始两流使用因果 SDPA、增量 KV、Pre-LN。审计同时列出独立 Q/K/V 偏置、两组 8 头、每头 64 维。",
        "传统实现包括独立有偏置多头注意力、4× GELU FFN、相加残差、学习式绝对位置和无绑定输出。源权重共 51,370,496 参数。",
        "最易直接对照的数学组件为 QK-Norm、Talking-Heads、GLU、FIRE 和 LayerScale。C2/定长及函数保持的影响在对应家族表核对。",
        defs["注意力"],
        defs["前馈和专家"],
        "两路 MoE 的负载、熵、专家下线和结构角色见机制证据表。当前一个训练 Seed，独立专长和稳定生成优势须看配对结果及复验。",
        defs["归一化和残差"]+"其更新耗时及最大梯度另报，不能仅从这些值断言稳定性提升。",
        defs["位置编码"]+"有匹配的远引用、近引用和序列长度诊断，不把全 Token NLL 当成长距离引用效应。",
        defs["动态深度"]+"效率门由实际耗时、缓存和生成共同判断。",
        defs["嵌入和输出"],
        "正式 ALIGNN 联合产出有正点差的变体，括号区间以 pp 表示。"+listdiff("joint","MLE"),
        "只改善预测："+ordered(only)+"。",
        "同 100 请求下 C0 点差为正且 C2 点差为负："+ordered(reversal)+"。此描述性筛查不参与候选放行。",
        "合理唯一率较 MLE 正点差："+listdiff("unique","MLE")+"。",
        "属性联合产出参见第 11 项及各臂独立 P0。有代理 TA 的门槛与覆盖，结构和性质条件均纳入。",
        "超过 MLE 的点估计如第 11 项。跨 Seed 优势待复验。",
        "超过 K2 的 ALIGNN 联合产出点估计："+listdiff("joint","K2")+"。",
        "P89 独立复验及与 FixedCoverage 的组合本轮未执行。相关性和互补性未确立。",
        "预设的 2×2 候选见组合报告。须分别证明单组件在相同预算有效。",
        "组合全部 NOT RUN。不存在可报告的交互效应估计。",
        f"复验优先候选为 {survivors}。优先级由封存的生成指标、护栏与成本规则给出。",
        "若有候选通过复验，先检验结构引用、事件边界或路由中的可重复失效，再限定一个只用可见前缀的改造。设置同参数和等主任务监督对照。",
        "没有三 Seed 独立生成结果确认第二创新点。当前阶段用于选择是否申请下一阶段。",
    ]
    md("questions","# P90 的 23 项逐问证据\n\n"+"\n\n".join(f"{i}. {s}" for i,s in enumerate(lines,1))
        +"\n\n[结构和代理](P90_generation_results.md) · [历史去重](P90_candidate_deduplication.md) · [分家族训练诊断](P90_mechanism_evidence.md) · [成本](P90_equal_budget_results.md)")

    phases=defaultdict(lambda: [0,0,0])
    for r in read(ROOT/"logs/gpu_budget.json"):
        k=(r["host"],r["card"],r["uuid"],r["work"][0],r["work"][1] if r["work"][0]=="generate" else "所有训练臂")
        phases[k][0]+=1
        phases[k][1]+=r["wall_s"]
        phases[k][2]+=int(r["status"]!=0)
    md("resource_receipt","# P90 持卡账本\n\n"+table(
       ["主机","卡号","UUID","类型","面板","持卡段","累积秒","GPU·h","非零退出"],
       [[*k,v[0],number(v[1],3),number(v[1]/3600,5),v[2]] for k,v in sorted(phases.items())])
       +"\n\n资源管理员账本计入冷启动、必要模型加载、持卡期间 IO 和任何失效尝试。重构和 ALIGNN 在 CPU 上流水执行，其工作量由每阶段回执另行计量。\n\n[GPU账本](../logs/gpu_budget.json) · [逐段进程观测](../logs/gpu_observations.jsonl)")
