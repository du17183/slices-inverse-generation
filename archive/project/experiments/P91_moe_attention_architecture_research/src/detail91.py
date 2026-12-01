"""Measured P91 mechanisms, capacity contrasts and release receipts."""
from collections import defaultdict
import json

import numpy as np

from common91 import ROOT,D,C,SEED,dump,read
from report91 import table,md,point,number,show
import core82

EXPERTS=("DenseExperts","DenseWide","SwitchMass","SharedResidual","CausalSoft")
ATTENTION=("QKNormLate","TalkPostLate")


def role_rows(method,receipt):
    last=receipt.get("visible_route_roles",{})
    out=[]
    for layer,entries in last.items():
        counts={role:np.array(z["selected_counts"][0],dtype=float) for role,z in entries.items()}
        width=max(map(len,counts.values()))
        counts={k:np.pad(v,(0,width-len(v))) for k,v in counts.items()}
        marginal=np.array(list(counts.values())).sum(0)
        marginal=marginal/marginal.sum()
        for key,ref in sorted(counts.items()):
            n=int(ref.sum())
            p=ref/n
            pos=p>0
            kl=float((p[pos]*np.log(p[pos]/marginal[pos])).sum())
            out.append([method,layer,key,n," / ".join(number(float(100*x),1) for x in p),number(kl,4)])
    return out


def flops():
    core82.OUT=ROOT
    order,lock=core82.tape(20000,SEED)
    lengths=np.array([len(x["ids"])-1 for x in core82.rows(20000)])[order]
    assert lengths[:lock["step"]].sum()==2000000
    b=order.shape[1]
    s=lengths.max(1)+1
    d,h,v=512,2048,183
    ffn=4*d*h
    common=b*s*(16*(8*d*d+ffn)+4*d*d+2*d*v)+2*b*8*d
    triangle=16*4*d*b*(s*(s+1)//2)
    rectangle=16*4*d*b*s*s
    slots={m:{} for m in ("MLE",*EXPERTS,*ATTENTION)}
    for arm,x in slots.items():
        additions=0.
        if arm in ("DenseExperts","DenseWide"):
            additions+=2*3*ffn*b*s
        if arm=="CausalSoft":
            additions+=2*ffn*b*s
        if arm in ("DenseExperts","SwitchMass","SharedResidual","CausalSoft"):
            additions+=2*2*d*4*b*s
        if arm in ("SwitchMass","SharedResidual"):
            additions+=2*2*d*4*b*s
        if arm=="TalkPostLate":
            additions+=4*2*b*s*s*8*8
        for stem in ("tokens","clock60","full120","step_2000"):
            p=ROOT/"training"/arm/f"{stem}.json"
            if not p.is_file():
                continue
            q=read(p)
            k=q["step"]
            x[stem]=dict(step=k,tokens=q["totals"]["tokens"],cuda_update_s=q["totals"]["gpu_event_s"],
                         nominal_causal_PFLOP=float((3*(common+triangle+additions))[:k].sum()/1e15),
                         nominal_dense_PFLOP=float((3*(common+rectangle+additions))[:k].sum()/1e15))
    dump(D/"P91_nominal_gemm.json",slots)
    return slots


def diagnostics(gens,comparisons,decisions,owners,shortlist):
    def delta(m,ref="MLE",proxy="ALIGNN",metric="joint",kind="selected"):
        return comparisons.get(f"{kind}/{m}/{ref}",{}).get(f"{proxy}/{metric}")
    def paired(m,ref="MLE"):
        return show(delta(m,ref))
    flop=flops()
    table_rows=[]
    routes=[]
    interpretation=[]
    expert_atlas=[]
    inferences=[]
    for arm in ("MLE",*EXPERTS,*ATTENTION,"ExpertChoice","SoftMoE"):
        if arm not in gens:
            table_rows.append([arm,"—","—","—","—","—","—","NOT RUN"])
            continue
        row=gens[arm]
        table_rows.append([arm,row["parameters"],row["active_parameters"],number(flop[arm].get("tokens",{}).get("nominal_causal_PFLOP"),4),
            number(row["effective_train_gpu_s"]),number(row["max_train_peak_gib"],3),number(row["decode_latency"],4),
            paired(arm) if arm!="MLE" else "基线"])
        fp=ROOT/"training"/arm/"updates.jsonl"
        history=[json.loads(line) for line in fp.read_text().splitlines()][1800:2000]
        if history and history[0]["route"]:
            for i in range(len(history[0]["route"])):
                panel=[r["route"][i] for r in history]
                if "load" not in panel[0]:
                    continue
                a=np.asarray([r["load"] for r in panel])
                mean=a.mean(0)
                active=mean[mean>0]
                entropy=-float((active*np.log(active)).sum())
                routes.append([arm,i," / ".join(number(float(100*x),2) for x in mean),number(entropy,4),
                              number(float(np.mean([r["entropy"] for r in panel])),4),int((mean==0).sum()),
                              number(float(np.mean(np.any(a<.01,axis=-1)))*100),
                              number(float(np.mean([r["drops"] for r in panel])),5)])
        diag=D/"diagnostics"/f"{arm}.json"
        p=read(diag) if diag.exists() else {}
        interpretation.extend(role_rows(arm,p))
        x=p.get("experts") or {}
        for key,profile in x.get("same_hidden_input",{}).items():
            source=x.get("role_conditioned_on_token_and_32position_bin",{}).get(key,{})
            pair=profile["pairs"]
            average=lambda name:float(np.mean([z[name] for z in pair])) if pair else None
            expert_atlas.append([arm,key,profile["n"],number(average("parameter_cosine"),4),
                number(average("same_input_output_cosine"),4),number(average("same_input_relative_l2"),4),
                source.get("matched_groups","—"),number(source.get("plugin_mi_nats_per_all_token"),5),
                number(source.get("permuted_mean_nats"),5),number(profile.get("shared_output_rms"),4)])
        k=p.get("tokens",{})
        if arm in ("MLE",*ATTENTION):
            frac=lambda q: None if q.get("accuracy") is None else 100*q["accuracy"]
            maps=[value for s in p.get("layer_metrics",{}).values() for key,value in s.items() if key.split("/")[0] in {"(0, 6)","(0, 7)","(1, 6)","(1, 7)"} and key.endswith("/attention")]
            avg=lambda key: float(np.mean([q[key] for q in maps])) if maps else None
            prob=p.get("legal_metrics",{}).get("ALL",{}).get("legal_mass")
            inferences.append([arm,number(row["nll"],4),number(frac(k.get("ref_gt96",{})),2),
                number(frac(k.get("PERIOD",{})),2),number(prob,5),number(avg("entropy"),4),
                number(avg("normalized_head_similarity"),4),number(row["alignn"]),paired(arm) if arm!="MLE" else "基线"])
    md("moe_capacity_and_compute_audit",
       "# 容量、激活和计算口径\n\n"+table(
       ["方法","总参数","训练每 token 活跃参数","等 2M Token 矩阵量 PFLOP","总更新 CUDA 秒","峰值 GiB","解码秒/请求","ALIGNN 相对 MLE pp"],table_rows)
       +"\n\n所有原始计时另列。矩阵量按实际 D20000 padded batch 和两流条件位重建，覆盖投影、专家和路由矩阵。softmax、派发、分桶及算子融合不进入该估算。GPU 硬件指令级严格等 FLOPs 未测。CausalSoft 同时计算原 FFN 与四个前缀专家。"
       +"\n\nP90 DenseExperts 质量信号的容量归因，需要查看 P91 同 Seed 的固定宽 FFN、DenseExperts 和激活宽度匹配的 SwitchMass。DenseExperts–DenseWide 同时包含门控与独立偏置差异，参数差 7,168。相同总参的 Sparse–Dense 比较同时改变每 token 工作量。"
       +"\n\n"+table(["同 Seed 比较","主联合 pp [95% CI]","等 Token pp","等 CUDA 60 秒 pp","等持卡 120 秒 pp"],[
         [m+" vs "+ref,paired(m,ref),show(delta(m,ref,kind="tokens")),show(delta(m,ref,kind="clock60")),show(delta(m,ref,kind="full120"))]
         for m,ref in (("DenseExperts","MLE"),("DenseWide","MLE"),("DenseExperts","DenseWide"),("SwitchMass","DenseExperts"),
                       ("SwitchMass","MLE"),("SharedResidual","MLE"),("SharedResidual","SwitchMass"),("CausalSoft","MLE"))])
       +"\n\n[逐保存点矩阵量](../manifests/P91_nominal_gemm.json)。")
    profile_file=D/"P91_cuda_profile.json"
    checks=[]
    if profile_file.exists():
        for m,q in read(profile_file).items():
            d=q.get("rows",{})
            measure=lambda name:float(d.get("aten::"+name,{}).get("gpu_total_us",0.))
            route=sum(v["gpu_total_us"] for k,v in d.items() if k.endswith("/route"))
            expert=sum(v["gpu_total_us"] for k,v in d.items() if "/expert" in k or k.endswith("/shared"))
            checks.append([m,number(q.get("timing_mean_ms"),3),number(route,2),number(expert,2),
                   number(measure("nonzero")+measure("index_select"),2),number(measure("index_add")+measure("index_add_"),2),
                   q.get("status","MEASURED")])
    md("cuda_cost_components","# 选步权重的 CUDA 算子侧写\n\n"+table(
       ["方法","平均完整 forward ms","学习路由投影 µs","专家与共享 µs","索引派发 µs","索引合并 µs","状态"],checks)
       +"\n\n固定 B8、最多 96 个真前缀位置，FP32、TF32 关闭。侧写只含一次记录的 forward 与八次暖身后 CUDA 计时。不同层的 profiler 计数可能重叠，表中算子时间仅用于定位开销，不能求和当作总训练时间。固定路由的额外矩阵与 softmax 包含在完整前向内。\n\n[原始 profiler](../manifests/P91_cuda_profile.json)。")
    md("expert_specialization","# 可见角色与专家分工\n\n"+table(
       ["模型","路由层","末 200 步各专家负载 %","负载熵","每 token 熵","零平均负载专家数","任一专家 <1% 的更新 %","丢弃比例"],routes)
       +"\n\nCausalSoft 负载是连续组合质量，计数表取最大组合权重作为标记，四个专家都会参与输出。两个稀疏臂逐 token 激活一个路由专家。原 Expert Choice 和 SoftMoE 的反例见 [CPU 证据](../manifests/native_router_causality.json)。"
       +"\n\n"+table(["方法","流/层","可见当前/前序角色","n","路由占比 %","相对边际 KL nats"],interpretation)
       +"\n\n"+table(["方法","流:层","真实输入 n","参数余弦","同输入输出余弦","相对输出 L2","词身份×位置内多角色组",
                "条件 MI nats","组内置换 MI 均值","共享输出 RMS"],expert_atlas)
       +"\n\n角色与词身份、位置相关。条件 MI 的置换只在相同可见 Token ID 和 32 位置分组内执行。序列中的 token 有依赖，置换只作描述。共享分支输出幅度及专家差异无法独立证明通用结构学习。跨 Seed 稳定性另需验证。")
    md("attention_mechanism_analysis","# Attention 与结构依赖\n\n"+table(
       ["方法","NLL","远端点 >96 准确 %","周期标签准确 %","C2 合法质量","末两层熵 nats","末两层头相似度","联合 %","相对 MLE pp"],inferences)
       +"\n\n合法质量按真前缀、温度改变后、Top-k/Top-p 前计算。头相似度在混合前的注意力图上统计。后混合矩阵偏离单位阵及各头温度在逐臂诊断。权重变化无法单独证明改善信息使用。"
       +"\n\nC0 与 C2 的共同请求差上差如下。"+table(["方法","C0 与 MLE 差","C2 与 MLE 差","差上差"],[
         [m,show(delta(m,kind="c0")),show(delta(m,kind="c2_subset")),show(comparisons.get(f"decoder_interaction/{m}/ALIGNN/joint"))]
         for m in gens if m!="MLE"]))
    panel=[]
    for m,k in owners.items():
        a=point("c0",k)["ALIGNN"][0]
        b=point("test",k,C["c0_n"])["ALIGNN"][0]
        panel.append([m,C["c0_n"],number(a["joint"]),number(b["joint"]),number(a["unique"]),number(b["unique"])])
    md("C0_C2","# 同请求 C0/C2\n\n"+table(["方法","每解码 n","C0 联合 %","C2 联合 %","C0 合理唯一 %","C2 合理唯一 %"],panel))
    stage=defaultdict(lambda:[0.,0])
    for q in read(ROOT/"logs/gpu_budget.json"):
        work=q["work"]
        phase=work[1] if work[0]=="generate" else {"train":"training","probe":"operator_profile"}[work[0]]
        k=(q["host"],q["card"],q["uuid"],phase)
        stage[k][0]+=q["wall_s"]
        stage[k][1]+=1
    md("resource_receipt","# 持卡资源账本\n\n"+table(["主机","设备","UUID","阶段","实际秒","GPU·h","租约"],[
       [*key,number(s[0],3),number(s[0]/3600,5),s[1]] for key,s in sorted(stage.items())]))
    def better(ref="MLE",kind="selected",methods=(*EXPERTS,*ATTENTION)):
        ans=[]
        for m in methods:
            e=delta(m,ref,kind=kind)
            if e and e["pp"]>0:
                ans.append(f"{m} {show(e)}")
        return "、".join(ans) or "无"
    def metric_mark(m,field):
        return f"{gens[m][field]:.2f}" if m in gens else "—"
    lines=[
       f"DenseExperts 对 MLE {paired('DenseExperts')} pp、DenseWide 对 MLE {paired('DenseWide')} pp，DenseExperts 对 DenseWide {paired('DenseExperts','DenseWide')} pp。单 Seed 且训练成本不同，容量与路由需结合等预算面板。",
       f"相同激活宽度的 SwitchMass 与 SharedResidual 对 MLE 分别 {paired('SwitchMass')} 和 {paired('SharedResidual')} pp。检验同时查看硬件时钟与额外路由开销。",
       f"SharedResidual 对 SwitchMass {paired('SharedResidual','SwitchMass')} pp。分割和共享同时改变，缺少只关共享的独立训练因子。",
       "同一训练 Seed 的专家有可观测角色/边际分布，见专家表。需要可复现的因果或匹配对照才能宣称学习了特定结构模式。",
       "逐路由层报告零负载、低负载及熵。连续软槽与实际硬激活有不同分母。",
       "专家与 Attention 的结构标签准确率为固定留出前缀上的预测指标。完整各角色见诊断。",
       "MoE 相对 MLE 的联合产出正点差为 "+better(methods=EXPERTS)+"。",
       f"QKNormLate 的熵、合法质量和逐头温度见机制表，联合产出 {metric_mark('QKNormLate','alignn')}%。",
       f"TalkPostLate 的可学习后混合与源 P90 的双侧混合分开比较。其联合产出 {metric_mark('TalkPostLate','alignn')}%。",
       "远端点准确率按 96 token 以上的配对教师前缀比较，主生成收益独立。",
       "对 MLE 正点差："+better(),
       "对 K2 正点差："+better("K2"),
       "等 2M 主任务 Token 对 MLE 正点差："+better(kind="tokens"),
       "等 60 秒 CUDA 更新时钟："+better(kind="clock60")+"。等持卡 120 秒："+better(kind="full120")+"。",
       "实际生成延迟和峰值显存见容量表，效率还要求生成和结构非劣。",
       "MoE+Attention 未执行 2×2，交互不可估计。",
       "P89 在本项目未找到独立三 Seed 结果。FixedCoverage 组合无本轮执行证据。",
       "合格的单组件优先顺序为 "+("、".join(shortlist) or "无")+"。结构针对性应源于真实诊断与因果输入。",
       "可申请独立复验的候选为 "+("、".join(shortlist) or "无")+"。第二轮仍需独立决策。",
       "单训练 Seed 只提供筛选证据，第二创新点仍待独立验证。",
    ]
    md("questions","# P91 的 20 项答复\n\n"+"\n\n".join(f"{i}. {x}" for i,x in enumerate(lines,1)))
