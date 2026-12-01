"""Assemble P79 training, paired generation, and decision artifacts from sealed logs."""
from collections import Counter
import csv
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from assets79 import STEPS, trained
from common79 import ARMS, NEW, OPTIONS, OLD, OUT, dump, load_training, read
from data45 import START
from lora79 import adapter_count, adapters, make

LABELS={"F0":"Frozen","F1":"Frozen T1.08","A1":"Full-MLE 25%","A2":"Full-K2 25%",
        "A3":"LoRA-MLE 25%","A4":"LoRA-K2 25%","B1":"Full-MLE 100%","B2":"Full-K2 100%",
        "B3":"LoRA-MLE 100%","B4":"LoRA-K2 100%"}
PAIRS=[("A3","A1"),("A4","A2"),("A4","B2"),("B4","B2"),("A4","A3"),("B4","B3"),("B3","B1")]
G=1<<30


def write(name,lines):
    (OUT/"reports"/f"P79_{name}.md").write_text("\n".join(lines)+"\n")


def mib(n):
    return n/2**20


def gib(n):
    return n/G if n is not None else None


def f(v,d=2):
    return "—" if v is None else f"{v:.{d}f}"


def ci(r,kind="centered95"):
    return f"[{r[kind][0]:+.2f}, {r[kind][1]:+.2f}]"


def update_log(a):
    path=OUT/"training"/a/"updates.jsonl" if a in NEW else OLD/"training"/("A1" if a=="B1" else "A2")/"updates.jsonl"
    import json
    out={}
    for s in path.read_text().splitlines():
        q=json.loads(s)
        out[q["step"]]=q
    assert sorted(out)==list(range(1,2001))
    return out


def train_table(selected):
    rows=[]
    protocols={}
    for a,(mode,task,data) in ARMS.items():
        sub,tape=load_training(data)
        original="A1" if a=="B1" else "A2" if a=="B2" else a
        param=read(OUT/"training"/original/"parameters.json")
        total=Counter()
        learn=Counter()
        for v in param.values():
            total[v["group"]]+=v["elements"]
            if v["trainable"]:
                learn[v["group"]]+=v["elements"]
        logs=update_log(a)
        protocols[a]=dict(available_labels=len(sub),trainable=sum(learn.values()),total=sum(total.values()),
               group_all=total,group_trainable=learn,adapter_or_model_payload_bytes=4*sum(learn.values()))
        steps=sorted(set(STEPS)|{selected[a]["step"]})
        for step in steps:
            rec=logs.get(step,{})
            loss=rec.get("generation")
            aux=rec.get("auxiliary")
            idx=tape[:step].ravel()
            per=np.bincount(idx,minlength=len(sub))
            draws=np.array([len(sub[int(i)]["ids"])-1 for i in idx],dtype=np.int32)
            meta=trained(a,step) if step else {}
            assert int(draws.sum())==meta.get("generation_tokens",0)
            if a in NEW and step:
                maybe=OUT/"training"/a/f"resources_{step}.json"
                delta=read(maybe)["parameter_delta_l2"]
            elif a not in NEW and step==2000:
                delta=read(OLD/"training"/original/"done.json")["parameter_delta_l2"]
            else:
                delta={}
            val=meta.get("validation")
            if step==0:
                val=read((OUT if a in NEW else OLD)/"training"/original/"validation_0.json")
            weight_bytes=Path(meta["path"]).stat().st_size if step else START.stat().st_size
            held=meta.get("held_to_save_s",0)
            reserve=meta.get("peak_reserved_bytes",meta.get("full_arm_peak_reserved_bytes"))
            if step and not reserve:
                raise ValueError((a,step,"No peak reading"))
            row=dict(arm=a,step=step,selected=selected[a]["step"]==step,epoch_equivalent=step*32/len(sub),
                    available_labels=len(sub),distinct_exposed=int(np.count_nonzero(per)),
                    min_draws=int(per.min()),max_draws=int(per.max()),median_draws=float(np.median(per)),
                    exposures=int(len(idx)),tokens=int(draws.sum()),auxiliary_tokens=int(np.maximum(draws-1,0).sum()) if task=="K2" else 0,
                    cuda_s=meta.get("synchronized_event_s",0.),update_wall_s=meta.get("synchronized_update_wall_s",0.),
                    hold_to_snapshot_s=held,cuda_step_s=meta["synchronized_event_s"]/step if step else None,
                    peak_reserved_gib=gib(reserve),peak_range="full old run" if a not in NEW else "through step",
                    peak_allocated_gib=gib(meta.get("peak_allocated_bytes")),checkpoint_file_mib=mib(weight_bytes),
                    trainable=sum(learn.values()),total=sum(total.values()),trainable_pct=100*sum(learn.values())/sum(total.values()),
                    type=mode,objective=task,training_nll=loss,aux_loss=aux,validation_nll=val["nll"],
                    updated_group_l2=delta)
            rows.append(row)
    dump(OUT/"manifests/arm_parameter_counts.json",protocols)
    dump(OUT/"training/milestones.json",rows)
    return rows,protocols


def read_test():
    pairs=read(OUT/"test/analysis/pairwise_bootstrap.json")
    main=read(OUT/"test/analysis/metrics.json")
    manifest=read(OUT/"manifests/test_arms.json")
    assert set(manifest)==set(LABELS)
    return {a:main[manifest[a]["case"]] for a in LABELS},pairs,manifest


def gate(rows,pairs):
    evidence={}
    performance=[]
    conditional=[]
    for a,b in [x for x in PAIRS if x[0] in ARMS and ARMS[x[0]][0]=="lora" and x[1] in ARMS
                and ARMS[x[1]][0]=="full"]:
        r=pairs[f"{a} - {b}"]
        rt=r["ALIGNN"]["joint"]
        protection=r["ALIGNN"]["novel"]["delta_pp"]>=-OPTIONS["strict_guard_pp"]-1e-9
        opposite=r["P0"]["joint"]["centered95"][1]<0
        competitive=all(pairs[f"{a} - {frozen}"]["ALIGNN"]["joint"]["centered95"][1]>=-2 for frozen in ("F0","F1"))
        same=ARMS[a][2]==ARMS[b][2]
        advantage=bool(same and rt["delta_pp"]>=OPTIONS["positive_pp"]-1e-9 and rt["centered95"][0]>0 and protection and not opposite and competitive)
        noninferior=bool(rt["centered95"][0]>-OPTIONS["noninferiority_pp"] and protection and not opposite)
        resource=(a,b) in (("A3","A1"),("A4","A2"),("B4","B2"),("B3","B1"))
        # The same-batch, same-device control checks that memory savings are reproducible.
        card_memory=all(
            read(OUT/"runtime"/f"bench_{card}_{a.replace('B','A')}"/"done.json")["peak_reserved"]<
            read(OUT/"runtime"/f"bench_{card}_{b.replace('B','A')}"/"done.json")["peak_reserved"]
            for card in (5,6))
        av,bv=rows[a],rows[b]
        resource_match=(resource and card_memory and rt["delta_pp"]>=-2 and protection and not opposite and competitive
            and av["step"]>0 and bv["step"]>0 and av["trainable"]<bv["trainable"]
            and av["peak_reserved_gib"] is not None and bv["peak_reserved_gib"] is not None
            and av["peak_reserved_gib"]<bv["peak_reserved_gib"]
            and (av["cuda_s"]<bv["cuda_s"] or av["checkpoint_file_mib"]<bv["checkpoint_file_mib"]))
        near_signal=((same and rt["delta_pp"]>=OPTIONS["positive_pp"]-1e-9) or (a,b)==("A4","B2") and rt["delta_pp"]>=-2)
        suggest=bool((resource_match or near_signal) and protection and not opposite and competitive and av["step"]>0)
        evidence[f"{a}-{b}"]=dict(same_data_performance=advantage,noninferior=noninferior,novelty_guard=protection,
                                 opposite_P0=opposite,frozen_competitive=competitive,resource_signal=resource_match,same_batch_memory_saving_both_cards=card_memory,
                                 conditional=suggest,trained_adapter=av["step"]>0)
        if advantage and av["step"]>0:
            performance.append(a)
        if suggest:
            conditional.append(a)
    data=bool(evidence["A4-B2"]["noninferior"] and evidence["A4-B2"]["trained_adapter"])
    verdict="GO · PILOT" if performance or data else "CONDITIONAL GO" if conditional else "STOP"
    dump(OUT/"test/analysis/decision.json",dict(verdict=verdict,performance=performance,data_efficiency=data,
                                  conditional=conditional,evidence=evidence))
    return verdict,performance,data,conditional,evidence


def concentration(selected, contenders):
    lines=["# LoRA 低秩容量"]
    positive=[a for a in dict.fromkeys(contenders) if ARMS[a][0]=="lora" and selected[a]["step"]>0]
    if not positive:
        lines+=["","预设容量分析只在基础 LoRA 有正向证据时开启。已保留训练参数位移、显存和选步证据。"]
        write("lora_capacity_analysis",lines)
        return {}
    torch.set_num_threads(1)
    by={}
    for a in positive:
        meta=trained(a,selected[a]["step"])
        z=torch.load(meta["path"],weights_only=True,map_location="cpu")["model"]
        m=make(a)
        native={name:getattr(parent,attr).linear.weight for name,parent,attr in adapters(m)}
        layer=[]
        for n,w in sorted(native.items()):
            aa,bb=z[n+".a"].numpy().astype(np.float64),z[n+".b"].numpy().astype(np.float64)
            ra=np.linalg.qr(aa.T,mode="reduced")[1]
            rb=np.linalg.qr(bb,mode="reduced")[1]
            sv=np.linalg.svd(rb@ra.T,compute_uv=False)*OPTIONS["alpha"]/OPTIONS["rank"]
            norm=float(np.linalg.norm(sv))
            p=sv/sv.sum() if norm else sv
            valid=p[p>0]
            er=float(np.exp(-(valid*np.log(valid)).sum())) if norm else 0
            rel=norm/float(torch.linalg.vector_norm(w))
            layer.append(dict(module=n,kind="FFN" if ".mlp." in n else "Attention",singular=sv.tolist(),
                     effective_rank=er,numerical_rank=int((sv>sv[0]*1e-3).sum()) if norm else 0,
                     norm=norm,relative_norm=rel))
        assert len(layer)==adapter_count(m)==96
        by[a]=layer
        del m
    dump(OUT/"test/analysis/lora_spectra.json",by)
    lines+=["","对获正向证据且实际更新的入选适配器计算 `ΔW=(α/r)BA`。用薄 QR 后对 8×8 小矩阵求 SVD。有效秩为归一化奇异值熵的指数。数值秩阈值为各模块首奇异值的 0.1%。",
       "","| 臂 | 模块 | n | 有效秩 min/median/max | 位移范数中位 | 相对位移中位 |","|---|---|---:|---|---:|---:|"]
    for a,v in by.items():
        for typ in ("Attention","FFN"):
            subset=[r for r in v if r["kind"]==typ]
            q=[r["effective_rank"] for r in subset]
            lines.append(f"| {a} | {typ} | {len(q)} | {min(q):.2f} / {statistics.median(q):.2f} / {max(q):.2f} | {statistics.median(r['norm'] for r in subset):.4g} | {statistics.median(r['relative_norm'] for r in subset):.4g} |")
    lines+=["","这些谱描述已训练 ΔW，无法识别增加或减少某层秩带来的因果收益。没有任何自适应秩训练。","",
             "[逐模块谱与范数](../test/analysis/lora_spectra.json)"]
    write("lora_capacity_analysis",lines)
    return by


def train_report(rows,protocols,sel,jobs):
    lines=["# 实测训练轨迹与资源",
        "",
        "总体为 6 个新训练臂及 2 个通过身份复核的历史全参数臂。同步时间取每个更新的 CUDA 事件区间，包含前向、反向、裁剪和优化器。分配／保留峰值来自本进程 PyTorch，历史只封存整臂保留峰值。时钟含共享卡排队，旧方法还运行额外梯度诊断。文件大小为原保存件，历史全量 checkpoint 内含优化器，后表另报可比较的 FP32 参数净大小。新训练第 1500 步未作单独快照。",
        "",
        "| 臂 | Step | 开发选中 | NLL | 训练主 CE | K2 CE | 曝光 | 不同结构 | 重复中位 | 主 Token | K2 Token | 同步秒 | 保存点墙钟秒 | 峰值 allocated/reserved GiB | 快照 MiB |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['step']} | {'✓' if r['selected'] else ''} | {f(r['validation_nll'],4)} | {f(r['training_nll'],4)} | {f(r['aux_loss'],4)} | {r['exposures']:,} | {r['distinct_exposed']:,} | {r['median_draws']:.0f} | {r['tokens']:,} | {r['auxiliary_tokens']:,} | {r['cuda_s']:.2f} | {r['hold_to_snapshot_s']:.2f} | {f(r['peak_allocated_gib'])} / {f(r['peak_reserved_gib'])} | {r['checkpoint_file_mib']:.2f} |")
    lines+=["","| 臂 | 可训练 / 总参数 | 可训练占比 | 原始条件层学习 / 总数 | LoRA 可训练 | K2 可训练 | FP32 可训练权重 MiB |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for a,p in protocols.items():
        l,t=p["group_trainable"],p["group_all"]
        lines.append(f"| {a} | {p['trainable']:,} / {p['total']:,} | {100*p['trainable']/p['total']:.2f}% | {l.get('condition',0):,} / {t.get('condition',0):,} | {l.get('lora',0):,} | {l.get('k2_auxiliary',0):,} | {mib(p['adapter_or_model_payload_bytes']):.2f} |")
    lines+=["","按卡持有时间计入工程、训练、选步、主测试与辅助比较。CPU 重构和属性预测不占用卡。",
            "",
            "| 工作 | 实际 GPU·h |","|---|---:|"]
    cats=Counter()
    for j in jobs:
        cats[j["work"][1]]+=j["wall_s"]/3600
    lines.extend(f"| {a} | {b:.6f} |" for a,b in cats.items())
    lines+=["",f"本轮合计 {sum(cats.values()):.6f} GPU·h。原历史训练成本在对照表另列。",
            "",
            "[GPU 账本](../logs/gpu_budget.json) · [训练数据表与参数位移](../training/milestones.json) · [封存选步](../manifests/selected_steps.json)"]
    write("training_results",lines)


def gen_report(m,mp,pairs,owner,test_n):
    lines=["# P79 独立 C2 生成评价",
        "",
        f"每臂 {test_n} 条配对请求，{test_n//20} 个生成批。每种方法的检查点由独立开发请求锁定，温度 1.08 只用于 F1。形成能为代理值。下表百分比统一以全部生成请求为分母。MAE 在各代理有观测的合理结构上计算。E3 距离在各自合理唯一结构上计算。严格库为原监督库，扩展库使用 P65 联合参考。",
        "",
        "| 臂 | Step | 合理 % | 合理唯一 % | 严格库外 % | 扩展库外 % | ALIGNN 联合 % | P0 联合 % | ALIGNN/P0 覆盖 % | ALIGNN/P0 MAE | 实际微调曝光匹配 % | 重复 % | E3 几何距离 | GPU 解码秒 | CPU worker 秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,item in m.items():
        q,z=item["metrics"]["ALIGNN"],item["metrics"]["P0"]
        n=item["n"]
        lines.append(f"| {a} {LABELS[a]} | {owner[a]['step']} | {q['reasonable']:.2f} | {q['unique']:.2f} | {q['novel']:.2f} | {q['expanded_novel']:.2f} | {q['joint']:.2f} | {z['joint']:.2f} | {100*q['valid']/n:.2f} / {100*z['valid']/n:.2f} | {f(q['mae'],4)} / {f(z['mae'],4)} | {item['actually_exposed_train_pp']:.2f} | {item['duplicate_pp']:.2f} | {f(item['diag']['geometry_mean'],4)} | {item['generate_s']:.2f} | {item['cpu_worker_s']:.2f} |")
    lines+=["","| 比较 | Δ ALIGNN pp | 相对变化 % | 95% CI pp | 原始 95% CI pp | Δ 严格库外 pp | Δ P0 pp | P0 95% CI pp | Δ 同步 GPU 秒 |",
       "|---|---:|---:|---|---|---:|---:|---|---:|"]
    for key,val in pairs.items():
        a,b=key.split(" - ")
        q=val["ALIGNN"]["joint"]
        p=val["P0"]["joint"]
        d=mp[a]["cuda_s"]-mp[b]["cuda_s"]
        lines.append(f"| {key} | {q['delta_pp']:+.2f} | {f(q['relative_pct'])} | {ci(q)} | {ci(q,'raw95')} | {val['ALIGNN']['novel']['delta_pp']:+.2f} | {p['delta_pp']:+.2f} | {ci(p)} | {d:+.2f} |")
    r=read(OUT/"test/reconstruction/formal_receipt.json")
    s=read(OUT/"test/evaluators/receipt_78.json")
    lines+=["",f"测试重构整阶段墙钟 {r['wall_s']:.1f} 秒，包含等待 GPU 输入。独立 ALIGNN 阶段墙钟 {s['wall_s']:.1f} 秒。CPU worker 时间可并行，不能与单卡时间直接相加。去重与新颖度只相对冻结参考库。第 0 步臂共享 F0 物理端点，逻辑表仍逐臂保留。Bootstrap 的不确定度来自配对生成批，共用一个训练种子。95% CI 为点估计中心化版本，同时展示原百分位。",
            "",
            "[逐臂明细](../test/analysis/metrics.json) · [4,000 次配对差与区间](../test/analysis/pairwise_bootstrap.json) · [请求](../manifests/test_requests.json)"]
    write("generation_results",lines)


def efficiency(resources,params,pairs):
    comp=read(OUT/"comparability/analysis/pairwise_bootstrap.json")
    aliases=read(OUT/"manifests/compute_arms.json")
    cases=read(OUT/"comparability/configs/cases.json")
    m=read(OUT/"comparability/analysis/metrics.json")
    lock=read(OUT/"configs/compute_lock.json")
    lines=["# 数据、参数与计算效率",
           "",
           "微调数据量、重复曝光和同步 GPU 时间分别统计。等曝光固定 500 次更新、每臂 16,000 次样本曝光。Token 量随数据子集长度而变。等计算采用实际 CUDA 事件时间，对照时钟目标为 %.3f 秒。历史臂材料据已记录的实际更新时钟，两个新时钟样本的 GPU 毫秒不插值。"%lock["common_event_s"],
           "",
           "| 配对测试 | 臂 | Step | 独立微调池大小 | 曝光 | Token | CUDA 秒 | 时钟偏差 % | ALIGNN 联合 % | 严格库外 % | P0 联合 % |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for kind,arms in aliases.items():
        for a,key in arms.items():
            q,r=cases[key],m[key]["metrics"]
            sec=q["synchronized_event_s"]
            lines.append(f"| {kind} | {a} | {q['step']} | {params[a]['available_labels']} | {q['exposures']} | {q['generation_tokens']} | {sec:.3f} | {(sec/lock['common_event_s']-1)*100:+.2f} | {r['ALIGNN']['joint']:.2f} | {r['ALIGNN']['novel']:.2f} | {r['P0']['joint']:.2f} |")
    lines+=["","每个辅助比较共享 100 个全新配对请求，只有 5 个请求批，区间用于显示不确定度。历史额外训练诊断和设备共享变化限制硬件级等 FLOP 推断。",
            "",
            "| 比较 | 500 步 Δ ALIGNN pp 和 95% CI | 等时 Δ ALIGNN pp 和 95% CI |",
            "|---|---|---|"]
    for a,b in PAIRS:
        key=f"{a} - {b}"
        x=comp["equal_exposure"][key]["ALIGNN"]["joint"]
        y=comp["equal_cuda_time"][key]["ALIGNN"]["joint"]
        lines.append(f"| {key} | {x['delta_pp']:+.2f} {ci(x)} | {y['delta_pp']:+.2f} {ci(y)} |")
    lines+=["","| 同卡对照 | Full/K2 计时中位数秒 | LoRA 同目标计时中位数秒 | LoRA/Full | Full/LoRA allocated GiB | Full/LoRA reserved GiB |",
            "|---|---:|---:|---:|---|---|"]
    for card in (5,6):
        for a,b in (("A1","A3"),("A2","A4")):
            x=read(OUT/"runtime"/f"bench_{card}_{a}"/"done.json")
            y=read(OUT/"runtime"/f"bench_{card}_{b}"/"done.json")
            xx=statistics.median(x["synchronized_steps_s"])
            yy=statistics.median(y["synchronized_steps_s"])
            task=ARMS[a][1]
            lines.append(f"| GPU {card} {task} | {xx:.5f} | {yy:.5f} | {yy/xx:.3f} | {gib(x['peak_allocated']):.2f} / {gib(y['peak_allocated']):.2f} | {gib(x['peak_reserved']):.2f} / {gib(y['peak_reserved']):.2f} |")
    lines+=["","各步骤计时包含前向、反向、梯度裁剪和更新，GPU 校验另入持卡账。所有训练都沿同一学习率，未实施不对称调参。峰值保留显存反映本进程最高值，邻居进程占用只记在资源观测。主评估与开发计入持卡账，资源图的横轴只计选中快照所需训练时间。Step0 不作为训练显存观察。",
            "",
            "[等时锁](../configs/compute_lock.json) · [配对结果](../comparability/analysis/pairwise_bootstrap.json) · [Pareto 图](../figures/P79_pareto.pdf)"]
    write("data_parameter_compute_efficiency",lines)


def decision_report(verdict,data,m,pairs,res,sel,evidence,perf,cond,capac):
    x=pairs["A4 - B2"]["ALIGNN"]["joint"]
    y=pairs["A4 - A2"]["ALIGNN"]["joint"]
    strong=max(("F0","F1"),key=lambda a:m[a]["metrics"]["ALIGNN"]["joint"])
    retained=[a for a in ("A3","A4","B3","B4") if sel[a]["step"] and
              pairs[f"{a} - F0"]["ALIGNN"]["novel"]["delta_pp"]>=-5]
    recommended=None
    if perf or data:
        recommended="固定参数预算的结构感知低秩容量分配的单次消融" if capac and any(
            np.ptp([x["effective_rank"] for x in spec])>=2 for spec in capac.values()) else "固定 rank 的独立低资源数据子集复验"
    elif cond:
        recommended="固定 rank 的独立低资源数据子集复验"
    nextlines=["# 下一候选", "",f"裁决 **{verdict}**。"]
    if recommended:
        nextlines+=["",f"唯一后续方向为**{recommended}**。以当前最佳的合格选中快照和原配对协议为锚，提前锁定数据抽样、暴露量与资源门。当前是单训练种子探索，后续实验需要单独的决定。"]
        if "结构感知" in recommended:
            nextlines+=["","形成可检验的假设需用同等参数预算同时比较标准 LoRA、AdaLoRA 和普通层冻结，并把增益锁定到真实生成联合端点。低秩谱只提供分配候选，任何层的秩需求仍待消融。"]
    else:
        nextlines+=["","常规 LoRA 参数效率已由结构计数确认。当前实验未给出在强冻结与 Full/K2 对照下可强化为独立机制的收益证据。归档该配置及其资源数据。"]
    nextlines+=["","原有 P78 STOP-BSP 保留。固定秩容量谱用于观察，训练配置来自标准 LoRA 和全参数 MLE/K2 对照。"]
    write("next_algorithm_recommendation",nextlines)
    lines=["# P79 最终决定", "",f"**{verdict}**。同数据性能门通过的适配器为 {', '.join(perf) or '无'}。25% 数据 LoRA-K2 的非劣效门{'通过' if data else '未通过'}。",
           "",
           f"A4−B2 的 ALIGNN 联合产出差为 **{x['delta_pp']:+.2f} pp**，95% CI {ci(x)}，预设非劣效下界为 −2 pp。A4−A2 为 **{y['delta_pp']:+.2f} pp**，95% CI {ci(y)}。本轮联合产出最高的冻结对照为 {LABELS[strong]}，命中联合率 {m[strong]['metrics']['ALIGNN']['joint']:.2f}%。",
           ""]
    frozen_ref=pairs["A4 - F0"]["ALIGNN"]["joint"]
    temp_ref=pairs["A4 - F1"]["ALIGNN"]["joint"]
    xnov=pairs["A4 - A2"]["ALIGNN"]["novel"]
    r25,r100=res["A4"],res["B2"]
    lines+= [f"A4 用 {r25['available_labels']} 个带标签结构，B2 用 {r100['available_labels']} 个。"
              f"独立测试中的 A4−F0 为 {frozen_ref['delta_pp']:+.2f} pp，95% CI {ci(frozen_ref)}。"
              f"与温度基线相比为 {temp_ref['delta_pp']:+.2f} pp，95% CI {ci(temp_ref)}。"
              f"相对同数据 Full-K2 的严格库外合理唯一率差为 {xnov['delta_pp']:+.2f} pp，95% CI {ci(xnov)}。",
              "",
              f"所选权重的 A4/B2 样本曝光为 {r25['exposures']:,}/{r100['exposures']:,}，"
              f"同步训练时钟为 {r25['cuda_s']:.2f}/{r100['cuda_s']:.2f} 秒。"
              f"低资源结论仅涉及可用标注结构数，A4 对应较多的重复训练。",
              "",
              "同卡同批短基准的 LoRA 峰值已分配显存高于匹配的 Full，K2 单步耗时的相对方向随两张共享卡变化。",
              "",
              "| 比较 | ALIGNN 差值与 95% CI | 严格库外差 | P0 差 | 同步训练秒差 |",
           "|---|---|---:|---:|---:|"]
    for a,b in PAIRS:
        q=pairs[f"{a} - {b}"]
        r=q["ALIGNN"]["joint"]
        lines.append(f"| {a}−{b} | {r['delta_pp']:+.2f} pp {ci(r)} | {q['ALIGNN']['novel']['delta_pp']:+.2f} pp | {q['P0']['joint']['delta_pp']:+.2f} pp | {res[a]['cuda_s']-res[b]['cuda_s']:+.2f} |")
    m25=pairs["A4 - A3"]["ALIGNN"]["joint"]
    m100=pairs["B4 - B3"]["ALIGNN"]["joint"]
    exp=read(OUT/"comparability/analysis/pairwise_bootstrap.json")
    ee=exp["equal_exposure"]["A4 - A2"]["ALIGNN"]["joint"]
    ec=exp["equal_cuda_time"]["A4 - A2"]["ALIGNN"]["joint"]
    ed=exp["equal_cuda_time"]["A4 - B2"]["ALIGNN"]["joint"]
    selected_text=", ".join(f"{a}={q['step']}" for a,q in sel.items())
    lines+=["","## 对用户问题的核查",
            "",
            "1. 标准 LoRA 工程合同通过。形成能条件生成的应用价值由上述性能、数据及资源门分开判断。",
            f"2. 入选且训练过的 LoRA 臂中，{', '.join(retained) or '无'}的严格库外率点估计在相对 F0 的 5 pp 范围内。该探索性护栏见逐比较区间。",
            f"3. D25 的实际曝光集匹配率，A3/A1 为 {m['A3']['actually_exposed_train_pp']:.2f}%/{m['A1']['actually_exposed_train_pp']:.2f}%，A4/A2 为 {m['A4']['actually_exposed_train_pp']:.2f}%/{m['A2']['actually_exposed_train_pp']:.2f}%。匹配只能量化重复出现结构，微调造成记忆需要另作因果检验。",
            "4. 25% 数据下分别判断 A3−A1、A4−A2，两种训练目标各有独立布置。",
            f"5. 25% 下 A4−A3 为 {m25['delta_pp']:+.2f} pp {ci(m25)}，100% 下 B4−B3 为 {m100['delta_pp']:+.2f} pp {ci(m100)}。",
            f"6. 与 100% Full-K2 比，A4 的非劣效门{'通过' if data else '未通过'}。两者的主终点及结构条件均在独立测试上验证。",
            "7. 统计区间按生成批配对，证据支持同一训练起点及一次低资源抽样的 pilot。跨训练种子和数据子集的结论仍待验证。",
            f"8. 等曝光 A4−A2 为 {ee['delta_pp']:+.2f} pp {ci(ee)}。",
            f"9. 等 CUDA 事件时间 A4−A2 为 {ec['delta_pp']:+.2f} pp {ci(ec)}，A4−B2 为 {ed['delta_pp']:+.2f} pp {ci(ed)}。每臂 100 条配对请求。",
            "10. 速度和显存在资源表给出实测。CUDA 事件时间受共享卡和训练序列长度影响，实际持卡时间另计。",
            "11. 性能与参数取舍看 Pareto 和同数据比较。历史 Full 模型的存盘件含优化器，按可训练 FP32 参数净字节另比较。",
            "12. K2 在相同 LoRA 与数据预算内的独立贡献由 A4−A3、B4−B3 检验。该对照与 K2 在全参数训练的作用区分开。",
            f"13. 普通选步锁定位置为 {selected_text}，该规则允许选择不微调。",
            f"14. {'已保存入选正向适配器的各模块谱和相对位移。' if capac else '预设容量分析未触发，机械梯度和参数位移数据保留。'}",
            f"15. {'本轮证据只支持所列唯一后续方向的独立验证。' if recommended else '当前证据不支持启动 AdaLoRA 或动态 rank。'}",
            "16. 原样实现 LoRA 的参数节约属于已有算法。独立机制需证明超越固定秩的独立收益。",
            f"17. {recommended or '现阶段无获准的算法深化方向'}。",
            "18. 本轮结论为单训练种子、代理形成能和固定 C2 推理下的 pilot 晋级判定。成为第二核心算法需独立结果及超出标准 LoRA 的机制证据。",
            "",
            "[机器可读门禁](../test/analysis/decision.json) · [主结果](P79_generation_results.md) · [下一步](P79_next_algorithm_recommendation.md)"]
    write("final_decision",lines)


def summary_csv(m,resources,owner):
    rows=[]
    for a,item in m.items():
        row=resources[a].copy()
        row.pop("updated_group_l2",None)
        r=item["metrics"]["ALIGNN"]
        r0=item["metrics"]["P0"]
        row.update(method=LABELS[a],planned_decoding="C2",temperature=owner[a]["temperature"],
                   n_requests=item["n"],reasonable_pp=r["reasonable"],unique_pp=r["unique"],
                   strict_novel_pp=r["novel"],expanded_novel_pp=r["expanded_novel"],ALIGNN_joint_pp=r["joint"],
                   P0_joint_pp=r0["joint"],ALIGNN_mae=r["mae"],P0_mae=r0["mae"],
                   ALIGNN_coverage_pp=100*r["valid"]/item["n"],P0_coverage_pp=100*r0["valid"]/item["n"],
                   actual_exposure_match_pp=item["actually_exposed_train_pp"],
                   known_training_pool_match_pp=item["exposure"]["train"],
                   repeat_pp=item["duplicate_pp"],geometry_mean=item["diag"]["geometry_mean"],
                   inference_s=item["generate_s"],reconstruction_worker_s=item["cpu_worker_s"],
                   weight_sha256=owner[a]["sha256"])
        rows.append(row)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/"reports/P79_experiment_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    assert read(OUT/"configs/decision_details.json")["same_data_performance_gain_pp"]==OPTIONS["positive_pp"]
    selected=read(OUT/"manifests/selected_steps.json")["selected"]
    rows,params=train_table(selected)
    m,p,owner=read_test()
    resources={r["arm"]:r for r in rows if r["selected"]}
    for a in ("F0","F1"):
        resources[a]=dict(arm=a,step=0,available_labels=0,exposures=0,tokens=0,cuda_s=0.,
                          trainable=0,peak_reserved_gib=None,checkpoint_file_mib=mib(START.stat().st_size))
    held=read(OUT/"logs/gpu_budget.json")
    assert all(q["status"] is not None for q in held) and sum(q["wall_s"] for q in held)<=OPTIONS["total_gpu_s"]
    t=next(iter(m.values()))["n"]
    assert all(v["n"]==t for v in m.values())
    verdict,perf,d,cond,evidence=gate(resources,p)
    capac=concentration(selected,[*perf,*(["A4"] if d else []),*cond])
    train_report(rows,params,selected,held)
    gen_report(m,resources,p,owner,t)
    efficiency(resources,params,p)
    decision_report(verdict,d,m,p,resources,selected,evidence,perf,cond,capac)
    summary_csv(m,resources,owner)
    print("VERDICT",verdict,"n",t,"selected",{a:r["step"] for a,r in selected.items()},
          "used GPU·h",sum(q["wall_s"] for q in held)/3600,flush=True)


if __name__=="__main__":
    main()
