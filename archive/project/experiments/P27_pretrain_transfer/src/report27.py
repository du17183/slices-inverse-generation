from collections import Counter
from itertools import combinations
import csv
import json
from pathlib import Path

import numpy as np

from io27 import HERE,PLAN,DATA,read,rows,dump,tab


def write(name,content):
    path=HERE/"reports"/("P27_"+name+".md")
    with path.open("x") as f:
        f.write(content.strip()+"\n")


def cell(x):
    return "未定义" if x is None else f"{x:.4f}"


def paired_ce(stage,arms):
    ref={r["group"]:r for r in rows(stage/arms[0]/"validation_rows.csv")}
    cmp={r["group"]:r for r in rows(stage/arms[1]/"validation_rows.csv")}
    ids=sorted(ref)
    assert set(ids)==set(cmp)
    diff=np.array([float(ref[i]["nll"])-float(cmp[i]["nll"]) for i in ids])
    count=np.array([int(ref[i]["tokens"]) for i in ids])
    assert all(int(cmp[i]["tokens"])==n for i,n in zip(ids,count))
    chosen=np.random.default_rng(270422).integers(len(ids),size=(20000,len(ids)))
    ci=np.quantile(diff[chosen].sum(axis=1)/count[chosen].sum(axis=1),[.025,.975]).tolist()
    return [float(diff.sum()/count.sum()),*ci]


def metrics(d,all_n=False):
    x=d["valid_final"]
    return [cell(x["all"]["nll"]),cell(x["all"]["accuracy"]),cell(x["all"]["eos_nll"]),
            cell(x["all"]["ppl"]),str(d["supervised_tokens"]),str(d["updates"]),
            str(d["exposure_examples"]),str(d["trained_parameters"]),f"{d['gpu_hours']:.5f}"]


def table(header,lines):
    arr=["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |"]
    arr.extend("| "+" | ".join(map(str,row))+" |" for row in lines)
    return "\n".join(arr)


def truth(v):
    return "PASS" if v else "FAIL"


def main():
    seed=PLAN["pilot_seed"]
    stage=HERE/"runs"/str(seed)
    arms=PLAN["arms"]
    all_reports={n:read(stage/n/"training.json") for n in ("pretrain",*arms)}
    pre=all_reports["pretrain"]
    records={k:v for k,v in all_reports.items() if k!="pretrain"}
    eq=read(stage/"equal_compute.json")
    gen=read(stage/"generation_summary.json")
    receipt=read(stage/"gpu_complete.json")
    gstate=read(stage/"hardware.json")
    cache=read(stage/"sampler_contract.json")
    final=pre["valid_final"]["all"]
    preval=[x for x in pre["checkpoints"] if "validation" in x]
    pretrain_table=table(["检查点","更新数","非 PAD token","NLL","PPL","Accuracy","首 EOS NLL"],
        [[x["label"],x["updates"],x["tokens"],*[cell(x["validation"]["all"][k])
          for k in ("nll","ppl","accuracy","eos_nll")]] for x in preval])
    strata=table(["长度层","组","初始 NLL","最终 NLL","最终 EOS NLL"],
        [[k,v["groups"],cell(pre["valid_initial"][k]["nll"]),cell(v["nll"]),cell(v["eos_nll"])]
         for k,v in pre["valid_final"].items() if k!="all"])
    training=[x["training"] for x in pre["checkpoints"] if "training" in x]
    assert len(training)==1
    gradients=[json.loads(r)["gradient_norm"] for r in (stage/"pretrain/updates.jsonl").read_text().splitlines()]
    clean_decrease=all(a["validation"]["all"]["nll"]>=b["validation"]["all"]["nll"] for a,b in zip(preval,preval[1:]))
    write("pretraining_results",f"""
# P27 外部 SLICES 预训练

seed {seed}，固定一轮，共 {pre['updates']} 次更新、{pre['unsupervised_tokens']:,} 个真实目标 token。初始与最终语料、架构及无条件接口一致。训练整轮 NLL {training[0]['nll']:.4f}，Accuracy {training[0]['accuracy']:.4f}。梯度裁剪前范数中位数 {np.median(gradients):.4f}，P95 {np.quantile(gradients,.95):.4f}，最大 {max(gradients):.4f}。训练+验证工作窗 {pre['operating_seconds']:.3f} 秒（{pre['gpu_hours']:.5f} GPU·h）。

{pretrain_table}

{strata}

本轮验证曲线是否逐点下降为 **{clean_decrease}**。观察只覆盖一个 epoch，后续时期的过拟合趋势未知。未启动第二轮预训练。

[完整训练曲线](../runs/{seed}/pretrain/training.json) · [逐更新](../runs/{seed}/pretrain/updates.jsonl)
""")
    report_table=table(["臂","A 验证 NLL","Accuracy","首 EOS NLL","PPL","监督 token","更新","结构曝光","可训练参数","本段 GPU·h"],
                      [[k,*metrics(records[k])] for k in arms])
    ce={x:paired_ce(stage,("T1",x)) for x in ("T0","T0equal","T2","T3")}
    ci=table(["T1 减比较臂","验证 NLL 差","配对 95% CI"],[[k,cell(x[0]),f"[{x[1]:+.4f}, {x[2]:+.4f}]"] for k,x in ce.items()])
    curves=table(["臂","训练前 A 验证 NLL","训练各验证时点 NLL","有限阶段验证变动"],
        [[k,cell(records[k]["valid_initial"]["all"]["nll"]),", ".join(
          cell(p["validation"]["all"]["nll"]) for p in records[k]["checkpoints"] if p["label"].startswith("after_epoch")),
          cell(records[k]["valid_final"]["all"]["nll"]-records[k]["valid_initial"]["all"]["nll"])] for k in arms])
    write("finetuning_results",f"""
# P27 形成能单属性迁移

所有对照用同一 1,847 组、同一条件投影和训练集标准化。主对照各三轮，真实监督 token 完全相同。验证组固定 238，冻结 Test 未用于本轮。T0equal 为 T0 继续监督训练的独立预算比较端点，训练曝光更多。表内时间仅为这一段的训练加验证耗时。Pretrain 只计一次，跨臂成本另列。

{report_table}

{curves}

{ci}

区间按 238 个验证结构组做配对 bootstrap（20,000 次，seed 270422，按真实 token 汇总）。它反映本 checkpoint 下的验证集波动，尚无不同训练 seed 的方差。按序列长度与形成能区间的验证结果在各训练 JSON。形成能为数据库快照标签。

[模型结果目录](../runs/{seed}/)
""")
    timing={}
    for k in arms:
        r=records[k]
        timing[k]=dict(supervised=r["supervised_tokens"],unsupervised=0 if k.startswith("T0") else pre["unsupervised_tokens"],
                updates=r["updates"]+(0 if k.startswith("T0") else pre["updates"]),
                seconds=r["operating_seconds"]+(0 if k.startswith("T0") else pre["operating_seconds"]))
    epochs_exposure=records["T0equal"]["exposure_examples"]/1847
    budget=table(["臂","监督 token","无监督 token","总 token","总更新","总工作时间 s","总 GPU·h"],
                 [[k,v["supervised"],v["unsupervised"],v["supervised"]+v["unsupervised"],v["updates"],
                   f"{v['seconds']:.4f}",f"{v['seconds']/3600:.6f}"] for k,v in timing.items()])
    write("equal_compute_analysis",f"""
# P27 等预算分析

{budget}

**等监督 token。** T0/T1/T2/T3 各 {records['T0']['supervised_tokens']:,} 个，T1 的总工作窗是 T0 的 {timing['T1']['seconds']/timing['T0']['seconds']:.2f} 倍。表中给出每臂承担整轮 B 时的总计算，执行中 T1/T2/T3 复用同一 B 权重。

**等总计算。** T1 含预训练的目标 {eq['target_seconds']:.4f} 秒，T0equal 实测 {eq['direct_seconds']:.4f} 秒，误差 {eq['relative_error']:+.2%}，±1% 门 **{truth(eq['matched'])}**。这个等算力口径为每次 CUDA 同步的训练和验证工作窗，包含数据整理到 GPU、算子和同步，不含冷启动、权重写盘与生成。T0equal 暴露约 {epochs_exposure:.3f} 轮 A。已输出额外曝光和验证曲线。T1−T0equal 的验证 NLL 差 {ce['T0equal'][0]:+.4f}，配对区间 [{ce['T0equal'][1]:+.4f}, {ce['T0equal'][2]:+.4f}]。

完整单卡 Pilot 程序墙钟 {receipt['wall_seconds']:.3f} 秒（{receipt['wall_seconds']/3600:.6f} GPU·h），包括安装后已固定环境的启动核对、训练、验证及全部 C0/C2 采样。CPU 重构的成本单独记录。

[预算配对回执](../runs/{seed}/equal_compute.json) · [实际 GPU 记录](../runs/{seed}/gpu_complete.json)
""")
    gtot=[]
    center=[]
    diversity=[]
    flat=[]
    for k in arms:
        for d in PLAN["decoders"]:
            for group in ("all","center","low","high"):
                s=gen[k][d][group]
                flat.append(dict(arm=k,decoder=d,group=group,train_seed=seed,supervised_tokens=timing[k]["supervised"],
                                 unsupervised_tokens=timing[k]["unsupervised"],training_updates_total=timing[k]["updates"],
                                 train_and_validation_gpu_hours=timing[k]["seconds"]/3600,
                                 validation_nll=records[k]["valid_final"]["all"]["nll"],
                                 **{a:v for a,v in s.items() if a!="failures"}))
            def fmt(s):
                return [s["requests"],s["syntax"],s["parsed"],s["native_graph"],s["reconstructed"],s["reasonable"],
                   s["reasonable_unique"],s["proxy_eligible"],s["proxy_hits"],cell(s["proxy_hit_rate_reasonable"]),
                   cell(s["proxy_mae"]),cell(s["reasonable_unique_per_service_min"])]
            gtot.append([k,d,*fmt(gen[k][d]["all"])])
            center.append([k,d,*fmt(gen[k][d]["center"])])
            a,b,c=[gen[k][d][q] for q in ("all","low","high")]
            diversity.append([k,d,a["reasonable"],a["reasonable_unique"],cell(a["unique_fraction"]),
               a["unique_compositions"],cell(a["element_set_jaccard"]),a["diverse_pairs"],
               cell(b["proxy_mean"]),b["proxy_eligible"],cell(c["proxy_mean"]),c["proxy_eligible"]])
    h=["臂","解码","请求","语法","解析","原生图","重构","合理","合理唯一","代理可用","代理命中","合理分母命中率","代理 MAE","合理唯一/服务分钟"]
    paired_rows=rows(stage/"generation_pair_ci.csv")
    lines=[[r["compare"],r["decode"],r["metric"],f"{float(r['delta_pp']):+.2f}",
             f"[{float(r['lo_pp']):+.2f},{float(r['hi_pp']):+.2f}]"] for r in paired_rows]
    tab(HERE/"reports/P27_experiment_summary.csv",flat)
    write("C0_C2_generation_results",f"""
# P27 C0/C2 生成与形成能代理

seed {seed} 每臂每解码固定 56 请求，主目标 −1.0 有 28 次，−1.35、−0.65 各 14 次响应探针。全部保留。所有模型共用 P16 原始 C0/C2 源码，温度 0.9、top-k 50、top-p 0.9、窗口 415、同批晶系与采样种子。参考/full 与 KV Replay 是否全部通过为 **{cache['all_equal']}**，生产用了 {'KV 缓存' if cache['cached_production'] else '原生完整前缀'}。

### 主目标（−1.0 eV/atom）

{table(h,center)}

### 全部请求

{table(h,gtot)}

全请求命中分母等于请求数，代理 MAE 分母为合理且有有限代理值的端点。合理分母命中率保留代理失败在分母。服务分钟为 GPU 生成墙钟加 CPU 逐请求重构服务时间总和。冻结 OAM-L 与源元素参考的形成能预测称为代理，不作 DFT 核验。响应探针是生成与重构后的幸存结构比较，必须同时看覆盖，详见多样性表。

### 主目标配对差（百分点）

{table(["T1−对照","解码","指标","差值 pp","95% CI pp"],lines)}

按两个中心采样块内请求 ID 配对，分块抽样 bootstrap 10,000 次。仅用于同训练权重的探索区间，不能代替三个训练 seed。两个块内共享随机流，有重复晶体的代表标记在冻结请求顺序上定义。

[逐请求和权重身份](../runs/{seed}/) · [机器指标](P27_experiment_summary.csv) · [开关校验](../runs/{seed}/sampler_contract.json)
""")
    write("diversity_analysis",f"""
# P27 多样性与形成能响应探针

{table(["臂","解码","合理","合理唯一","唯一/合理","独立组成数","元素集合Jaccard距离","有效对数","低目标代理均值","低端点 n","高目标代理均值","高端点 n"],diversity)}

结构去重按同组成候选及双向 StructureMatcher 固定容差。全部请求的唯一计数和中心目标内唯一计数分别独立计算。本轮元素集合距离用于粗尺度覆盖，样本量随重构成功数变化。低、高手工固定目标使用同种子模板和冻结代理口径，观察两个方向及覆盖。缺少有效端点时以未定义呈现，不以零补值。代理条件差不能当成实验物性差。

[按目标逐层机器统计](../runs/{seed}/generation_summary.json)
""")
    ft=table(["臂","可训练参数","A 验证 NLL","微调秒","相对 T1 微调工时","C0 中心合理唯一","C2 中心合理唯一"],
        [[k,records[k]["trained_parameters"],cell(records[k]["valid_final"]["all"]["nll"]),
          cell(records[k]["operating_seconds"]),cell(records[k]["operating_seconds"]/records["T1"]["operating_seconds"]),
          gen[k]["C0"]["center"]["reasonable_unique"],gen[k]["C2"]["center"]["reasonable_unique"]] for k in ("T1","T2","T3")])
    t2_cost=records["T2"]["operating_seconds"]/records["T1"]["operating_seconds"]
    t3_cost=records["T3"]["operating_seconds"]/records["T1"]["operating_seconds"]
    write("freeze_unfreeze_comparison",f"""
# P27 冻结与部分解冻

{ft}

T2/T3 与 T1 从完全相同的预训练权重加载。T2 只训已有两个条件投影，部分解冻 T3 更新双流最后各 2 层、条件投影、融合、norm 和头。T2/T3 的微调成本分别为 T1 的 {t2_cost:.2%} 和 {t3_cost:.2%}，共用预训练成本应另外计入。相同监督 token 下比较验证 NLL 与中心合理唯一，两解码方向分开报告。各臂只跑了一个训练 seed，冻结和部分解冻都无正式 GO。

[预训练来源及可训练参数](P27_initialization_audit.md) · [等计算](P27_equal_compute_analysis.md)
""")
    checks=dict(pretrain_gain=(preval[0]["validation"]["all"]["nll"]-final["nll"]>=PLAN["minimum_pretrain_val_nll_gain"]),
                transfer_val_gain=-ce["T0"][0]>=PLAN["minimum_transfer_val_nll_gain"],equal_compute=eq["matched"])
    by={}
    for d in PLAN["decoders"]:
        a,b,c=[gen[k][d]["center"] for k in ("T1","T0","T0equal")]
        diff=a["reasonable_unique"]-b["reasonable_unique"]
        equal_diff=a["reasonable_unique"]-c["reasonable_unique"]
        ratios=[a["unique_fraction"],b["unique_fraction"]]
        coverage=all(x is not None for x in ratios) and ratios[0]>=PLAN["minimum_relative_unique_fraction"]*ratios[1]
        hh=a["proxy_hits"]-b["proxy_hits"]
        by[d]=dict(gain_count=diff,equal_gain_count=equal_diff,hit_change=hh,diversity_held=coverage,
            pass_decoder=diff>=PLAN["minimum_center_reasonable_unique_gain_count"] and
                        equal_diff>=PLAN["minimum_equal_compute_center_gain_count"] and coverage and
                        hh>=-PLAN["allowed_center_hitrate_loss_count"])
    decision="PILOT_PASS" if all(checks.values()) and any(x["pass_decoder"] for x in by.values()) else "STOP_BEFORE_FORMAL"
    dump(stage/"pilot_decision.json",dict(decision=decision,checks=checks,decoders=by,nll_differences=ce))
    ts=table(["检查","结果"],[[k,truth(v)] for k,v in checks.items()])
    ds=table(["解码","T1−T0 唯一数","T1−T0equal 唯一数","T1−T0 代理命中数","多样性守卫","端点门"],
             [[d,v["gain_count"],v["equal_gain_count"],v["hit_change"],truth(v["diversity_held"]),truth(v["pass_decoder"])]
              for d,v in by.items()])
    write("decision",f"""
# P27 Pilot 判定

**{decision}。** 仅在 seed {seed} 上检验有界训练。三 seed 正式结论和物性科学结论都不由本轮替代。

{ts}

{ds}

1. **预训练收益**。外部训练实际使用 21,680 条，另留 1,141 条。验证 NLL 从 {preval[0]['validation']['all']['nll']:.4f} 到 {final['nll']:.4f}，验证趋势是否逐点下降为 {clean_decrease}。原始 24,668 条中的 A 重复组未摄入。
2. **是否优于直接条件训练**。固定监督量，T1−T0 验证 NLL 为 {ce['T0'][0]:+.4f}，95% CI [{ce['T0'][1]:+.4f},{ce['T0'][2]:+.4f}]。生成增量见表，结论限于该训练 seed。
3. **迁移至条件生成**。以中心合理唯一/全请求、同解码的代理命中和响应探针判断；序列 NLL 的改变不单独作为生成成功。
4. **全冻结**。T2 工程梯度隔离通过，可训练 {records['T2']['trained_parameters']:,} 参数。相对于 T1 的验证 NLL 差为 {-ce['T2'][0]:+.4f}。效果和成本需同时核对。
5. **部分解冻**。T3 相对 T2 的验证 NLL 差为 {records['T3']['valid_final']['all']['nll']-records['T2']['valid_final']['all']['nll']:+.4f}；固定中心端点差异和耗时见专项表。
6. **过拟合**。单轮预训练可判断记录范围内的验证走势，更久训练的过拟合未知。
7. **等总计算**。T1−T0equal 验证 NLL {ce['T0equal'][0]:+.4f}，时间误差 {eq['relative_error']:+.2%}，是否保留生成优势按上表两解码逐项判定。
8. **是否扩展**。{('有条件通过先导门，待独立训练种子复核。' if decision=="PILOT_PASS" else '按已写端点与算力守卫停止扩大。')}
9. **论文定位**。当前可写为可证伪的序列预训练与低监督迁移对照，公开训练信号、生成端点与单位计算量。独立算法创新需要可重复的等算力端点收益和与常规 LM 迁移的机制增量。

本轮用 compute-1 GPU{gstate['card']}、{gstate['gpu_uuid']}，完整 Pilot {receipt['wall_seconds']/3600:.5f} GPU·h。冻结 Test 未参与模型选择、生成调参或模型效果比较。

[预写门槛](../config/pilot.json) · [完整生成](P27_C0_C2_generation_results.md) · [机器裁决](../runs/{seed}/pilot_decision.json)
""")
    print(decision,checks,by)


if __name__=="__main__":
    main()
