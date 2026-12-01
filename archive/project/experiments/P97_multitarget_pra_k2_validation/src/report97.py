"""Create the final scientific and operations reports after all cells complete."""
from collections import Counter
import csv
import json

import numpy as np

from common97 import *
from statistics97 import ci,display

NAMES=tuple(map(display,ARMS))


def table(head,body):
    return "\n".join("| "+" | ".join(str(v).replace("|","/") for v in line)+" | " for line in [head,["---"]*len(head),*body])


def md(name,title,*body):
    (R/f"P97_{name}.md").write_text("# "+title+"\n\n"+"\n\n".join(body)+"\n")


def parse(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def pp(value):
    return f"{value:+.2f}"


def fmt(value,d=2):
    return f"{float(value):.{d}f}" if value is not None and value!="" else "—"


def bounds(value):
    if isinstance(value,str):
        value=json.loads(value)
    return "["+", ".join(pp(x) for x in value)+"]"


def get(p,metric,target="macro",contrast="PRA-K2−K2"):
    return next(e for e in p["contrasts"] if (e["contrast"],e["metric"],e["target"])==(contrast,metric,target))


def table_generation(p,proxy):
    key=proxy+"_joint"
    return table(("方法","训练 Seed","−2.0","−1.5","−1.0","−0.5","宏平均","目标间 SD"),
                 [(r["arm"],r["seed"],*[fmt(x) for x in r[key+"_targets"]],
                   fmt(r[key+"_macro"]),fmt(r[key+"_target_sd"])) for r in p["by_seed"]])


def table_structure(p):
    return table(("方法","目标","合理%","合理唯一%","共同库外%","扩展库外%","E2/Seed","E3/Seed","重复%","几何距离","组成/Seed","长引用比例"),
        [(x["arm"],x["target"],*(fmt(x[m],4 if m in ("geometry_diversity","long_reference_fraction") else 2) for m in
          ("reasonable_pct","reasonable_unique_pct","common_novel_pct","expanded_union_novel_pct","E2","E3",
           "structure_duplicate_pct","geometry_diversity","composition_count","long_reference_fraction"))) for x in p["by_target"]])


def responses(p):
    groups={}
    keys=("slope","intercept","R2","Spearman","macro_MAE","macro_hit_measured","macro_joint")
    for a in NAMES:
        for e in ("ALIGNN","P0"):
            values=[r for r in p["responses"] if r["arm"]==a and r["proxy"]==e]
            assert len(values)==3
            groups[a,e]={k:ci([r[k] for r in values]) if all(r[k] is not None for r in values) else None for k in keys}
    return groups


def assess(p,response):
    a=get(p,"alignn_joint")
    b=get(p,"p0_joint")
    u=get(p,"unique")
    n=get(p,"novel")
    each=[get(p,"alignn_joint",t) for t in TARGETS]
    z=response["PRA-K2","ALIGNN"]["slope"]
    q=response["K2","ALIGNN"]["slope"]
    closer=z and q and abs(1-z["mean"])<abs(1-q["mean"])
    winners=sum(x["mean"]>0. for x in each)
    consistent=sum(x["seed_positive"]==3 for x in each)
    if a["CI"][0]>0 and winners>=2 and consistent and closer and u["mean"]>=0 and n["mean"]>=0 and b["mean"]>=0:
        return "GO","主终点及结构护栏支持继续确认，三个训练 Seed 的证据仍有限。"
    if any(e["CI"][0]>0 for e in each) or (a["mean"]>0 and winners>=2):
        return "CONDITIONAL GO","存在部分目标或宏平均正向信号，至少一项预设的普遍性、Seed 精度、斜率、结构护栏或代理复核条件未闭合。"
    return "STOP","本轮缺乏足够的跨目标属性联合收益。结构产生能力按单独对照保留为消融证据。"


def main():
    p=read(M/"analysis_summary.json")
    assert p["count"]==9600
    swap=parse(R/"P97_condition_swap.csv")
    cells=parse(R/"P97_structure_results.csv")
    proxies=parse(R/"P97_proxy_results.csv")
    response=responses(p)
    decision,why=assess(p,response)
    s1=table_generation(p,"ALIGNN")
    s2=table_generation(p,"P0")
    s3=table_structure(p)
    s4=table(("方法","评价器","响应斜率","斜率 Seed 95%","截距","R²","Spearman","MAE","宏命中%（已评分）","宏联合%"),
       [(a,proxy,fmt(stats["slope"]["mean"],4),bounds4(json.dumps(stats["slope"]["CI"])),
         *(fmt(stats[k]["mean"],4) if stats[k] else "—" for k in ("intercept","R2","Spearman","macro_MAE","macro_hit_measured","macro_joint")))
        for (a,proxy),stats in response.items()])
    s5=table(("方法","训练 Seed","正确 NLL","置换 NLL","置换差","结构 Bootstrap 95%","P82远目标 NLL","正确/置换 top1%"),
        [(display(r["arm"]),r["seed"],fmt(r["NLL_correct"],4),fmt(r["NLL_wrong"],4),fmt(r["delta"],4),bounds4(r["structure95"]),
          fmt(r["NLL_P82_far"],4),f'{100*float(r["accuracy_correct"]):.2f} / {100*float(r["accuracy_wrong"]):.2f}')
          for r in swap if r["role"]=="TOTAL" and r["split"]=="test"])
    leases=[read(f) for f in sorted((H/"logs").glob("gpu*_lease_*.json"))]
    consumed=sum(x["wall_s"] for x in leases)
    assert consumed<=14400 and {r["card"] for r in leases}<={0,6}
    costs=[]
    for a in NAMES:
        values=[q for q in cells if q["arm"]==a]
        blocks=[b for q in values for b in read(T/"analysis"/(q["case"]+".json"))["generation_blocks"]]
        gv=[x["held_segment_s"]/BATCH for x in blocks]
        perf=dict(method=a,requests=sum(int(q["requests"]) for q in values),avg_ms=1000*float(np.mean(gv)),
             p95_ms=1000*float(np.quantile(gv,.95)),gpu_cuda_s=sum(float(q["CUDA_s"]) for q in values),
             geom_s=sum(float(q["p96_reconstruction_worker_s"]) for q in values),gpu_peak_GiB=max(int(q["gpu_peak_allocated_bytes"]) for q in values)/2**30,
             additional_bytes=max(int(q["max_pointer_cache_bytes"]) for q in values),kv_bytes=max(int(q["max_KV_bytes"]) for q in values),
             alignn_s=sum(float(q["ALIGNN_prediction_worker_s"]) for q in values),p0_s=sum(float(q["P0_prediction_worker_s"]) for q in values))
        costs.append(perf)
    s6=table(("方法","请求","推理平均 ms/请求","P95 摊还 ms","CUDA event 秒","P96 累加秒","ALIGNN 秒","P0 秒","GPU 峰 GiB","最大附加 Pointer 字节"),
         [(r["method"],r["requests"],fmt(r["avg_ms"]),fmt(r["p95_ms"]),fmt(r["gpu_cuda_s"]),fmt(r["geom_s"]),fmt(r["alignn_s"]),
           fmt(r["p0_s"]),fmt(r["gpu_peak_GiB"],3),r["additional_bytes"]) for r in costs])
    macro=table(("方法","ALIGNN 宏平均±Seed SD","P0 宏平均±Seed SD","合理唯一宏平均","共同库外宏平均","ALIGNN Seed 95%"),
      [(a,*[f'{d["mean"]:.2f} ± {d["sd"]:.2f}' for d in (ci([x[e+"_joint_macro"] for x in p["by_seed"] if x["arm"]==a]) for e in ("ALIGNN","P0"))],
        *[fmt(np.mean([x[k+"_macro"] for x in p["by_seed"] if x["arm"]==a])) for k in ("reasonable_unique_pct","common_novel_pct")],
        bounds(ci([x["ALIGNN_joint_macro"] for x in p["by_seed"] if x["arm"]==a])["CI"])) for a in NAMES])
    test_swap=[r for r in swap if r["role"]=="TOTAL" and r["split"]=="test"]
    main_c=get(p,"alignn_joint")
    p0=get(p,"p0_joint")
    u=get(p,"unique")
    n=get(p,"novel")
    own=next(c for c in costs if c["method"]=="PRA-K2")
    k2=next(c for c in costs if c["method"]=="K2")
    ratio=100*(own["avg_ms"]/k2["avg_ms"]-1)
    pair_table=table(("指标","目标","均值差 pp","各训练 Seed","Seed 95% CI","条件于这三个权重的请求 Bootstrap 95%","分层 Bootstrap 95%"),
        [(e["metric"],e["target"],pp(e["mean"]),", ".join(map(pp,e["seed_deltas"])),bounds(e["CI"]),bounds(e["paired_request95"]),bounds(e["hierarchical95"]))
         for e in p["contrasts"] if e["contrast"]=="PRA-K2−K2" and e["metric"] in ("alignn_joint","p0_joint","unique","novel")])
    md("generation_results","P97 四目标正式生成",
       "9,600/9,600 已释出逐请求收据。表格数值为联合产出率百分比，所有失败和未决留在总请求分母。PRA 在表内记 PRA-MLE。",
       "## ALIGNN",s1,"## P0",s2,"## 与重构联合的最终状态",table(("终态","请求数"),p["status_counts"].items()),
       "[逐请求索引](../data/P97_request_index.csv) · [逐目标结果](P97_per_target_results.csv)")
    md("multitarget_control_analysis","P97 四目标形成能响应",
       "每个训练 Seed 对四目标的可评分合理结构均值做线性拟合，各目标等权。表中斜率等为三个 Seed 的算术均值。CIF 成功条件可能选择性改变观察到的能量分布。",
       s4,"各目标的均值、中位数、MAE、误差带、两两分布重叠和 Wasserstein 距离见原表。分布重叠固定用宽 0.25 eV/atom 直方桶和两端溢出桶。",
       "[拟合逐 Seed](P97_condition_response.csv) · [误差分布和命中漏斗](P97_proxy_results.csv) · [目标两两重叠](P97_pairwise_target_overlap.csv)")
    md("condition_swap_results","P97 CPU 条件交换与角色归因",
       "验证集 238 组和独立测试集 238 组分开，边际保持的错配为每个 split 的排序标签循环平移一半。P82 最远固定目标作为另一错条件。同一序列、前缀、晶系和模型权重。两套错条件均用 CPU 推理，角色切分复用这些 CPU logits。",
       s5,"节点声明、U、V、周期、EOS 和头部的 NLL 与 Token accuracy 均保留。验证集关联历史选步，主表只列独立测试。NLL 条件诊断不足以单独说明自由生成或真实 DFT 命中。",
       "[完整 CPU 交换记录](P97_condition_swap.csv) · [测试/验证名单](../manifests/condition_swap_roster.sha256)")
    md("structure_property_tradeoff","P97 四目标结构与属性权衡",s3,
       "合理唯一按双向 E3 匹配去重。E2 对图等价不能确认的情况单列，几何多样性是冻结描述符平均距离。长引用为声明节点到实际端点引用超过 96 个 Token，限通过合理性规则的序列。组成和节点频数逐 Seed/目标保留。",
       "[48 格结构统计](P97_structure_results.csv) · [预设对照和区间](P97_paired_contrasts.csv)")
    mismatch=Counter()
    unsupported=Counter()
    for z in proxies:
        if z["proxy"]=="ALIGNN":
            mismatch.update(json.loads(z["paired_hit_pattern"]))
        if z["proxy"] in ("ALIGNN","P0"):
            unsupported[z["proxy"]]+=int(z["n_unsupported"])
    md("proxy_disagreement","P97 同 CIF 的代理差异",
       f"逐结构双代理均成功时的命中组合计数 {dict(mismatch)}。先 ALIGNN 后 P0。不支持计数 {dict(unsupported)}。双代理同时命中另存为以全部请求作分母的辅助指标。预设主要比较依然使用 ALIGNN 共同库外 E3 类联合产出。",
       f"宏平均 PRA-K2−K2 在 ALIGNN 为 {pp(main_c['mean'])} pp，在 P0 为 {pp(p0['mean'])} pp。P0 三 Seed 区间 {bounds(p0['CI'])}。同晶体的两个代理仍只是估计，独立 DFT 未运行。",
       "[逐格代理证据](P97_proxy_results.csv)")
    receipts=table(("卡","持卡秒","退出码","运行 PID"),[(q["card"],fmt(q["wall_s"],3),q["status"],q["pid"]) for q in leases])
    md("inference_and_evaluation_cost","P97 推理和评估成本",s6,receipts,
       f"合计 {consumed/3600:.5f} GPU·h，包括接入失败的实际持卡。PRA-K2 相比 K2 吞吐摊还耗时变化 {pp(ratio)}%，历史 P93 约 +11.8% 作为描述性对照。牌号相同且同 Seed 的两臂共卡。多任务共享和生成密度仍影响延迟。P95 为以 batch20 摊还的吞吐时间。全数采用 415 级锁步生成。K2 辅助头未参与，Pointer/KV 字节分别记录。",
       "设备计时是 CUDA 缓存解码的 batch 事件之和。持卡时间包含模型加载、日志与释放。P96 和两个代理均在 compute-1 CPU，累加请求耗时与并行墙钟不同。GPU 推理仅在 compute-2。",
       "[阶段账本](../manifests/resource_ledger.json) · [48 格时延](P97_structure_results.csv)")
    md("three_seed_analysis","P97 三训练 Seed 的配对比较",
       macro,pair_table,
       "三个训练 Seed 才是训练层独立单位。每个 Seed 内用 10 个共同 batch RNG 的请求组做 4,000 次成对重抽。条件于已有权重的区间不同于训练 Seed t 区间。另给分层 Bootstrap，三个 Seed 下仅作敏感性说明。T3 未与其他阶段旧请求合并。无事后百分点门槛。",
       "[全部模型对照、目标和区间](P97_paired_contrasts.csv)")
    tr=[x for x in p["by_target"] if x["arm"]=="PRA-K2"]
    low=min(tr,key=lambda r:r["reasonable_pct"])
    high=max(tr,key=lambda r:r["reasonable_pct"])
    monotonic={method:sum(all(u<v for u,v in zip(r["target_means"],r["target_means"][1:]))
                          for r in p["responses"] if r["arm"]=="PRA-K2" and r["proxy"]==method)
               for method in ("ALIGNN","P0")}
    role_signal=[]
    for role in ("NODE","U","V","PERIOD","EOS"):
        subset=[x for x in swap if x["role"]==role and x["split"]=="test" and x["arm"]=="PRA-K2"]
        role_signal.append(f"{role} {100*np.mean([float(x['top1_changed']) for x in subset]):.2f}%")
    result={
       "q1":"12 个冻结权重在 CPU 严格载入并通过不同原尺度标量的同前缀 logits 检查。",
       "q2":"四目标都在 D20000 有效支持范围内。",
       "q3":"−1.5 eV/atom 最稀缺，窗口内有 2,260 个独立训练组。",
       "q4":f"PRA-K2 的可评分结构均值斜率为 ALIGNN {response['PRA-K2','ALIGNN']['slope']['mean']:.3f}、P0 {response['PRA-K2','P0']['slope']['mean']:.3f}。四目标均值严格按目标排序的训练 Seed 为 ALIGNN {monotonic['ALIGNN']}/3、P0 {monotonic['P0']}/3。",
       "q5":f"PRA-K2 相对 K2 的主终点差 {pp(main_c['mean'])} pp，训练 Seed 95% {bounds(main_c['CI'])}。",
       "q6":"四目标相对 K2 的 ALIGNN 差按顺序为 "+", ".join(pp(get(p,"alignn_joint",t)["mean"]) for t in TARGETS)+" pp。",
       "q7":f"K2 对 MLE 的 ALIGNN 主宏平均差 {pp(get(p,'alignn_joint','macro','K2−MLE')['mean'])} pp。响应斜率分别为 {response['K2','ALIGNN']['slope']['mean']:.3f} 和 {response['MLE','ALIGNN']['slope']['mean']:.3f}。",
       "q8":f"在 K2 上加入 PRA 的 ALIGNN 斜率差 {response['PRA-K2','ALIGNN']['slope']['mean']-response['K2','ALIGNN']['slope']['mean']:+.3f}。联合率和斜率独立解释。",
       "q9":f"PRA-MLE 相对 MLE 的合理唯一宏平均差 {pp(get(p,'unique','macro','PRA-MLE−MLE')['mean'])} pp。四目标分别为 "+", ".join(pp(get(p,"unique",t,"PRA-MLE−MLE")["mean"]) for t in TARGETS)+" pp。",
       "q10":f"PRA-K2 的合理唯一差 {pp(u['mean'])} pp，Seed 95% {bounds(u['CI'])}。",
       "q11":f"PRA-K2 的共同库外合理唯一差 {pp(n['mean'])} pp，Seed 95% {bounds(n['CI'])}。",
       "q12":f"ALIGNN 可评分端点的四目标宏命中率 PRA-K2 {response['PRA-K2','ALIGNN']['macro_hit_measured']['mean']:.2f}%，K2 {response['K2','ALIGNN']['macro_hit_measured']['mean']:.2f}%。",
       "q13":f"两代理宏联合率差为 {pp(main_c['mean'])}、{pp(p0['mean'])} pp，须同时看各自训练 Seed 区间和单结构分歧。",
       "q14":f"以独立 238 结构为基准，12 个权重正确条件相对边际置换的 NLL 改善范围 {min(float(r['delta']) for r in test_swap):.4f} 到 {max(float(r['delta']) for r in test_swap):.4f} nats/Token。",
       "q15":"同序列和前缀下改属性改变了 NLL 与预测。证据限于 teacher-forced 条件利用。",
       "q16":"PRA-K2 在独立测试位点的平均 Top1 改变率为 "+", ".join(role_signal)+"。完整准确率和 NLL 见角色表。",
        "q17":f"PRA-K2 的合理率从目标 {low['target']:+.1f} 的 {low['reasonable_pct']:.2f}% 到目标 {high['target']:+.1f} 的 {high['reasonable_pct']:.2f}%。合理率和属性响应均随目标变化，不能从可评分子样本独立识别条件与失败风险之间的机制。",
       "q18":f"PRA-K2 相比 K2 的摊还时间差 {pp(ratio)}%。当实际联合收益不确定时，额外开销影响是否值得采用。",
       "q19":decision+"。"+why,
       "q20":("只适合独立确认，保持失败和外部评价门禁。" if decision=="GO" else
               "维持 C2 与 K2。保留 PRA 的适用结构消融，不据此启动新的正式架构训练。")}
    md("final_decision","P97 最终研究裁决",
       f"**{decision}**。{why}",
       f"主比较 PRA-K2−K2 的四目标 ALIGNN 联合宏平均差 **{pp(main_c['mean'])} pp**，训练 Seed 95% CI **{bounds(main_c['CI'])}**。累计 **{consumed/3600:.5f} GPU·h**。",
       "## 表一 四目标 ALIGNN",s1,"## 表一补充 P0",s2,"## 表二 结构质量",s3,"## 表三 形成能响应",s4,
       "## 表四 独立测试条件交换",s5,"## 表五 GPU 和 CPU 成本",s6,"## 20 个问题","\n".join(f"{j}. {result[f'q{j}']}" for j in range(1,21)),
       "[完整对照](P97_three_seed_analysis.md) · [代理分歧](P97_proxy_disagreement.md) · [协议](P97_protocol.md)")
    dump(M/"resource_ledger.json",dict(gpu_hours=consumed/3600,leases=leases,
          reconstruction=read(M/"reconstruction_done.json"),
          reconstruction_tail=read(M/"reconstruction_tail_done.json") if (M/"reconstruction_tail_done.json").is_file() else None,ALIGNN=read(M/"ALIGNN_done.json"),P0=read(M/"P0_done.json"),
          reconstruction_tail_9302=read(M/"reconstruction_tail_9302_pra_done.json") if (M/"reconstruction_tail_9302_pra_done.json").is_file() else None,
          matching=read(M/"matching_done.json"),condition_swap=read(M/"condition_swap_done.json"),training_runs=0,DFT_runs=0))
    dump(M/"final_decision.json",dict(decision=decision,reason=why,primary=main_c,p0=p0,reasonable_unique=u,novel=n,
          ratio_extra_inference_pct=ratio,gpu_hours=consumed/3600))
    print(decision,why,flush=True)


def bounds4(value):
    return "["+", ".join(f"{x:+.4f}" for x in json.loads(value))+"]"


if __name__=="__main__":
    main()
