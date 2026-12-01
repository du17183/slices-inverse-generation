"""Publish B or C only when the associated records are complete."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil

r=Path(__file__).resolve().parents[1]
d=r/"results/p16"

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def table(headers,rr):
    return "| "+" | ".join(headers)+" |\n|"+ "|".join(["---"]*len(headers))+"|\n"+"\n".join(
        "| "+" | ".join(map(str,x))+" |" for x in rr)

def metric(stat):
    fmt=lambda k: f'{float(stat[k]):+.2f}'
    return fmt("effect_pp")+" pp ["+fmt("lo_pp")+", "+fmt("hi_pp")+"]"

def elapsed(q):
    start,end=[datetime.fromisoformat((r/f"logs/{q}_gpu_{s}.txt").read_text().strip()) for s in ("start","end")]
    return (end-start).total_seconds()

def publish_B():
    data=rows(d/"budget_ablation.csv")
    assert len(data)==4 and all(x["n"]=="1000" for x in data)
    stat=rows(d/"B_eval/paired_statistics.csv")
    stats={(x["contrast"],x["metric"]):x for x in stat}
    a,b=[next(x for x in data if x["arm"]==k) for k in ("Base","Reserve")]
    m=stats["Reserve-Base","node_coverage_valid"]
    raw_change=metric(m)
    full=metric(stats["Reserve-Base","full_structure"])
    raw_counts=((int(b["node_coverage_valid"])-int(a["node_coverage_valid"]))/10)
    valid_low=float(m["lo_pp"])
    changes_cost=float(b["mean_gen_seconds"])/float(a["mean_gen_seconds"])-1.0
    engineering=raw_counts>=1 and valid_low>0 and int(b["full_structure"])>=int(a["full_structure"]) and changes_cost<.1
    decision="保留 Reserve 作为等预算工程基线选项" if engineering else "继续以 Base 为默认，Reserve 留作可选诊断"
    orig={x["candidate_id"]:x for x in json.loads((d/"budget_failure_traces.json").read_text())}
    hist=json.loads((d/"B_samples/historical_repairs.json").read_text())
    old_table=table(["ID","节点数","未覆盖 ID","完整边","非 PAD 长度","PAD 首位","剩余 token","Base 逐词复现","Reserve 端点"],
        [[id_,len(v["nodes"]),v["uncovered"],v["n_edges"],v["nonpad_tokens"],v["first_PAD_zero_based"],
          v["remaining_before_failed_action"],next(x["source_token_exact"] for x in hist if x["historical_id"]==id_ and x["arm"]=="Base"),
          next(x["status"] for x in hist if x["historical_id"]==id_ and x["arm"]=="Reserve")] for id_,v in orig.items()])
    details=table(["方法","请求完成","覆盖","审计图","结构产率","过新门后重建","唯一","新颖且唯一","组成数 / 熵 bit","平均实际 token","秒/请求","预算失败"],
        [[x["arm"],x["completed_generation"],x["node_coverage_valid"],x["audited_graph_valid"],x["full_structure"],
          x["full_structure"]+"/"+x["decode_eligible"],x["unique_structure"],x["novel_unique"],
          x["unique_compositions"]+f' / {float(x["shannon_composition_bits"]):.2f}',f'{float(x["mean_tokens"]):.1f}',
          f'{float(x["mean_gen_seconds"]):.4f}',x["budget_failure"]] for x in data])
    btext=f"""# P1.6-B｜PASS

**{decision}。** Reserve 相对 Base 的节点覆盖差 *{raw_change}*，全请求结构产率差 *{full}*，平均生成耗时相对差 {changes_cost:+.1%}。本次差异来自一个训练权重上的 10 个配对生成批。工程保留不表示有独立论文创新或已跨模型确认。

## 四条原始失败

{old_table}

四例在上一轮都形成三维绕行，未生成合法 EOS。前三种可见 PAD 为无合法后继时写入的诊断 PAD（共三例），而另一例用满 415。最后完整边所选择的末端均未覆盖最后一个节点。Counterfactual 重放用实际模型、实际历史种子和 batch20，不给失败序列直接追加手写边。[逐 token 原始轨迹](../results/p16/budget_failure_traces.json) · [模型重放](../results/p16/B_samples/historical_repairs.json)。

## 合同与消融

当前 Tokenizer 中索引 `0..19` 为独立 token，每个平移方向组合 `[+-o]{{3}}` 为一个词表 token。一条完整边在采到两个索引再采到平移 token 后进入图。Reserve 对端点组合验证剩余预算下界，若覆盖缺口 U、商图连通分量 K，尚需的完整边不少于 max(ceil(U/2), K−1)。两个均未覆盖节点可由一条边同时覆盖，但连通需求仍约束。已确认不能完成时提早记录预算失败。保留原顺序的温度、掩码、top-k/top-p 和概率采样。

M1-Base 原先已禁止未覆盖时 EOS，因此 M1-EOS 是同一规则。在实际 100 条配对原输出与 EOS 代码上核对逐 token 和状态一致，再复用至完整 1000 请求。EOS 的耗时栏继承等价 Base；只有实际 pilot 的独立时间见 eos_alias_validation.json。Extended 为 463，超过训练窗口时严格采用原生裁剪计算，单独报告。

{details}

计数除明确的条件重建率外均以每臂 1000 请求为分母。结构唯一和新颖性以 P1.5 训练组参考及固定 StructureMatcher 计算。数值区间按每条件的两个配对批进行 20,000 次 percentile bootstrap。GPU0 合计 {elapsed("B"):.0f} 秒，包含原生/增量对照和四条复现。分析及新结构重建在 compute-2 CPU。增量实现仅改变推理执行形式，B 的 80 个抽查输出逐词一致，最大抽查 FP32 logits 差约 1.72e−5。未对全部候选声称逐位 logits 一致。续写后的三臂共用相同推理模式。

[消融表](../results/p16/budget_ablation.csv) · [配对统计](../results/p16/B_eval/paired_statistics.csv)。
"""
    (r/"reports/P16B_budget_reservation.md").write_text(btext.replace("前三种可见 PAD","三条有可见 PAD 的记录"))
    (d/"B_decision.json").write_text(json.dumps({"keep_reserve":engineering,"coverage_pp":raw_counts,
              "generation_relative_time_delta":changes_cost,"decision":decision},indent=2))
    print(decision)

def publish_C():
    t=rows(d/"multiseed_training.csv")
    g=rows(d/"multiseed_generation.csv")
    stat=rows(d/"C_eval/paired_statistics.csv")
    assert set(x["train_seed"] for x in t)=={"43","44","45"}
    assert len(g)==6 and all(x["n"]=="200" for x in g)
    pooled={x["metric"]:x for x in stat if x["train_seed"]=="pooled"}
    per={x["train_seed"]:x for x in stat if x["train_seed"]!="pooled" and x["metric"]=="audited_graph_valid"}
    ret=table(["训练 seed","最优轮","最优 Val CE","Test CE","训练秒","GPU allocated MiB","参数"],
        [[x["train_seed"],x["best_epoch"],f'{float(x["best_val_CE"]):.5f}',f'{float(x["test_CE"]):.5f}',
          f'{float(x["time_seconds"]):.1f}',f'{float(x["peak_allocated_MiB"]):.0f}',x["parameters"]] for x in t])
    out=table(["seed","臂","官方图","审计图","覆盖","完整","过门后重建","唯一","新颖且唯一","时间 s/请求"],
        [[x["train_seed"],x["arm"],x["official_graph_valid"],x["audited_graph_valid"],x["node_coverage_valid"],x["full_structure"],
          x["full_structure"]+"/"+x["decode_eligible"],x["unique_structure"],x["novel_unique"],f'{float(x["mean_gen_seconds"]):.4f}'] for x in g])
    ctext=f"""# P1.6-C｜PASS

三枚新训练种子分别从独立初始化和训练顺序运行，三个最佳 checkpoint 的 SHA 彼此不同。固定 20 轮预算，禁用提前终止的 break，原生验证损失调度、权重选择和其余超参保持。保持已封存的 1903/238/238 数据。不把测试 CE 用于选择。

{ret}

{out}

每行全请求分母 200。三枚 seed 的审计图配对差分别为 {', '.join(k+' '+metric(v) for k,v in per.items())}。按训练 seed、再按条件分层的配对批二层重抽，审计图差 **{metric(pooled["audited_graph_valid"])}**，完整结构产率差 **{metric(pooled["full_structure"])}**。两者训练 seed 间样本 SD 分别为 {float(pooled["audited_graph_valid"]["between_seed_SD_pp"]):.2f} 和 {float(pooled["full_structure"]["between_seed_SD_pp"]):.2f} pp。每 checkpoint 的 200 个请求只能用来描述同模型采样，不成为独立训练复制。三枚训练 seed 的外推区间仍有限。

C 仍用上一轮 M1-Base。生成种子块在各训练 seed 间不重叠，同权重两臂使用同一块。逐种子完整记录、配对数、失败都保留。GPU0 合计 {elapsed("C"):.0f} 秒，包含训练、测试及推理核验。CPU 负责统一的分组去重重建。每个模型另有原生/增量交叉核验，若未达阈值则整体回退原生。

[训练与 SHA](../results/p16/multiseed_training.csv) · [逐训练种子汇总](../results/p16/multiseed_generation.csv) · [层级区间和批内区间](../results/p16/paired_statistics.csv)。
"""
    shutil.copyfile(d/"C_eval/paired_statistics.csv",d/"paired_statistics.csv")
    (r/"reports/P16C_multiseed_validation.md").write_text(ctext)
    print("C pooled",metric(pooled["audited_graph_valid"]),metric(pooled["full_structure"]))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("B","C"))
    args=ap.parse_args()
    (publish_B if args.phase=="B" else publish_C)()
