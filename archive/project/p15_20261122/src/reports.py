"""Build evidence tables from the frozen audit and completed pilot outcomes."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import math
import re
import statistics

import numpy as np

from audit import P15,parse,read_jsonl,rows_csv

CONF=json.loads((P15/"configs/pilot.json").read_text())
SA=json.loads((P15/"data/audit_summary.json").read_text())
GT=json.loads((P15/"data/grammar_tests.json").read_text())
LEDGER=read_jsonl(P15/"data/P15_sample_ledger.jsonl")


def table(head,vals):
    def clean(x):
        if x is None:
            return "—"
        if isinstance(x,float):
            return f"{x:.3f}"
        return str(x).replace("|","\\|")
    return "\n".join("| "+" | ".join(map(clean,r))+" |" for r in [head,["---"]*len(head),*vals])


def report(file,title,*sections):
    with (P15/"reports"/file).open("x") as f:
        f.write("# "+title+"\n\n"+"\n\n".join(sections)+"\n")


def load_csv(path):
    with (P15/path).open() as f:
        return list(csv.DictReader(f))


def qm(g,k):
    return g[k]["median"] if g.get(k) else None


def state_report():
    f=load_csv("data/P15_uncovered_nodes.csv")
    parsed=load_csv("data/P15_all_parsed_graphs.csv")
    for r in f+parsed:
        for k in ("n_nodes","eos","n_edges","duplicate_edges"):
            r[k]=int(r[k]) if r[k] else None
        for k in ("uncovered","node_ids","missing_elements","edges","missing_positions"):
            r[k]=json.loads(r[k])
    over=sum(x["n_nodes"]>20 for x in f)
    addr=[x for x in f if x["n_nodes"]<=20]
    suffix=sum(x["uncovered"]==x["node_ids"][-len(x["uncovered"]):] for x in f)
    enough=sum(415-x["eos"]>=3*((len(x["uncovered"])+1)//2) for x in addr)
    examples=[max(f,key=lambda x:x["n_nodes"]), next(x for x in addr if x["sample_id"]=="bandgap:43:044"),max(f,key=lambda x:x["eos"])]
    example_ids={x["sample_id"] for x in examples}
    info={r["sample_id"]:r for r in LEDGER if r["sample_id"] in example_ids}
    context=[]
    for item in examples:
        line=info[item["sample_id"]]["corrected_slices"]
        context.append(f"- {item['sample_id']} 共有 {item['n_nodes']} 个节点、{item['n_edges']} 条原始边，EOS 在零基位置 {item['eos']}。未覆盖编号为 {item['uncovered']}，元素为 {item['missing_elements']}。末尾 12 个正文 token 为 `{' '.join(line.split()[-12:])}`。")
    byn=[]
    for l,h in ((2,7),(8,11),(12,15),(16,20),(21,64)):
        u=[r for r in f if l<=r["n_nodes"]<=h]
        v=[r for r in parsed if r["final_state"]=="REASONABLE" and l<=r["n_nodes"]<=h]
        byn.append((f"{l}–{h}",len(u),len(v),
                    statistics.median([r["n_edges"]/r["n_nodes"] for r in u]) if u else None,
                    statistics.median([r["n_edges"]/r["n_nodes"] for r in v]) if v else None))
    report("P15_uncovered_node_analysis.md","P15-A/B 冻结 900 请求的读出与未覆盖证据",
      "逐一核对 P14 的 token ID、词表双射、EOS/PAD、原生投影、重构和两项代理记录。900 个不同 Sample ID 均有 415 个采样 ID，原生采样已移除 BOS。正式数据逐行重算与封存文本一致，首个有效 token 保留，PAD 未进入正文。历史适配问题位于独立冒烟链。正式 900 条中 15 条没有 EOS 且实际抵达固定窗口，首 EOS 截断文本与移除全部 PAD 的文本在本批逐行一致。",
      table(["互斥终态","请求数"],list(SA["final_states"].items())+[("合计",900)]),
      "其余 174 条由 122 条解析失败、46 条词法失败、4 条三维输出几何不合格、2 条重建失败构成。408 条图拒绝的首个分支中，396 条未覆盖、11 条缺平移轴、1 条商图循环数小于 3。两项代理的状态与数值逐样本保存在账本。",
      f"396 条中 {SA['missing_count']['1']} 条漏 1 个节点，{SA['missing_count']['2']} 条漏 2 个，{396-SA['missing_count']['1']-SA['missing_count']['2']} 条漏至少 3 个。{SA['last_node_missing']} 条漏掉最后声明节点，{suffix} 条的缺失集合正好是连续的原子声明后缀。缺失节点在原子清单中的相对位置中位数 {SA['missing_position_fraction']['median']:.3f}，在整个字符串中仅位于 {SA['missing_positions_in_sequence']['median']:.3f} 分位。这些声明发生于边段之前。按每条边的两个原始端点独立计数，再和原生归一、去重边集比对，396/396 一致。全部 396 条最后正文 token 是合法三字符平移标签，随后生成 EOS 和纯 PAD。",
      f"固定词表的端点编号是 0–19。{over} 条声明了超过 20 个节点，且确有编号 ≥20 的节点未覆盖，继续生成边也无法引用它们。其余 {len(addr)} 条的编号可寻址，其中 {enough} 条在原 EOS 尚有至少 3⌈未覆盖数/2⌉ 个位置。这是必要的 token 预算下界，合法补全仍依赖边分布、原生校验和采样路径。",
      table(["组","n","节点中位数","边中位数","边/节点中位数","覆盖率中位数","EOS 中位位置","含重复边"],[
       [n,x["n"],qm(x,"n_atoms"),qm(x,"n_edges"),qm(x,"edges_per_node"),qm(x,"coverage"),qm(x,"eos"),x["repeated_edge"]]
       for n,x in (("训练",SA["training"]),("未覆盖",SA["failures"]),("合理结构",SA["reasonable"]))]),
      table(["节点数","未覆盖 n","合理 n","未覆盖边/节点中位","合理边/节点中位"],byn),
      "## 可追溯样本\n\n"+"\n".join(context),
      "[900 原始 token 与评价账本](../data/P15_sample_ledger.jsonl) · [396 逐节点、边、覆盖和元素](../data/P15_uncovered_nodes.csv) · [732 个可解析图](../data/P15_all_parsed_graphs.csv) · [元素](../data/P15_element_frequencies.csv) · [节点编号](../data/P15_node_index_frequencies.csv)")


def grammar_report():
    records=[]
    for k,x in GT["fixtures"].items():
        records.append([k,x["strict_lexical_parse"],x["raw_parser"],x["native"],x["native_duplicate_strict"]])
    report("P15_slices_grammar_audit.md","P15-C 原生 SLICES v4.0.2 语法与约束审计",
      "固定提交 94ef8e079b69c37138159805e3c701b8df87a5d7。Strategy 4 通过首个元素找到原子声明段，首个十进制端点结束该段。节点编号是元素声明的零基下标。后续边序列为 u、v、平移三字符，-／o／+ 表示 −1／0／+1。原生反向归一在 u>v 时交换并取反。重复边在 P14 默认模式去重，dupli_check=True 单独拒绝。编号相同的自边在原生图输入中允许。当前未施加全局连通、强制秩 3 或禁止重复边。",
      "原生图校验还依次检查商图循环数、全部节点入边覆盖、三个轴支持和部分支持集差，以及 Eon 晶格／余圈基构造。图校验成功后才走拓扑嵌入、GFN-FF 代表几何和 BFGS/NequIP CPU 精化。输出三阶段、几何护栏与优化收敛独立记录。源码定位为 core.py 的 from_SLICES（202–321 行）、check_SLICES（471–559 行，节点覆盖在 505–511 行）、to_structures（1770 行起）。",
      "324 条历史原生通过样本的商图均为单分量。两个人工双分量 Na 自边组都返回原生接受，并输出余圈基诊断，说明该布尔入口不能当作严格连通性或重构成功证明。约束保留这一原生接受范围。 [连通性对照](../logs/connectivity_controls.log)",
      table(["人工例","独立词法和范围","原裸 parser","P14 原生校验","拒绝重复模式"],records),
      "孤立节点被正确拒绝。裸 parser 对不完整尾三元组、超过三字符的平移标签和负编号存在宽松读取。独立生成与审计层按固定词表检查整三元组、索引非负和标签长度。P14 正式 396 条均逐边匹配并通过这些形式检查，宽松读取欠严未造成该批未覆盖拒绝。原冻结源码和结果保持独立归档。",
      "C1 仅在词法可识别且仍有未覆盖节点时屏蔽 EOS。C2 加入元素声明、端点、平移状态与下界，声明节点数上限由 20 个索引 token 决定。若还有 m 个待覆盖节点，至少需要 ⌈m/2⌉ 条完整边。部分边已选端点先抵扣覆盖，可自由选的另一个端点最多抵扣 1，剩余平移和端点词仍需留足预算。C3 保留同一增量周期边状态，并在完整边界允许 EOS 前调用原生 checker。EOS 后 C2/C3 吸收到 PAD，遇空候选采取显式 DEAD_END。所有策略保留同一 415 步 horizon，终点失败原样记入分母。",
      table(["真序列回放","样本","原生接受","误剪","逐 token 步"],[
       [k,v["n"],v["native"],v["false_pruned"],v["checked_steps"]] for k,v in GT["replay"].items()]),
      "有限回放覆盖开发 train/val/test 和 P14 原生通过图。下界是节点覆盖的必要条件，原生图终止与真实三维重构仍分别核查。比较前的测试固定了空后继、最后一个 token 完成平移标签和第 21 个不可寻址节点边界。",
      "[真实源码](../../repositories/SLICES-v4.0.2/src/slices/core.py) · [周期头映射](../../repositories/SLICES-v4.0.2/src/slices/utils_wyckoff.py) · [CPU 测试](../data/grammar_tests.json) · [约束实现](../src/constraints.py)")


def median(v):
    return statistics.median(v) if v else None


def probabilities(outcome,preds):
    preds=[p for r in outcome if (p:=preds.get((r["run"],r["request"])))]
    e=[x["eos"] for x in preds if x["eos"]]
    return dict(n=len(preds),n_eos=len(e),argmax_eos=sum(x["rank"]==1 for x in e),
                eos_prob_median=median([x["base_probability"] for x in e]),
                eos_sampling_probability=median([x["sampled_probability"] for x in e]),
                content_nll_median=median([p["mean_nll"] for p in preds]))


def diagnosis():
    p={}
    acc=defaultdict(lambda:[0,0])
    for run in (P15/"runs").glob("baseline_*"):
        x=run/"historical_probabilities.jsonl"
        if x.is_file():
            for r in read_jsonl(x):
                p[run.name,r["candidate_id"]]=r
        y=run/"heldout_token_accuracy.json"
        if y.is_file():
            for w,(n,d) in json.loads(y.read_text()).items():
                acc[w][0]+=n
                acc[w][1]+=d
    train={r["token"]:int(r["training"]) for r in load_csv("data/P15_token_frequencies.csv")}
    rows_csv("data/P15_heldout_token_accuracy.csv",[
        dict(token=w,train_frequency=train.get(w,0),correct=n,total=d,accuracy=n/d) for w,(n,d) in sorted(acc.items()) if d])
    f=[r for r in LEDGER if r["first_graph_reject_line"]==511]
    good=[r for r in LEDGER if r["reasonable"]]
    c={"failed":probabilities(f,p),"reasonable":probabilities(good,p)}
    n20={r["sample_id"]:int(r["n_nodes"]) for r in load_csv("data/P15_uncovered_nodes.csv")}
    c["failed_n_1_20"]=probabilities([r for r in f if n20[r["sample_id"]]<=20],p)
    c["failed_n_21_plus"]=probabilities([r for r in f if n20[r["sample_id"]]>20],p)
    for name,s in SA["by_run"].items():
        x=[r for r in f if r["run"]==name]
        y=[r for r in good if r["run"]==name]
        s["eos_probability_failure"]=probabilities(x,p)
        s["eos_probability_reasonable"]=probabilities(y,p)
    e=[r for r in load_csv("data/P15_element_frequencies.csv") if int(r["uncovered"])]
    elements=sorted(e,key=lambda r:int(r["uncovered"]),reverse=True)[:8]
    report("P15_sampling_diagnosis.md","P15-D 训练支持、EOS 与采样证据",
      "P14 所有组用温度 0.9、top-k 50、top-p 0.9。档案自身缺少已记录 logits，本轮在原 checkpoint 对每个历史路径用因果 teacher forcing 重新读取 EOS 位置和逐 token 似然，保留模型未校准的条件分数。概率计算使用整段前缀的 batched 矩阵运算，有限精度可能与逐步采样略异。续跑时的真实长程结果由 E/F 对照给出。",
      table(["组","已读取路径","有 EOS","EOS argmax","原始 EOS P50","P14 过滤后 EOS P50","正文 NLL P50"],
        [[k,x["n"],x["n_eos"],x["argmax_eos"],x["eos_prob_median"],x["eos_sampling_probability"],x["content_nll_median"]] for k,x in c.items()]),
      f"在实际出错路径的终止位置，{c['failed']['argmax_eos']}/{c['failed']['n_eos']} 的最高概率词已经是 EOS。这个结果说明过滤后偶然抽中低排名 EOS 只能解释部分事件。合理组终点的 EOS 分数更高，按绝对终止位置也更早。这里的排序只针对已到达的历史前缀。",
      table(["任务与 seed","未覆盖 n","合理 n","未覆盖长/节点/边 P50","合理长/节点/边 P50","失败 EOS p P50","合理 EOS p P50"],
        [[k,s["failure"]["n"],s["reasonable"]["n"],
          "/".join(str(qm(s["failure"],n)) for n in ("length","n_atoms","n_edges")),
          "/".join(str(qm(s["reasonable"],n)) for n in ("length","n_atoms","n_edges")),
          s["eos_probability_failure"]["eos_prob_median"],s["eos_probability_reasonable"]["eos_prob_median"]]
         for k,s in SA["by_run"].items()]),
      table(["缺失出现次数最多的元素","缺失位","同失败组覆盖位","合格位","训练位"],
        [[v[k] for k in ("element","uncovered","covered_in_failure","reasonable","training")] for v in elements]),
      "训练共 1,903 条保留代表，0 条存在未覆盖节点，最多 20 个节点。元素频数受组成、声明顺序和节点数混杂。失败节点位置集中于原子清单较后位置。训练日志无分词预测准确率，另在冻结 238 条 test 结构对九权重做正文加首 EOS 的教师强制逐 token 准确率，以训练正文词频作并列参考。",
      "训练范围与预测错误的直接证据为多声明超界、漏引用、以及仍有未覆盖节点时停止。局部 EOS 分数反映已走到该错误前缀时模型怎样终止。贪心、温度和采样过滤改变完整路径，可检验参数敏感性，无法单独识别训练规模、目标、顺序表示或 Transformer 架构的因果贡献。模型学习不足与采样机制的最终分摊维持 INCONCLUSIVE。",
      "[原始路径概率与逐模型 token 记录](../runs) · [保持原种子的对照](P15_constraint_decoding_experiment.md) · [冻结测试的 token 准确率](../data/P15_heldout_token_accuracy.csv) · [训练及生成 token 频率](../data/P15_token_frequencies.csv)")
    return c


def wilson(k,n):
    z=1.95996398454
    p=k/n
    d=1+z*z/n
    m=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*max(0,m-h),100*min(1,m+h)


def pp(k,n):
    l,h=wilson(k,n)
    return f"{k}/{n} ({100*k/n:.1f}%, [{l:.1f}, {h:.1f}])"


def paired(groups,rng):
    b=np.array(groups,dtype=np.float64)
    idx=rng.integers(0,b.shape[1],(10000,b.shape[0],b.shape[1]))
    res=b[np.arange(b.shape[0])[None,:,None],idx].mean(axis=(1,2))*100
    return 100*b.mean(),*map(float,np.quantile(res,[.025,.975]))


def ci_text(ci):
    value,a,b=ci
    return f"{value:+.1f} [{a:+.1f}, {b:+.1f}]"


def read_arm(run,arm):
    root=P15/"runs"/run/arm/"evaluation"
    a=json.loads((root/"outcomes.json").read_text())
    q=read_jsonl(root/"proxy_results.jsonl")
    assert len(a)==len(q)==CONF["batch"]
    out=[]
    for r,p in zip(a,q):
        assert r["candidate_id"]==p["candidate_id"]
        cov=0.
        n=None
        if r["parse_ok"]:
            _,_,nodes,_,idx=parse(r["slices"].split())
            n=len(nodes)
            cov=len(idx)/n
        out.append(dict(id=r["candidate_id"],syntax=r["syntax_valid"],parse=r["parse_ok"],full_coverage=cov==1.,
                        coverage=cov,graph=r["native_graph_ok"],reconstruct=r["full_reconstruction"],
                        reasonable=r["reasonable"],unique=r.get("unique_structure",False),
                        novel_unique=r.get("unique_structure",False) and r.get("novel_to_training",False),proxy_hit=p["hit"],
                        converge=r["relax_converged"] is True,proxy_available=p["eligible"],errors=p.get("absolute_errors",{}),
                        n_declared_nodes=n,dead=r.get("dead_step") is not None,modified=bool(r.get("changed_top_choice",0)),
                        masked=bool(r.get("masked_steps",0)),eos_blocked=bool(r.get("eos_rejected_steps",[])),
                        n_eos_blocks=len(r.get("eos_rejected_steps",[])),
                        eos=r["first_eos"],native_end=r["valid_envelope"] and r.get("dead_step") is None,content_tokens=r["content_tokens"]))
    s=json.loads((root/"structure_metrics.json").read_text())
    return out,s["element_set_Jaccard_distance"]


def rollup(run,arm,data,divs):
    ret=dict(checkpoint=run,arm=arm,n=len(data))
    for k in ("syntax","parse","full_coverage","graph","reconstruct","reasonable","unique","novel_unique","proxy_hit","converge",
              "proxy_available","dead","modified","masked","eos_blocked","native_end"):
        value=sum(x[k] for x in data)
        lo,hi=wilson(value,len(data))
        ret.update({k:value,k+"_lo_pct":lo,k+"_hi_pct":hi})
    lengths=[r["content_tokens"] for r in data]
    raw_eos=[r["eos"] for r in data if r["eos"] is not None and not r["dead"]]
    ppairs=[("formation_energy_per_atom","eform"),("band_gap","bandgap")]
    ret.update(
       length_median=median(lengths),length_p95=float(np.quantile(lengths,.95)),length_max=max(lengths),
       eos_on_native_path=len(raw_eos),eos_p50=median(raw_eos),no_eos=sum(r["eos"] is None for r in data),
       above_20=sum((r["n_declared_nodes"] or 0)>20 for r in data),
       avg_coverage_parse=statistics.mean([r["coverage"] for r in data if r["parse"]]) if any(r["parse"] for r in data) else None,
       physical_batched_forwards=(len(data)//20)*415,request_token_steps=len(data)*415,mean_element_jaccard=statistics.mean(divs) if divs else None,
       eos_blocked_total=sum(r["n_eos_blocks"] for r in data))
    for k,name in ppairs:
        v=[r["errors"][k] for r in data if k in r["errors"]]
        ret[name+"_mae"]=statistics.mean(v) if v else None
        ret[name+"_mae_n"]=len(v)
    return ret


def pilot(probs):
    runs=[b["run"] for b in CONF["blocks"]]
    arms=list(CONF["arms"])
    samples={}
    stats={}
    out=[]
    budgets={}
    for run in runs:
        timing=json.loads((P15/"runs"/run/"timing.json").read_text())["timing_s"]
        budgets[run]=timing
        assert len(timing)==len(arms)
        for arm in arms:
            rs,d=read_arm(run,arm)
            samples[run,arm]=rs
            stats[run,arm]=rollup(run,arm,rs,[d] if d is not None else [])
            row=stats[run,arm]
            row["generation_wall_s"]=timing[arm]
            out.append(row)
    pooled={}
    rng=np.random.default_rng(CONF["confidence"]["seed"])
    for arm in arms:
        pooled[arm]=rollup("POOLED_FIXED_BLOCKS",arm,[s for r in runs for s in samples[r,arm]],
                           [v for r in runs if (v:=stats[r,arm]["mean_element_jaccard"]) is not None])
        p=pooled[arm]
        p["generation_wall_s"]=sum(budgets[r][arm] for r in runs)
        for metric in ("full_coverage","graph","reasonable","unique","proxy_hit"):
            ci=paired([[int(x[metric])-int(y[metric]) for x,y in zip(samples[r,arm],samples[r,"E0"])] for r in runs],rng)
            for comb,v in zip(("delta_vs_e0_pct","delta_vs_e0_lo_pct","delta_vs_e0_hi_pct"),ci):
                p[metric+"_"+comb]=v
        out.append(p)
    rows_csv("reports/P15_experiment_summary.csv",out)
    replay=[r for run in runs for r in read_jsonl(P15/"runs"/run/"replay.jsonl")]
    assert len(replay)==140 and all(r["identity"] for r in replay)
    primary=table(["策略","语法","解析","全覆盖 Wilson 95%","图校验","三维端点","优化器收敛","合理 Wilson 95%",
                   "唯一","新颖且唯一","属性命中 Wilson 95%","元素多样性"],
        [[a,p["syntax"],p["parse"],pp(p["full_coverage"],60),p["graph"],p["reconstruct"],p["converge"],pp(p["reasonable"],60),p["unique"],p["novel_unique"],
         pp(p["proxy_hit"],60),p["mean_element_jaccard"]] for a,p in pooled.items()])
    detail=table(["策略","全覆盖差 pp","图校验差 pp","合理差 pp","唯一差 pp","代理命中差 pp"],
      [[a,*[ci_text([p[k+"_"+n] for n in ("delta_vs_e0_pct","delta_vs_e0_lo_pct","delta_vs_e0_hi_pct")])
        for k in ("full_coverage","graph","reasonable","unique","proxy_hit")]] for a,p in pooled.items()])
    time_table=table(["策略","长度 P50/P95/max","EOS P50","无 EOS","死前缀","EOS 被屏蔽样本","掩码触发样本","改变原 argmax 样本","GPU 作业秒"],
      [[a,f"{p['length_median']:.1f}/{p['length_p95']:.1f}/{p['length_max']}",p["eos_p50"],p["no_eos"],p["dead"],
        p["eos_blocked"],p["masked"],p["modified"],p["generation_wall_s"]] for a,p in pooled.items()])
    per_block=table(["checkpoint","策略","合理/20","唯一/20","代理命中/20","覆盖/20"],
        [[r,m,*[stats[r,m][k] for k in ("reasonable","unique","proxy_hit","full_coverage")]] for r in runs for m in arms])
    ctime=json.loads((P15/"logs/decode_wall.json").read_text())
    report("P15_constraint_decoding_experiment.md","P15-E/F 同 checkpoint 的采样与结构约束",
      "三个独立随机批分别选冻结形成能 seed42、带隙 seed43、联合 seed44，各自 20 个请求。各策略沿用同一批目标、晶系和 RNG 起点。每条都计算 415 步，不重训练。首先对 P14 形成能 100 条、带隙首批 20 条、联合首批 20 条做原生回放，140/140 token 完全一致。三个 block 的定制无约束循环也与原生首批逐 token 一致。",
      "E0 与 C0 是同一臂。E1 使用原过滤后 argmax。E2 把温度改为 0.7，E3 把 top-k 改为 20，E4 把 top-p 改为 0.8。E5 采用 C3。C1 仅 EOS，C2 加词法和可寻址覆盖预算，C3 再加原生图终止验收。掩码先于温度后的原 top-k/top-p 施加。终点和代理处理使用 P14 固定 CPU 规则，可重建的输出才进入解码势与带隙代理。全部死路、截断和失败保留在每臂 n=60。",
      primary,
      "唯一数为各 block 合理结构的 matcher 唯一数之和，新颖性与 P14 冻结训练代表匹配。元素多样性是三个 block 内合理结构两两元素集 Jaccard 距离的均值。形成能和带隙使用 P14 原定的 ±0.35 eV/atom、±0.35 eV 条件窗，联合要求两项同时命中。形成能使用 NequIP OAM-L 精化结构能量和冻结元素参考，带隙使用 HTS ALIGNN。数值质量仅覆盖冻结几何诊断和代理预测。",
      detail,
      "差值由同 block 同请求配对，10,000 次块内 bootstrap，固定三个 checkpoint。Wilson 区间与 bootstrap 描述此 pilot 的请求不确定性，多臂和多指标检验未做确认性校正。",
      time_table,
      "掩码样本以至少一个生成位置缩减词集为准，另列改变原 logits argmax 的触发计数。EOS 被屏蔽表示规则不允许终止，统计包含原模型此时本来也不会选择 EOS 的情况。死路填 PAD 保留计算张量形状，EOS 位置统计排除这种占位。每臂共 1,245 次批前向、24,900 个请求级生成步，固定 415 步让总轨迹有限。C3 另承担调用原生图校验的开销。",
      per_block,
      f"12 个 CPU 工人对全部 480 个请求统一校验，组队列墙钟 {ctime['overall_wall_s']:.2f} 秒，只有原生通过才尝试三维重构。所有逐项日志、状态与 CIF 留在各臂。",
      "[冻结 pilot](../configs/pilot.json) · [逐 checkpoint 与汇总 CSV](P15_experiment_summary.csv) · [原始生成和逐样本评价](../runs)")
    return pooled


def duration(gpu):
    def load(which):
        val=(P15/f"logs/gpu{gpu}_{which}.txt").read_text().strip()
        return datetime.fromisoformat(re.sub(r"[.,](\d{6})\d*",r".\1",val))
    return (load("end")-load("start")).total_seconds()


def decision(pool,probs):
    e=pool["E0"]
    eligible=[a for a in ("C1","C2","C3") if pool[a]["reasonable_delta_vs_e0_lo_pct"]>0 and
              pool[a]["unique"]>=e["unique"] and pool[a]["proxy_hit"]>=e["proxy_hit"]]
    selected=eligible[0] if eligible else None
    status="CONDITIONAL GO" if selected else "INCONCLUSIVE"
    report("P15_decision.md","P15 判定与论文位置",
      f"**{status}。直接根因已确认，模型学习与采样的因果分摊为 INCONCLUSIVE。** {selected+' 达到独立扩大验证的 pilot 门，保留作为强解码对照。' if selected else '目前没有约束臂同时达到预先固定的扩大门。'}",
      "1. 396 次失败都发生于模型生成的原始边未引用某些已声明节点。127 次声明超过 20 个可寻址节点，269 次仍在词表范围但结束时缺边。396 次的独立端点与原生解析逐条一致。\n"
      "2. 裸 parser 有可重现的宽松路径，历史与本轮工程层均有独立词法校验。本批 396 条的原始 token 读出和端点均能对账。失败与生成路径直接关联。\n"
      f"3. 失败组 EOS 的绝对中位位置 161.5，合理组 133。错误体现为覆盖还未完成就结束。单独屏蔽 EOS 的合理产出 {pool['C1']['reasonable']}/60，原始 {e['reasonable']}/60。词表不可寻址的 127 个历史前缀无法仅靠延后 EOS 闭合。\n"
      f"4. C2 合理 {pool['C2']['reasonable']}/60，C3 {pool['C3']['reasonable']}/60。对应全部请求代理命中 {pool['C2']['proxy_hit']}/60 和 {pool['C3']['proxy_hit']}/60，原始 {e['proxy_hit']}/60。置信区间、唯一性、长度与异常详见实验报告。\n"
      "5. 第二创新点保留 Graph-aware Self-Attention 为待检验假设。C2 的覆盖下界 ⌈U/2⌉ 已见于 PGCD P2 的共终止 A1，C3 原生终止验收也有旧共终止口径。P15 的原生范围允许修复部分重复边，无全局连通或格指数硬要求。当前机制作为结构化强基线和失败诊断。 [旧 M1](../../../experiments/20261121_compute-1_pgcd_p1/reports/M1_Reserve_Source_Audit.md) · [旧共终止与覆盖下界](../../../experiments/20261121_compute-1_pgcd_p5/audit/M1_Reserve_And_Terminator_Audit.md)\n"
      "6. Cross-Attention 仍是第一条算法线。本阶段保持网络权重。下一阶段在分组数据和统一对照锁定后先完成前缀因果单元测试、关闭等价和多目标配对方案，再分别训练小规模消融。\n"
      "7. 下一步优先用固定三个条件族和独立 checkpoints 比较 C0、C1、声明数上限及完整约束，隔离词表门和 EOS 的贡献。建议每臂先取 300 条，三个条件族各 100 条。锁定未见目标及 RNG、共同终点验收、每请求与每秒合理且唯一结构产出、代理命中和多样性护栏。C1 是 EOS 消融，C2 是实际强对照，C3 用来衡量原生校验加码的开销。后续 Graph-aware 需在强约束对照上贡献额外有效产出。",
      f"用户授权的 GPU 3、4 作业墙钟加总 {(duration(3)+duration(4))/3600:.4f} GPU·h（包括重放、pilot 和 teacher forcing）。后续 300–500 条每臂的独立实验以冻结规则评估，当前保留小样本范围。两张卡的各自 GPU 和退出记录在日志中。",
      "[覆盖根因](P15_uncovered_node_analysis.md) · [采样诊断](P15_sampling_diagnosis.md) · [全部消融](P15_constraint_decoding_experiment.md)")
    (P15/"data/pilot_results.json").write_text(json.dumps(dict(pooled=pool,probabilities=probs,
     decision=status,eligible=eligible,gpu_hours=(duration(3)+duration(4))/3600),ensure_ascii=False,indent=2))
    return status


if __name__=="__main__":
    state_report()
    grammar_report()
    probs=diagnosis()
    p=pilot(probs)
    print(decision(p,probs))
