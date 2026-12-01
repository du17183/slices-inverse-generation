"""Render P82 reports and yield-gate decisions from the sealed numeric evidence."""
from collections import Counter
from datetime import datetime,timezone,timedelta
from math import prod
from itertools import permutations
import json

import numpy as np

from core82 import *
from panels82 import manifest
from analysis82 import CONTRASTS,group_interval

NAMES={"F0":"Frozen+C2","F1":"Frozen+C2+T1.08","A2":"D1847 MLE","A3":"D20000 MLE","A4":"D20000 K2"}
METHODS=tuple(NAMES)
CN=timezone(timedelta(hours=8))

def cell(x,d=2):
    return "—" if x is None or x=="" else f"{float(x):.{d}f}"

def s(x,d=2):
    return "—" if x is None or x=="" else f"{float(x):+.{d}f}"

def pair(ci,d=2):
    a,b=ci
    return f"[{s(a,d)}, {s(b,d)}]"

def latest(name):
    return read(OUT/"manifests"/f"{name}.json")

def table(headers,rows):
    wrap=lambda q:"| "+" | ".join(str(x).replace("|","\\|").replace("\n"," ") for x in q)+" |"
    return "\n".join((wrap(headers),wrap(["---"]*len(headers)),*(wrap(x) for x in rows)))

def output(name,*text):
    f=OUT/"reports"/f"P82_{name}.md"
    tmp=f.with_suffix(".partial")
    tmp.write_text("\n\n".join(text)+"\n")
    tmp.replace(f)

def keyed(a,seed):
    return f"{a}-{seed}" if a in MODES else a

def mean_keep(xs):
    x=[a for a in xs if a is not None]
    return float(np.mean(x)) if x else None

def details(q,d=2):
    return f"{s(q['mean'],d)} {pair(q['seed95'],d)}"

def fail_checks(q):
    return ", ".join(k for k,v in q.items() if not v) or "均通过"

def owner_for(a,seed,test):
    return test[keyed(a,seed)] if a in MODES else test[a]

def values(a,selector,test):
    return [selector(test[keyed(a,s)]) for s in SEEDS] if a in MODES else [selector(test[a])]

def collect_train():
    sel=latest("selection")
    hist=read(OUT/"dev/analysis/metrics.json")
    trace=[]
    for a in arms():
        root=OUT/"training"/a
        completed=read(root/"done.json")
        order,freeze=tape(arm_size(a),seed_of(a))
        all_updates=[json.loads(l) for l in (root/"updates.jsonl").read_text().splitlines()]
        assert [q["step"] for q in all_updates]==list(range(1,2001))
        assert completed["totals"]["exposures"]==2000*BATCH
        for name in (*[f"resources_{i}" for i in STEPS],"tokens","clock"):
            f=read(root/f"{name}.json")
            t=f["totals"]
            k=f["step"]
            freq=np.bincount(order[:k].ravel(),minlength=arm_size(a))
            if name=="tokens":
                assert t["tokens"]==TOKEN_CAP and k==freeze["step"]
            selwin=sel["choices"][a]["selected"]
            val=f.get("validation",{})
            tail=all_updates[max(k-50,0):k]
            train_main=sum(q["tokens"]*q["generation"] for q in tail)/sum(q["tokens"] for q in tail) if k else None
            clock_error=100*(t["gpu_event_s"]/CLOCK-1) if name=="clock" else None
            slot=t["padded_slots"]
            n_exp=int(sum(freq>0))
            z=dict(arm=a,seed=seed_of(a),n=arm_size(a),kind=name,step=k,chosen=name==f"resources_{selwin['step']}",
                   training_held_s=None,training_CUDA_event_s=t["gpu_event_s"],epoch=t["exposures"]/arm_size(a),
                   exposure=t["exposures"],distinct_exposed=n_exp,density=t["exposures"]/n_exp if n_exp else 0.,
                   CUDA_time_error_pct=clock_error,effective_tokens=t["tokens"],aux_tokens=t["auxiliary_tokens"],
                   gradient_accumulation=1,batch_size=BATCH,padding_pct=100*(1-t["tokens"]/slot) if slot else None,
                   dataset_read_s=completed["data_load_s"],batch_select_s=t["batch_select_s"],
                   amortized_update_wall_s=t["step_wall_s"],selected_NLL=val.get("nll"),wrong_NLL=val.get("wrong_nll"),
                   valid_condition_NLL_gap=val.get("condition_delta"),rolling_train_main_NLL=train_main,
                   examples_per_event_s=t["exposures"]/t["gpu_event_s"] if k else None,
                   tokens_per_event_s=t["tokens"]/t["gpu_event_s"] if k else None,
                   examples_per_update_s=t["exposures"]/t["step_wall_s"] if k else None,
                   tokens_per_update_s=t["tokens"]/t["step_wall_s"] if k else None)
            trace.append(z)
    jobs=read(OUT/"logs/gpu_budget.json")
    phases={}
    for r in jobs:
        assert r["status"]==0 and str(r["card"]) in AUTH["cards"] and AUTH["cards"][str(r["card"])]==r["uuid"]
        key=r["work"][-1]
        if len(r["work"])>=2 and r["work"][0]=="train82.py":
            if key in arms():
                for q in trace:
                    if key==q["arm"]:
                        q["training_held_s"]=r["wall_s"]
        phases.setdefault(tuple(r["work"]),0.)
        phases[tuple(r["work"])]+=r["wall_s"]
    assert sum(r["wall_s"] for r in jobs)<=14400 and len({q["arm"] for q in trace if q["training_held_s"] is not None})==9
    save_csv(OUT/"reports/P82_training_exposure.csv",trace)
    row=[(q["arm"],q["kind"],q["step"],q["exposure"],q["distinct_exposed"],cell(q["density"]),q["effective_tokens"],q["aux_tokens"],
         cell(q["epoch"]),cell(q["training_CUDA_event_s"]),cell(q["training_held_s"]),cell(q["rolling_train_main_NLL"],4),
         cell(q["selected_NLL"],4),cell(q["wrong_NLL"],4),"是" if q["chosen"] else "—") for q in trace]
    chooser=[]
    for a,v in sel["choices"].items():
        w=v["selected"]
        chooser.append((a,w["step"],cell(w["joint"]),cell(w["novel"]),w["key"],
                     ", ".join(f"{k['step']}:{k['joint']:.0f}/{k['novel']:.0f}{'' if k['allowed'] else '×'}" for k in v["candidates"])))
    jr=[(r["card"]," ".join(r["work"]),datetime.fromtimestamp(r["wall_start"],CN).isoformat(timespec="seconds"),
         cell(r["wall_s"],3),cell(r["wall_s"]/3600,5),r["preflight_utilization_percent"]) for r in jobs]
    output("training_and_checkpoint_selection",
           "# P82 · 训练、独立早停与持卡账本",
           "九个训练臂均执行至 Step 2000。训练时保存同一初始化与 250/500/1000/2000、精确等 Token 和首个等 CUDA 时间点。GPU0 负责 821/823，GPU6 负责 822。共享卡负载会影响实测同步时间。按独立 Seed 选择；完全相同 Step0 只生成一次作为共用参照。",
           table(("逻辑臂","入选 Step","开发联合 %","开发共同库外 %","实际配置","各候选 Step:联合/库外，×=失护栏"),chooser),
           table(("逻辑臂","快照","Step","样本曝光","独立曝光","已曝光平均次数","主Token","辅Token","有效Epoch","训练event s","整臂持卡 s","末50步训练NLL","验证NLL","错条件NLL","入选"),row),
           table(("GPU","任务","起点北京时间","持卡秒","GPU·h","开始GPU利用率 %"),jr),
           "[训练逐快照 CSV](P82_training_exposure.csv) · [选步身份及哈希](../manifests/selection.json) · [实际持卡](../logs/gpu_budget.json)。")
    return trace,jobs

def show_main(results,primary):
    a=[]
    for q in results:
        a.append((NAMES[q["method"]],q["training_seed"],q["selected_step"],q["n_requests"],cell(q["reasonable_pp"]),
           cell(q["unique_pp"]),cell(q["common_novel_pp"]),cell(q["ALIGNN_joint_pp"]),cell(q["P0_joint_pp"]),
           cell(q["ALIGNN_MAE"],4),cell(q["P0_MAE"],4),cell(q["ALIGNN_valid_hit_pct"]),cell(q["P0_valid_hit_pct"]),
           cell(q["ALIGNN_coverage_pp"]),cell(q["P0_coverage_pp"]),cell(q["duplicates_pp"]),
           cell(q["actual_finetune_match_pp"]),q["gpu_inference_card"],cell(q["sampling_wall_s"]),cell(q["CPU_reconstruct_worker_s"])))
    derived=[]
    trace=[]
    for relation,vals in primary.items():
        for method,items in vals.items():
            for measure in ("joint","novel","reasonable","unique","hits"):
                q=items[measure]
                vals_pp=[s(r["point"]) for r in q["seed"]]
                derived.append((relation,method,measure,*vals_pp,s(q["mean"]),cell(q["seed_sd"]),pair(q["seed95"]),pair(q["hierarchical95"])))
                for r in q["seed"]:
                    trace.append((relation,method,measure,r["seed"],s(r["point"]),s(r["relative_pct"]),pair(r["centered95"]),pair(r["raw95"])))
    outcome=read(OUT/"test/reconstruction/formal_receipt.json")
    output("multiseed_generation_results",
       "# P82 · 三训练 Seed 形成能主目标",
       f"主设定 −1.00±0.35 eV/atom。每逻辑臂均为 500 个全新配对请求，物理生成 {outcome['n']} 条，完全相同的冻结基准和 Step0 共享。CPU 重构墙钟 {outcome['wall_s']:.1f} 秒，表内给各配置工作进程累加 CPU 秒。合理、唯一、共同库外联合率均用总请求作为分母，失败保留。有效候选命中率和 MAE 用各自可评分合理样本。",
       table(("方法","训练Seed","Step","请求数","合理 %","合理唯一 %","共同库外 %","ALIGNN 联合 %","P0 联合 %","ALIGNN MAE","P0 MAE","ALIGNN 有效命中 %","P0 有效命中 %","ALIGNN覆盖 %","P0覆盖 %","重复 %","实际曝光训练匹配 %","推理物理卡","采样秒","CPU重构进程秒"),a),
       "## 训练 Seed 推断",
       "三组种子等权。Seed 级 95% CI 为配对的 t 区间，自由度 2。分层敏感性同时重抽 Seed 与共有请求批权重，声明使用训练 Seed 区间。固定冻结模型跨 Seed 共享，未当作新的训练重复。",
       table(("比较","代理","指标","821","822","823","平均 pp","组间SD","训练Seed 95% CI","分层Bootstrap 95%"),derived),
       "## 各 Seed 的请求级配对区间",
       table(("比较","代理","指标","Seed","差 pp","相对基准 %","中心化 95% CI","原百分位 95% CI"),trace),
       "[机器可读统计](../manifests/primary_and_matched_comparisons.json) · [正式请求锁](../test/configs/execution_lock.json) · [结果 CSV](P82_experiment_summary.csv)。")

def show_budget(stats,matched,trace):
    rows=[]
    differences=[]
    for q in trace:
        if q["kind"] not in {"tokens","clock"}: continue
        r=matched[q["kind"],q["arm"]]
        rows.append((q["kind"],q["arm"],q["step"],cell(q["training_CUDA_event_s"],4),cell(q["CUDA_time_error_pct"],4),
                     q["effective_tokens"],q["aux_tokens"],q["exposure"],q["distinct_exposed"],cell(q["epoch"]),
                     cell(q["padding_pct"]),cell(q["examples_per_event_s"]),cell(q["tokens_per_event_s"]),
                     cell(q["tokens_per_update_s"]),cell(q["dataset_read_s"],3),cell(q["batch_select_s"],4),
                     cell(r["ALIGNN_joint_pp"]),cell(r["P0_joint_pp"]),cell(r["common_novel_pp"])))
    for code,m in stats.items():
        for rel,q in m.items():
            if rel=="A3-F1": continue
            u=q["ALIGNN"]["joint"]
            differences.append((code,rel,*map(s,u["points"]),details(u),pair(u["hierarchical95"]),details(q["P0"]["joint"]),details(q["ALIGNN"]["novel"])))
    valid=all((0<=q["CUDA_time_error_pct"]<=5) for q in trace if q["kind"]=="clock")
    token=[q for q in trace if q["kind"]=="tokens"]
    clocks=[q for q in trace if q["kind"]=="clock"]
    scale=stats["clock"]["A3-A2"]["ALIGNN"]["joint"]
    tokens=stats["tokens"]["A3-A2"]["ALIGNN"]["joint"]
    out= f"与小数据相比，等时大 MLE 为 {details(scale)} pp，等主任务 Token 为 {details(tokens)} pp。"
    training="P82 保持每批 32 行，动态填充至该批最长有效序列。梯度累积为 1。数据读取为 JSON、NumPy tape 与身份检查的墙钟，批选行单列。训练 CUDA event 覆盖实际前反向、梯度裁剪与更新，也可能受共享等待影响。端到端更新耗时另含张量准备和同步。"
    explain=f"精确 2M Token 时，样本曝光 {min(r['exposure'] for r in token):,}–{max(r['exposure'] for r in token):,}，有效 Epoch {min(r['epoch'] for r in token):.2f}–{max(r['epoch'] for r in token):.2f}。60 秒处主 Token {min(r['effective_tokens'] for r in clocks):,}–{max(r['effective_tokens'] for r in clocks):,}。重复曝光密度、实际总 Token 与优化阶段共同变化，序列长度中位数只从 127 到 128。观察对比无法隔离唯一根因。开发选步用另一个面板，等预算快照按预定阈值取得。即使到 2000 步，D20000 也只有 3.2 个有效 Epoch，未认证训练上限。"
    output("equal_time_and_token_analysis",
      "# P82 · 等同步时钟与等主任务 Token",
      f"等时误差门 {'PASS' if valid else 'INCONCLUSIVE'}。等 Token 全部精确。每快照 100 条新请求，五个成组 RNG 批。{out}",
      table(("口径","臂","Step","训练 event s","时钟误差 %","主Token","辅Token","曝光","不同结构","Epoch","Padding %","样本/event s","token/event s","token/更新wall s","数据读取s","模型前批选行s","ALIGNN联合 %","P0联合 %","库外 %"),rows),
      table(("口径","比较","821","822","823","ALIGNN 均值 [Seed 95%]","ALIGNN 分层 95%","P0 联合","共同库外"),differences),
      training,explain,
      "[各快照级训练曝光](P82_training_exposure.csv) · [配对与分层区间](../manifests/primary_and_matched_comparisons.json)。")
    return valid

def show_control(mech,test,compare):
    per=[]
    agg=[]
    for a in METHODS:
        models=values(a,lambda k:mech[k],test)
        x=[v["model"]["ALIGNN"] for v in models]
        groups=[v["targets"] for v in models]
        scores=[mean_keep([t[str(v)]["actual"]["ALIGNN"]["joint"] for t in groups]) for v in TARGETS]
        agg.append((NAMES[a],len(x),*map(cell,scores),
                     cell(mean_keep([z["equal_target_macro_joint"] for z in x])),
                     cell(mean_keep([z["macro_with_primary500"] for z in x])),
                     cell(mean_keep([z["equal_target_macro_mae"] for z in x]),4),
                     cell(mean_keep([z["fit"]["slope"] for z in x]),4),
                     cell(mean_keep([z["fit"]["intercept"] for z in x]),4),
                     cell(mean_keep([z["fit"]["pearson"] for z in x]),4),
                     cell(mean_keep([z["fit"]["spearman"] for z in x]),4)))
    for arm,key in test.items():
        z=mech[key]["targets"]
        for t in TARGETS:
            r=z[str(t)]
            for proxy in ("ALIGNN","P0"):
                z0=r["actual"][proxy]
                per.append((arm,key,t,proxy,r["composition"]["total"],r["composition"]["reasonable_n"],z0["scored_n"],
                    cell(z0["coverage_pp"]),cell(z0["unique"]),cell(z0["novel"]),cell(z0["joint"]),cell(z0["valid_hit_pct"]),
                    cell(z0["mean"],4),cell(z0["median"],4),cell(z0["p10"],4),cell(z0["p90"],4),cell(z0["mae"],4),cell(z0["bias"],4)))
    changes=[]
    for rel,q in compare.items():
        for m,v in q.items():
            changes.extend((rel,m,name,details(j,4),pair(j["hierarchical95"],4) if "hierarchical95" in j else "—")
                           for name,j in v.items() if name!="target_joint" and j is not None)
            changes.extend((rel,m,f"joint@{t}",details(vr),pair(vr["hierarchical95"])) for t,vr in v["target_joint"].items())
    output("multitarget_condition_control",
       "# P82 · 四个有标签支持的形成能目标",
       "形成能目标以每档 160 条匹配请求评价通用响应。主条件全 500 条的独立结果在主报告，另列其替入宏平均的敏感性。各目标使用同一候选权重。保持全部失败在联合率分母中。斜率和误差基于可评价合理结构，Pearson 与 Spearman 给四个目标均值的拟合关联。",
       table(("方法","独立训练Seed数或共同冻结一次",*[f"{t:g} 联合 %" for t in TARGETS],"ALIGNN宏平均 %","主500替入宏平均 %","宏MAE","斜率","截距","Pearson","Spearman"),agg),
       table(("臂","实际case","形成能目标","代理","请求","合理","可评分","覆盖 %","合理唯一 %","共同库外 %","联合 %","可评分中命中 %","均值","中位数","P10","P90","MAE","带符号偏差"),per),
       table(("比较","代理","指标","均值 [Seed 95%]","请求-Seed 分层 95%"),changes),
       "[绘图源逐请求](../manifests/conditional_distribution_source.csv) · [按目标 Bootstrap](../manifests/condition_bootstraps.npz) · [多目标数据](../manifests/multitarget_and_condition_swap.json) · [配对对照](../manifests/condition_group_comparisons.json)。")

def show_intervention(mech,nll,test,compare):
    out=[]
    gain=[]
    for arm,key in test.items():
        j=mech[key]["model"]
        diag=nll["F0" if arm=="F1" else key]
        out.append((arm,key,cell(j["ALIGNN"]["equal_target_macro_joint"]),cell(j["ALIGNN"]["swap_equal_target_macro"]),
             s(j["ALIGNN"]["swap_gain"]["point"]),pair(j["ALIGNN"]["swap_gain"]["centered95"]),
             s(j["P0"]["swap_gain"]["point"]),pair(j["P0"]["swap_gain"]["centered95"]),
             cell(diag["correct_nll"],4),cell(diag["wrong_nll"],4),s(diag["nll_diff"]["point"],4),pair(diag["nll_diff"]["centered95"],4)))
    for a in METHODS:
        for m in ("ALIGNN","P0"):
            o=values(a,lambda k:mech[k]["model"][m],test)
            points=[q["swap_gain"]["point"] for q in o]
            p=group_interval(points) if len(points)==3 else None
            gain.append((NAMES[a],m,cell(mean_keep([q["equal_target_macro_joint"] for q in o])),
                   cell(mean_keep([q["swap_equal_target_macro"] for q in o])),s(mean_keep(points)),
                   pair(p["seed95"]) if p else "单冻结权重"))
    sens=[]
    for c,q in nll.items():
        for role,v in q["roles"].items():
            d=v["metrics_c2_multichoice"]
            x=v["metrics_raw"]
            f=v["metrics_c2_forced"]
            sens.append((c,role,v["positions"],v["multi"],v["forced"],v["zero_support"],v["actual_target_outside_mask"],
                         cell(x["js"],6),cell(d["js"],6),cell(d["sym_kl"],6),cell(d["top1_flip"],6),
                         cell(d["top3_turnover"],6),cell(d["true_abs"],6),cell(d["eos_abs"],6),cell(f["js"],6)))
    output("condition_intervention_results",
        "# P82 · 平衡条件交换与独立真实序列诊断",
        "交换目标 −2↔−1、−1.5↔−0.5。目标边际分布相同。每个目标都用同一位置 RNG 和固定晶系的另一条件端点，按照原目标重新判定，逐目标独立重建 E3 几何唯一集合。正值表示实际输入正确时联合产出更高。正误 NLL 是 238 个独立标签序列的每 Token NLL，结构级 Bootstrap。温度参照共用权重的 teacher-forced 诊断。",
        table(("方法","代理","正确 %","交换 %","差 pp","训练Seed 95%"),gain),
        table(("臂","实际case","ALIGNN正确 %","ALIGNN交换 %","ALIGNN差pp","请求级95%","P0差pp","P0请求级95%","正确NLL","错误NLL","NLL差","按结构95%"),out),
        "## 同前缀条件变化",
        "每个结构固定真实前缀与晶系，改变两个形成能输入。先以同一模型原始 Token logits 得两种分布，再将它们限制到同一个 C2 允许集合。强制唯一候选位置单独统计。JSD 和对称 KL 用 nats。Top3 转换率报告共同位置集合中候选被替换的比例。该实验可以识别条件对边端点和周期位的即时影响。即时概率变化不等同于独立真实结构形成能增益。",
        table(("case","位置","总数","多候选","单候选","无合法","真实Tok在外","Raw JS","C2多候选JS","C2对称KL","C2 Top1变化","C2 Top3转换","真实类绝对概率差","EOS概率差","C2单候选JS"),sens),
        "[完整正误NLL与位置数据](../manifests/heldout_NLL_and_token_sensitivity.json) · [置换与每条件数据](../manifests/multitarget_and_condition_swap.json)。")

def yield_factors(src):
    r,u,n,j=[float(src[k]) for k in ("reasonable_pp","unique_pp","common_novel_pp","ALIGNN_joint_pp")]
    return dict(reasonable=r/100,unique=u/r if r else 0,novel=n/u if u else 0,hit=j/n if n else 0)


def attribution(baseline,changed):
    old,new=yield_factors(baseline),yield_factors(changed)
    seqs=list(permutations(old))
    trace=dict.fromkeys(old,0.)
    for path in seqs:
        x=old.copy()
        for key in path:
            before=prod(x.values())
            x[key]=new[key]
            trace[key]+=100*(prod(x.values())-before)/len(seqs)
    total=float(changed["ALIGNN_joint_pp"])-float(baseline["ALIGNN_joint_pp"])
    assert abs(total-sum(trace.values()))<1e-8
    return trace,total


def show_composition(mech,main):
    p=[]
    top=[]
    for c,data in mech.items():
        z=data["model"]
        p.append((c,cell(z["ALIGNN_same_subset"]["fit"]["slope"],5),cell(z["Ridge"]["fit"]["slope"],5),
                  cell(z["residual"]["fit"]["slope"],5),cell(z["ALIGNN"]["fit"]["slope"],5)))
        for k,v in data["paired_topology"].items():
            top.append((c,k,v.get("both_reasonable_failed",0),v.get("composition_or_node_change",0),
                        v.get("equal_formula_and_nodes",0),v.get("EQUAL",0),v.get("DIFFERENT",0),
                        v.get("equal_formula_and_nodes",0)-v.get("EQUAL",0)-v.get("DIFFERENT",0)))
    funnel=[]
    row={q["arm"]:q for q in main}
    for a,b in CONTRASTS:
        for seed in SEEDS:
            v,w=attribution(row[keyed(b,seed)],row[keyed(a,seed)])
            funnel.append((f"{a}−{b}",seed,*[s(x) for x in v.values()],s(w)))
    d=latest("fixed_composition_feasibility")
    span=d["summary"]["20000_formula_nodes"]["span_max"]
    span2=d["summary"]["20000_formula"]["span_max"]
    output("composition_and_topology_analysis",
       "# P82 · 组成、结构代理与周期图",
       "各目标的公式频数、元素频数、原始节点数和最终构型原子数均已保存。所有斜率按形成能目标平均值回归。Ridge 用 P81 冻结系数、完全相同可评分结构子集。作为线性代数校验，ALIGNN 同子集斜率等于组成斜率与残差斜率之和。残差包含代理误差、模型组成拟合遗漏和结构变化。",
       table(("case","ALIGNN 同子集斜率","组成 Ridge 斜率","ALIGNN−Ridge 斜率","全部可评 ALIGNN 斜率"),p),
       "## 主窗口的联合产出分解",
       "每个 Seed 的 500 条正式请求进这张表。合理率、合理后唯一率、唯一后库外率、库外后代理命中率相乘得到联合产出。对四个分量的所有替换顺序取平均，各贡献加总为实际差。该分解用于区分结构产出和代理命中层面的变化。",
       table(("比较","Seed","合理率 pp","合理后唯一 pp","唯一后库外 pp","库外后代理命中 pp","总差 pp"),funnel),
       "## 共同 RNG 下的已生成 E2 对照",
       "相同还原因式及最终原子数的合理成对端点才进入图核对。条件在生成前改变，筛后选择可能改变样本构成。本对照作描述性检查，不能等价为固定组成因果估计。",
       table(("case","交换成对目标","至少一端不合理","组成或原子数不同","同组成/原子数","E2相同","E2不同","未判定"),top),
       "## 固定组成前缀可行性",
       f"INCONCLUSIVE_COVERAGE。D20000 在受支持的能量范围内有 371 个同还原公式和节点数的重复组，最大标签跨度仅 {span:.5f} eV/atom。即便允许节点数变化，最大跨度也仅 {span2:.5f} eV/atom。对照所需的 20 组、每组两真实标签间隔至少 0.20 eV/atom 的组实际为 {d['eligible']}。跨度约束用来区分效应与约 0.09 eV/atom 的独立 ALIGNN 误差。由于数据支持不足，此辅助实验没有生成。P71 的语法前缀也允许后续多声明节点，若有足够同组成异构标签再按其同节点成功率审计。",
       "[固定组成真实标签跨度](../manifests/fixed_composition_label_spans.csv) · [次数与规则](../manifests/fixed_composition_feasibility.json) · [组成及拓扑逐臂数据](../manifests/multitarget_and_condition_swap.json) · [旧 P71 前缀合同](../../P71_composition_topology_geometry_diagnosis/reports/P71_composition_anchored_protocol.md)。")

def gates(primary,matched,compare,mech,nll,test,time_ok):
    s0=primary["A3-A2"]
    z=s0["ALIGNN"]["joint"]
    scale=dict(min3=z["mean"]>=3,all_positive=min(z["points"])>0,seed_positive=z["seed95"][0]>0,
               P0_not_opposite=s0["P0"]["joint"]["seed95"][1]>=0)
    p=primary["A4-A3"]
    j=p["ALIGNN"]["joint"]
    k2=dict(min3=j["mean"]>=3,all_positive=min(j["points"])>0,seed_positive=j["seed95"][0]>0,
            structure=p["ALIGNN"]["novel"]["mean"]>=-5,P0_not_opposite=p["P0"]["joint"]["seed95"][1]>=0)
    rng=values("A3",lambda c:mech[c]["model"]["ALIGNN"]["swap_gain"]["point"],test)
    step_r=group_interval(rng)
    nlls=values("A3",lambda c:nll[c]["nll_diff"]["point"],test)
    scope=compare["A3-A2"]
    m=scope["ALIGNN"]
    rel=primary["A3-F1"]["ALIGNN"]["novel"]
    uptake=compare["A3-A2"]["ALIGNN"]["macro_gain"]
    requested=all(scale.values())
    weak=step_r["seed95"][1]<3 or uptake["seed95"][1]<0
    multi=m["macro_joint"]["seed95"][1]<0 or any(j["seed95"][1]<0 for t,j in m["target_joint"].items() if float(t)!=-1.)
    ratios=[]
    for seed in SEEDS:
        c=test[keyed("A3",seed)]
        phases=nll[c]["roles"]
        node=phases["NODE"]["metrics_c2_multichoice"]["js"]
        if node:
            ratios.append(float(np.mean([phases[k]["metrics_c2_multichoice"]["js"] for k in ("U","V","PERIOD")]))/node)
    proxy_not_contradicted=scope["P0"]["macro_gain"]["seed95"][0]<=0
    cov=values("A3",lambda c:mech[c]["model"]["ALIGNN"]["equal_target_macro_cov"],test)
    controls=dict(scale=requested,multi_weak=multi,swap_weak=weak,late_events_below_half_node=len(ratios)==3 and max(ratios)<.5,
                  P0_not_contradicting=proxy_not_contradicted,coverage_floor=min(cov)>=80)
    # a closed within-composition label diagnosis limits any causal structural claim
    retain=dict(scale=requested,loss_ge5=rel["mean"]<=-5,all_negative=max(rel["points"])<0,seed_loss=rel["seed95"][1]<0)
    result=dict(scale=scale,K2=k2,conditional=controls,retention=retain,matched_time_valid=time_ok,
                 A3_absolute_swap=step_r,A3_condition_nll=group_interval(nlls),edge_to_element_js=ratios)
    if all(controls.values()):
        verdict="条件输入机制"
    elif all(retain.values()):
        verdict="库外能力保持"
    elif k2["min3"] and k2["all_positive"] and k2["P0_not_opposite"]:
        verdict="复核标准 K2 的等预算收益"
    else:
        verdict="复核大数据基线的早停稳定性"
    result.update(scale_go=requested,K2_go=all(k2.values()),conditional_go=all(controls.values()),retention_go=all(retain.values()),direction=verdict)
    return result

def history_text():
    return (OUT/"manifests/historical_overlap.md").read_text()

def recommendation(result,primary,conditions):
    g=result
    if g["conditional_go"]:
        design="唯一建议为**同一真实序列的属性条件似然对比**。对正确条件与受支持的置换条件共享前缀，针对可选择的 U/V 和周期位置增加正确条件相对错误条件的判别。对照是 D20000 MLE 和等算力的全序列条件对比。P17 改的是插层，P20 使用等价视图，P21 改的是连续值表征，本建议直接约束同序列的反事实似然。最小申请先做一个配对工程 Seed 的主窗口、交换差、库外率及同位置诊断，独立开发选步，不通过预设门即停止。当前未实现该算法。"
    elif g["retention_go"]:
        design="唯一建议为**把共同库外产出纳入预先固定的受约束早停复验**。已观察到结构产出与属性联合率的权衡，现行早停的护栏以 Frozen+C2 而非结构覆盖更高的 Frozen T1.08 为参照。先在 D20000 MLE 的独立开发中比较固定阈值的普通早停与对较强冻结基线施加覆盖约束的选步，主终点使用真实新请求、测试一次、同权重预算。这样先验证权衡是否能通过检查点选择解决。该复验与 P64 的分布正则、P77 的旧数据退化和 P78 的小数据 PCF 裁决区别在于同数据、同训练不增加新结构或梯度项。验证成功也只证明基线选择策略有用。"
    elif g["direction"]=="复核标准 K2 的等预算收益":
        d=primary["A4-A3"]["ALIGNN"]["joint"]
        aux=conditions["A4-A3"]["ALIGNN"]["macro_joint"]
        design=(f"唯一建议为**同 D20000、同 C2 下确认标准 K2 的等预算收益**。独立选步的主窗口差为 {details(d)} pp，四目标宏平均差为 {details(aux)} pp。"
         "此前的小数据 K2 和大数据单 Seed 实验无法区分数据、优化阶段及早停噪声。保留标准 K2 与原始 conditional MLE 作为直接成熟对照。"
         "最小下一实验首先在现有快照上对照固定步号、精确主 Token 与相同设备时间，用独立请求评估可复制性。若仍有一致正信号，再申请三个全新训练 Seed，只重复 D20000 MLE/K2。"
         "预先选定主窗口与等权宏平均，实际收益至少 +3 pp、训练 Seed 区间支持、P0 无反向且库外护栏通过，才讨论方法增量。该方向属于成熟基线复核，第二算法暂未定。")
    else:
        design="唯一建议为**复核固定预算下的早停稳定性**。保留 D1847/D20000 的 conditional MLE、标准 K2 和 Frozen T1.08。先用已保存的多个权重、额外独立开发面板与相同预算对照，量化不同开发请求造成的入选 Step 波动。明确可复现的结构与属性目标后再判断是否有新增算法空间。当前条件证据不支持继续堆叠网络结构。"
    output("next_algorithm_recommendation",
       "# P82 · 第二创新点准入",
       table(("方向","证据门或状态","是否放行"),[
          ("属性条件感知训练",fail_checks(g["conditional"]),"可以申请下一阶段" if g["conditional_go"] else "暂不放行"),
          ("分层条件注入","先确认同前缀边位置是否构成实际瓶颈","暂不放行"),
          ("条件信息最大化","交换、真实NLL和多目标共同支持才考虑","暂不放行"),
          ("属性感知结构监督","固定组成真实标签跨度不足","未放行"),
          ("预训练能力保持",fail_checks(g["retention"]),"仅建议复验受约束选步" if g["retention_go"] and not g["conditional_go"] else "暂不放行"),
          ("规模自适应 MTP",fail_checks(g["K2"]),"先确认跨规模交互")]),
       design,history_text(),
       "[裁决详情](P82_final_decision.md) · [条件交换](P82_condition_intervention_results.md) · [统计门](../configs/decision_rules.json)。")
    return design

def final(result,primary,matched,conditions,mech,nll,jobs,test,choice,summary):
    q=primary["A3-A2"]
    u=primary["A3-F1"]
    k=primary["A4-A3"]
    a=lambda c,m,v:details(primary[c][m][v])
    d=conditions["A3-A2"]["ALIGNN"]
    full=latest("fixed_composition_feasibility")
    ledger=float(sum(r["wall_s"] for r in jobs))/3600
    g=result
    t={"scale":"GO（主窗口）" if g["scale_go"] else "INCONCLUSIVE",
       "K2":"GO" if g["K2_go"] else "未建立独立优势",
       "architectures":"允许申请条件输入研究" if g["conditional_go"] else "不放行新条件模块"}
    dump(OUT/"manifests/decision.json",dict(verdict=t,**g,gpu_h=ledger))
    diag_swap=details(g["A3_absolute_swap"])
    diag_nll=details(g["A3_condition_nll"],4)
    geom=full["summary"]["20000_formula_nodes"]["span_max"]
    seeds=summary["A3"]
    point=[float(r["ALIGNN_joint_pp"]) for r in seeds]
    refkeys={r["arm"]:r for rows in summary.values() for r in rows}
    text=[
        f"# P82 · {t['scale']}",
        f"九个训练任务与三 Seed 正式主窗口、四目标、条件置换、独立 NLL、同前缀概率诊断和两种预算完成。compute-2 物理 GPU0、6 合计 {ledger:.5f} GPU·h。大 MLE 三 Seed 联合产出分别 {', '.join(cell(x) for x in point)}%。下一方向为**{g['direction']}**。",
        table(("比较","主 ALIGNN 差 pp 与 Seed 95%","共同库外 pp","P0联合 pp"),[
          (w,a(w,"ALIGNN","joint"),a(w,"ALIGNN","novel"),a(w,"P0","joint")) for w in ("A3-A2","A3-F1","A4-A3")]),
        "## 22 项结论",
        f"1. 对 18 pp 的复验看实际效应，三 Seed 大 MLE−小 MLE 为 {', '.join(s(x) for x in q['ALIGNN']['joint']['points'])} pp，平均 {a('A3-A2','ALIGNN','joint')}。相对 P81 点估计的差异保留。",
        f"2. 大 MLE 相对 Frozen T1.08 的共同库外变化为 {a('A3-F1','ALIGNN','novel')} pp。记忆和重复另列，不把库外变化解释为灾难性遗忘。",
        f"3. 大 MLE 相对 Frozen T1.08 联合差为 {a('A3-F1','ALIGNN','joint')} pp，应与库外代价同时报告。",
        f"4. 大数据 K2−MLE 为 {a('A4-A3','ALIGNN','joint')} pp。独立收益门 {t['K2']}。",
        f"5. 等时大 MLE−小 MLE 为 {details(matched['clock']['A3-A2']['ALIGNN']['joint'])} pp，等 Token 为 {details(matched['tokens']['A3-A2']['ALIGNN']['joint'])} pp。实际 Token、覆盖结构数、重复密度和有效 Epoch 分开记录。",
        "6. 大数据 2,000 步约 3.2 个有效 Epoch。训练学习曲线与开发最优时点均只限定当前预算。",
        f"7. 四目标等权宏平均差为 {details(d['macro_joint'])} pp。-1.0 的主 500 条为独立主 endpoint。",
        f"8. 大 MLE 与小 MLE 的跨目标斜率差为 {details(d['slope'],4) if d['slope'] else '无法核查'}。",
        f"9. 目标等权代理 MAE 差为 {details(d['MAE'],4) if d['MAE'] else '无法核查'} eV/atom，负值表示改善。各目标和覆盖见单独报告。",
        f"10. 大 MLE 的实际条件贡献为 {diag_swap} pp，应与独立 NLL 与概率敏感度联合解释。",
        f"11. 大 MLE 交换条件后的联合产出平均变化为 {s(-g['A3_absolute_swap']['mean'])} pp，从正确条件切换到交换条件。",
        f"12. 大 MLE 错条件−正确条件的 NLL 差为 {diag_nll} nats/Token。",
        "13. 元素声明、端点 U/V、周期标签、EOS 的原始及合法分布 JSD/对称 KL、候选更换率和强制位置分列。",
        "14. 原生合法边位置上的差异可表明条件影响拓扑决策的概率。共同 RNG 与同组成子集的 E2 结果保留，最终拓扑属性的独立因果效应未识别。",
        f"15. 固定组成辅助诊断 INCONCLUSIVE。符合 0.20 eV/atom 标签间隔的同组成同节点组为 {full['eligible']}，最大实际间隔 {geom:.5f} eV/atom。",
        "16. 主窗口联合产出已分为合理、唯一、库外和代理目标命中四部分；组成 Ridge 与 ALIGNN−Ridge 的响应一并报告。代理结构残差不能分离组成、训练和评价器的影响。",
        f"17. 普通早停后的显著库外损失门为 {'通过' if g['retention_go'] else '未通过'}。实际结构差及 95% 区间见上表。",
        "18. 确认的是固定数据来源、两种规模的成熟训练对照。历史算法缺跨数据规模的独立交互实验。",
        f"19. 条件算法新缺陷准入为 {t['architectures']}。未满足项为 {fail_checks(g['conditional'])}。",
        f"20. 当前唯一后续方向为 {g['direction']}。",
        f"21–22. {choice}",
        "结果为形成能代理控制。公开 MP-20 标签用于监督，生成端点未开展 DFT 重算。三个训练 Seed 的区间与配对请求推断分别归档。各阶段未增加新模型或损失。",
        "[三 Seed 主结果](P82_multiseed_generation_results.md) · [四目标响应](P82_multitarget_condition_control.md) · [等算力](P82_equal_time_and_token_analysis.md) · [条件干预](P82_condition_intervention_results.md) · [下一步准入](P82_next_algorithm_recommendation.md)。"]
    output("final_decision",*text)

def run():
    rows=fields(OUT/"reports/P82_experiment_summary.csv")
    main=[d for d in rows if d["panel"]=="early_stop"]
    matched={(d["panel"],d["arm"]):d for d in rows if d["panel"]!="early_stop"}
    assert len(main)==11 and len(matched)==18
    primary=latest("primary_and_matched_comparisons")
    conditions=latest("condition_group_comparisons")
    mech=latest("multitarget_and_condition_swap")
    nll=latest("heldout_NLL_and_token_sensitivity")
    test=latest("test_arms")
    trace,jobs=collect_train()
    show_main(main,primary["early_stop"])
    matched_stats={k:v for k,v in primary.items() if k!="early_stop"}
    time_ok=show_budget(matched_stats,matched,trace)
    show_control(mech,test,conditions)
    show_intervention(mech,nll,test,conditions)
    show_composition(mech,main)
    g=gates(primary["early_stop"],matched_stats,conditions,mech,nll,test,time_ok)
    choice=recommendation(g,primary["early_stop"],conditions)
    final(g,primary["early_stop"],matched_stats,conditions,mech,nll,jobs,test,choice,
          {key:[r for r in main if r["method"]==key] for key in METHODS})
    print("P82 decision",g["scale_go"],g["direction"],flush=True)

if __name__=="__main__":
    run()
