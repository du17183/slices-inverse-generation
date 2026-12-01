"""Publish P46 reproducible tables, seed-level decisions and the thesis boundary."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean,median,stdev

import numpy as np
from scipy.spatial.distance import jensenshannon
from stats46 import aggregate, effect, gen
from stats45 import safe_ratio

from decide46 import decide
from study46 import DATA, HERE, PLAN, P45, START_SHA, data, dump, runpath


def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join("---" for _ in head)+" |",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def num(x,n=3):
    return "不可用" if x is None else f"{x:.{n}f}"


def delta(x,scale=1,n=3):
    show=lambda z:num(z*scale,n) if z is not None else "不可用"
    return show(x["delta"])+(" ["+", ".join(show(z) for z in x["ci"])+"]" if x["ci"] is not None else "")


def md(name,text):
    (HERE/"reports"/f"P46_{name}.md").write_text(text.strip()+"\n")


def csvsave(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/"reports"/f"P46_{name}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)



def validation_compare():
    results={}
    for arm in ("M0","M1","M2","M3T"):
        out={}
        for s in PLAN["seeds"]:
            m1=runpath(s,"M1")
            m3=runpath(s,"M3")
            p=m1/"step_0" if arm=="M0" else (
                m3/f"step_{data(m3/'receipt.json')['active_match']['step']}" if arm=="M3T"
                else runpath(s,arm)/"step_2000")
            u,v=(sorted(data(q/"validation_rows.json"),key=lambda r:r["group"])
                 for q in (m3/"step_2000",p))
            assert [x["group"] for x in u]==[x["group"] for x in v]
            out[s]={}
            for k in ("nll","long_nll","eos","sequence"):
                members=[i for i,r in enumerate(u) if k!="long_nll" or r["long"]]
                g=gen("validation",s,k)
                n=len(members)
                counts=g.multinomial(n,np.full(n,1/n),size=PLAN["bootstrap"])
                def accumulate(rows):
                    selected=[rows[i] for i in members]
                    numer=np.array([r["eos_nll"] if k=="eos" else r["nll_sum"] for r in selected])
                    denom=np.array([r["n"] if k in ("nll","long_nll") else 1 for r in selected])
                    return float(numer.sum()/denom.sum()),safe_ratio(counts@numer,counts@denom)
                out[s][k]=effect(accumulate(u),accumulate(v),k)
        per={str(s):{k:v[0] for k,v in out[s].items()} for s in PLAN["seeds"]}
        combined={k:aggregate([per[str(s)][k]["delta"] for s in PLAN["seeds"]],
                     [out[s][k][1] for s in PLAN["seeds"]],"validation"+arm+k)
                  for k in ("nll","long_nll","eos","sequence")}
        results[f"M3-{arm}"]=dict(seeds=per,combined=combined)
    dump(DATA/"validation_statistics.json",results)
    return results


def audit_and_training():
    old=data(DATA/"historical_p45_reconciliation.json")
    before=data(P45/"runs/M3K2/receipt.json")
    starts=data(DATA/"design_manifest.json")["schedules"]
    pre=data(DATA/"cpu_preflight.json")
    selected=data(DATA/"roster.json")["42"]
    in_band=sum(abs(r["reference_energy"]-PLAN["target"])<=PLAN["proxy_window"] for r in selected[::10])
    md("historical_audit",f"""
# P46 历史审计

【已直接核查】P45 归档和 P46 引用的 {pre['source_identities']} 项历史权重、代码、冻结配置和证据 SHA 通过。冻结 P17 M1 Seed42 的 SHA 为 `{START_SHA}`。逐结构重算对照均与 P45 CSV 一致，C0/C2 不能合并分母。P45 K=2 的记录实际以 2,000 步、Batch32、AdamW fused、β=(.9,.95)、常数 lr=1e−4、无 warmup、无另设 scheduler、全局剪裁 1、矩阵衰减 .1、梯度累积 1、FP32 权重及 BF16 autocast 训练。因果主干和 H1 继承 P17，只有一个独立未来 Block，与 H1 共享词表投影。损失为等权两个有效位置 CE 的平均，Lambda=1。未来头部署关闭。P45 K=2 有效原始曝光 {int(before['counts']['input_tokens']):,}、辅助标签 {int(before['counts']['future_labels']):,}、活跃更新 {before['counts']['step_s']:.2f}s（{before['counts']['step_s']/3600:.5f} GPU·h）、臂内墙钟 {before['wall_s']:.2f}s。原始 C2 使用 P30，首 EOS 使用 P28，对应文件在来源锁固定。

{table(["历史臂","解码","合理唯一/300","祖先训练外唯一/300","代理 MAE","P30 两两","合理唯一/分"],[(r['arm'],r['decode'],r['unique'],r['novel'],num(r['proxy_mae'],4),num(r['geometry'],4),num(r['unique_min'],2)) for r in old])}

P45 K=2 相对同曝光 MLE，C0 −21 个而 C2 +32 个。相对冻结 M0 的 C2 合理唯一由 277 增至 284，训练外由 274 降至 250。P46 保留这两个反向结论作为明确反证。抽样 roster 有 {in_band} 个窗口内验证组。固定 50 个条件组时余下 {50-in_band} 个按原锁定目标的绝对形成能差补足，实际请求目标一律 −1.0、晶系按固定相同组，阈值保持 .35。此规则在 P46 产生任何训练或生成结果前确定。CPU 前两次入口检查揭示 Test 归档没有 P43 event 视图及窗口不足 50 组，完成了 P27 CSV Test 身份校验和上述抽样修复，旧失败日志留存。

[历史具体差值](../../P45_advanced_sequence_architecture/reports/P45_mtp_pilot_results.md) · [来源 SHA](../data/source_lock.json) · [实际请求身份](../data/roster.json)。
""")
    out=[]
    histories=[]
    vrows=[]
    for s in PLAN["seeds"]:
        for a in ("M1","M2","M3"):
            loc=runpath(s,a)
            rec=data(loc/"receipt.json")
            assert rec["updates"]==PLAN["updates"] and rec["seed"]==s and rec["init_sha"]==START_SHA
            c=rec["counts"]
            k=starts[str(s)]
            assert c["input_tokens"]==c["next_labels"]==k["effective_input_tokens"]
            assert c["future_labels"]==(k["future_labels_k2"] if a=="M3" else 0)
            with (loc/"updates.jsonl").open() as in_:
                entries=[json.loads(line) for line in in_]
            assert len(entries)==rec["updates"]
            future_nll=sum(z["components"][1]*z["future_labels"] for z in entries)/c["future_labels"] if a=="M3" else None
            histories.append((s,a,rec["updates"],num(entries[0]["components"][0],4),num(entries[-1]["components"][0],4),
                      num(future_nll,4),num(median([z["norm"] for z in entries]),4),num(max(z["norm"] for z in entries),3),
                      num(rec["peak_allocated"]/2**30,3),num(rec["wall_s"],2)))
            out.append((s,a,rec["updates"],c["input_tokens"],c["next_labels"],c["future_labels"],c["total_labels"],
                      num(c["estimated_train_flops"]/1e15,4),num(c["step_s"],2),num(c["step_s"]/3600,5),
                      num(rec["peak_allocated"]/2**30,3)))
            for label,v in sorted(rec["validation"].items(),key=lambda q:int(q[0])):
                vrows.append((s,a,label,num(v["nll"],6),num(v["sequence_mean"]),num(v["long_nll"],6),num(v["eos"],6),
                              *(num(v["role_nll"][k],4) for k in ("NODE","U","V","PERIOD"))))
    md("training_results",f"""
# P46 训练结果

【已直接核查】九个独立训练均从同一基础 SHA 开始。三 Seed 的 M1/M2/M3 均通过逐 Seed 原始 Token、H1 和辅助标签计数。同一 Seed 三臂有同一 schedule，三 Seed 之间不同。损失比较仅用同一 H1，训练 Loss 留在逐步原始日志中。下表 H1 首末步受批差影响，仅描述训练记录。辅助 NLL 是对每步辅助 CE 按有效标签加权的全程平均。日志逐步保留 LR、梯度、原始输入、辅助监督、实际时钟、峰值显存和硬件身份。

{table(["Seed","臂","更新","首 H1","末 H1","辅助 NLL","剪裁前梯度中位","最大","峰值 GiB","进程内总秒"],histories)}

所有 500/1000/2000 快照含模型、优化器、哈希与验证。M3 还保存活跃时间匹配点。[九臂档案](../runs/)。
""")
    validation=validation_compare()
    valtable=table(["比较","Seed/三 Seed","H1 Δ [95%]","长组 Δ [95%]","EOS Δ [95%]","序列 Δ [95%]"],
       [(a,s,*(delta(m[k],1,5) for k in ("nll","long_nll","eos","sequence")))
        for a,p in validation.items() for s,m in [*p["seeds"].items(),("三 Seed",p["combined"])]])
    md("validation_nll",f"""
# P46 同一 H1 验证

【已直接核查】冻结 238 个真实前缀验证组、相同 BOS/EOS 和 BF16 规则。序列 NLL 为逐组求和再平均，长序列门 ≥240。有额外行的 step 为按 GPU 活跃时钟选定的 M3T。所有 step 0 等于冻结 M0 的同条件预测。原始逐组 NLL 留存用于独立复算。

{table(["Seed","臂","步","H1 NLL","序列 NLL","长组 NLL","EOS","节点","U","V","周期"],vrows)}

{valtable}

同一固定验证晶体组配对重抽。三 Seed 结合区间仍以 Seed 为训练单位。M3−M3T 仅诊断同一路线的时钟截断。
""")
    g=data(DATA/"gpu_generate_receipt.json")
    t=data(DATA/"gpu_train_receipt.json")
    timing=[]
    for s in PLAN["seeds"]:
        q=data(runpath(s,"M3")/"receipt.json")["active_match"]
        timing.append((s,q["step"],num(q["m1_active_s"],2),num(q["active_s"],2),
                       num(100*q["gap_ratio"],3)+"%",q["approximation"]))
    md("compute_budget",f"""
# P46 预算与计量

P45 正式 M1/M2/同跨度 MTP 的活跃更新约 118–130 秒/臂，预计九臂活跃合计约 0.31 GPU·h。按 P45 每 300 条每解码约 26–31 秒，主矩阵加时钟对照 15,000 条约 22–26 分钟纯 decode。计入进程启动、checkpoint I/O、验证、等待重构与三次串行计时面板，事前宽估 1–2 GPU·h，硬界 3 GPU·h。正式主请求没有因中途结果缩减。前置控制器首次因缺少导入在任何 CUDA 子进程启动前退出，0.216s NVML 归档另记。

实际训练阶段持卡 {t['elapsed_s']/3600:.5f} GPU·h，生成及同步计时 {g['elapsed_s']/3600:.5f} GPU·h，累计 **{g['total_s']/3600:.5f} GPU·h**。同一张 H20（{g['card']['index']}，`{g['card']['uuid']}`），最终目标卡进程 {g['claimed_card_current_pids']}。活跃训练包括批处理、拷贝、前向反向和优化器，保存加载、同步计时的 CPU 后处理和持卡空隙在 GPU·h 总账单列。第一个训练控制会话在 Seed43 MLE 子进程仍运行时退出。保留该子进程并核验完成的权重哈希，后续训练从下一未开始臂继续。前一段按首个观察到卡释放的时间做保守上界计账，原始状态保存在 [接续收据](../data/gpu_reattach.json)。FLOPs 是 P45 模型估算且 M2 按实际单 residual 替换，相同算法和实际时间不混作等算力证明。

{table(["Seed","臂","更新","输入","H1","额外","总标签","PFLOP 估","活跃秒","活跃 GPU·h","峰值 GiB"],out)}

{table(["Seed","M3T step","M1 活跃 s","M3T 活跃 s","匹配差","≤5%"],timing)}
""")
    return g


def frequency_diff(left,right):
    keys=sorted(set(left)|set(right))
    if not keys or not sum(left.values()) or not sum(right.values()):
        return None
    return float(jensenshannon([left.get(k,0) for k in keys],[right.get(k,0) for k in keys],base=2))


def generation(stats):
    rows=stats["metrics"]
    mainrows=[r for r in rows if r["arm"]!="M3T"]
    csvsave("experiment_summary",[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in rows])
    body=[[r["seed"],r["arm"],r["decode"],r["requests"],r["reasonable_count"],r["unique"],r["novel"],r["seen"],
           r["raw_recon"],num(r["rate_syntax"]*100,1),num(r["rate_parsed"]*100,1),num(r["rate_eos_error"]*100,1),
           num(r["rate_proxy_mae"],4)+"/"+str(r["proxy_n"]),num(r["rate_proxy_hit_all"]*100,1),
           num(r["rate_proxy_hit_eligible"]*100,1),num(r["rate_proxy_coverage"]*100,1)] for r in rows]
    comp=[]
    for name,p in stats["contrasts"].items():
        for seed,g in [*p["seeds"].items(),("三 Seed",p["combined"])]:
            comp.append((name,seed,delta(g["unique"],100,2),delta(g["novel"],100,2),delta(g["seen_unique"],100,2),
                         delta(g["proxy_mae"],1,4),delta(g["reasonable"],100,2)))
    md("generation_results",f"""
# P46 生成和分 Seed 统计

【已直接核查】主矩阵 {sum(r['requests'] for r in mainrows):,} 请求，每格 500。M3T {sum(r['requests'] for r in rows if r['arm']=='M3T'):,} 请求单独用于活跃时钟敏感性。失败保留在全部请求分母。C0 与 C2 分开。M0 的 42/43/44 是三次采样区块，权重固定。原始合理数（含测试匹配）和排除测试匹配后的合理数在 CSV 分列；所有匹配证据、原始 Token ID 和 CIF 均可追溯。CPU 初始子进程导入冲突在任何结构前修复。后来一条原生重构超过 90 秒且未返回，留下所有半成品和日志，后续用同一后端加外部 105 秒兜底。已封存的 CPU 批次复用，未封存批次按原 Token 复评。极端超时继续作为失败计入每格请求分母。

{table(["区块","臂","解码","请求","合理","合理唯一","训练外唯一","已见唯一","重构","语法%","解析%","EOS 错%","代理 MAE/n","命中/全%","命中/合理%","覆盖/合理%"],body)}

【由数据推断】下方 Δ 为左减右，唯一计数在每次配对重抽重新去重。汇总以三 Seed 等权，使用 t(2) 与嵌套 bootstrap 的包络，原始两种区间和相对差均保存在 JSON。各种子对照仅反映固定两个权重下采样误差。

{table(["对比","训练 Seed/区块","合理唯一 Δpp[95%]","训练外 Δpp[95%]","已见 Δpp[95%]","代理 MAE Δ","合理率 Δpp"],comp)}

代理为冻结 NequIP OAM-L 加元素参考。P17 的 238 个参考 CIF 上形成能 MAE 0.186083 eV/atom，只作为旧域误差量级。P46 端点为代理评估，MAE 的有效预测分母随方法不同，需要与全部请求命中率一起解读。[P17 标定说明](../../P17_cross_attention/reports/P17_condition_analysis.md#形成能代理) · [全部区间与相对差](../data/generation_statistics.json)。
""")
    md("diversity_analysis",f"""
# P46 几何多样性

主指纹沿用 P30 径向、元素和体积，P38 邻域角度仅辅助。几何由每格合理唯一代表结构计算，同一原始晶体重复 token 表达不增加独立样本。簇数使用距离 ≤0.10 的连通分量，链式桥接可能合并局部簇。固定结构代表的两两和最近邻结果不会被解释为材料质量。

{table(["Seed","臂","解码","代表","两两 P30","最近邻","角距离","几何簇"],[(r['seed'],r['arm'],r['decode'],r['ns_geo'],num(r['rate_geometry'],4),num(r['mean_nearest'],4),num(r['rate_angular'],4),r['geometry_clusters']) for r in rows])}

{table(["对比","Seed42 P30 比","Seed43 P30 比","Seed44 P30 比","P30 Δ[95% CI]","角 Δ[95% CI]"],[(label,*(num(value['seeds'][str(s)]['geometry_ratio'],4) for s in PLAN['seeds']),delta(value['combined']['geometry'],1,4),delta(value['combined']['angular'],1,4)) for label,value in stats['contrasts'].items()])}
""")
    panel=stats["timing"]
    groups=[]
    for a in PLAN["arms"]:
        for d in ("C0","C2"):
            q=[r for r in panel if (r["arm"],r["decode"])==(a,d)]
            groups.append((a,d, *(num(median([x[k] for x in q]),2) for k in
             ("decoded_per_min","reconstructed_per_min","reasonable_unique_per_min")), 
             "/".join(num(x["total_seconds"],2) for x in q)))
    md("throughput_analysis",f"""
# P46 实测端到端吞吐

Seed42 区块的三种训练模型和冻结 M0 各固定 100 条×C0/C2，使用同一冻结权重及请求独立重复三轮。GPU 每组等到 CPU 匹配结束再开下一组，CPU 24 个固定物理核和同一热身进程池，全部三次时间都保留。每次实际输出 Token 与相应主矩阵前 100 条逐条一致。解码吞吐、重构吞吐和完全串行开始到终点的合理唯一吞吐各自报告，三轮表示调度变异。不同训练 Seed 的全量吞吐以 stage service 口径保存在 CSV。主矩阵中早期批次经历不同 CPU 监督入口，真实效率比较以同一受监督进程池下完成的三个配对计时重复为准。

{table(["臂","解码","GPU 生成请求/分中位","CPU 重构成功/分中位","完整合理唯一/分中位","三轮总墙秒"],groups)}

{table(["轮","臂","解码","唯一数","GPU s","重构 s","匹配 s","总壁秒","唯一/分"],[(r['round_id'],r['arm'],r['decode'],r['unique'],*(num(r[k],2) for k in ('decode_seconds','cpu_seconds','matcher_seconds','total_seconds','reasonable_unique_per_min'))) for r in panel])}

吞吐差可由输出分布带来的不同重构负担决定。H1 解码方法一致，MTP 辅助头未用于投机。
""")
    return mainrows


def novelty():
    audit=data(DATA/"novelty_reference_audit.json")
    records=data(DATA/"novelty_statistics.json")
    group={}
    for q in records:
        group[q["seed"],q["arm"],q["decode"]]=q["unique"]
    findings=[]
    for s in PLAN["seeds"]:
        for d in ("C0","C2"):
            for a in ("M1","M2","M0"):
                l,r=group[s,"M3",d],group[s,a,d]
                js=[frequency_diff(l[k],r[k]) for k in ("formulas","predicted_system","node_counts","edge_counts","lengths")]
                findings.append((s,d,a,l["train_matches"]-r["train_matches"],*[num(x,4) for x in js]))
    bins=("TRAIN_MATCH","HIGH_SIMILARITY","MID_SIMILARITY","DISTANT","UNAVAILABLE")
    md("novelty_and_memorization_analysis",f"""
# P46 新颖性与祖先训练集近邻

【已直接核查】祖先训练参考 {audit['train_total']:,}。训练 Token、完整 P43 事件、几何参考分别 {audit['token']:,} / {audit['event']:,} / {audit['fingerprints']:,}。逐结构先执行同组成、双向冻结 StructureMatcher，再以冻结 P30 指纹对完整训练集查最近邻。Token 与完整结构事件分别使用全训练集最小归一化 Levenshtein。CPU 多字位向量实现对照动态规划 {audit['verified_edit_tests']} 例通过。几何分箱阈值 .10 和 .30 辅助解释，String/Edit 不作为新颖性判定。训练匹配是记忆倾向的证据之一，普通组成相似亦可产生邻近；不能仅由此证明记住了训练反向路径。

{table(["Seed","臂","解码","重构","有效唯一","训练完整匹配","几何高","中","远","缺","Token/事件/几何最近中位","已有组成数/唯一"],[(r['seed'],r['arm'],r['decode'],r['all_reconstructed']['n'],u['n'],*[u['bins'].get(x,0) for x in bins],
          "/".join(num(u[k],4) for k in ('nearest_token_median','nearest_event_median','nearest_geometry_median')),
          u['known_formula']) for r in records for u in [r['unique']]])}

Jensen–Shannon 距离对照 M3 与三种参考的组成、重构晶系、节点、边数和长度分布。各分布与几何簇标签见逐样本证据。无法解析完整事件会保留原因。选择真实训练定义不因结果改变。

{table(["Seed","解码","参考","匹配计数差","组成 JS","晶系 JS","节点 JS","边 JS","长度 JS"],findings)}

[逐格分布](../data/novelty_statistics.json) · [训练参考及排除项](../data/novelty_reference_audit.json)。
""")


def decision(stats,gpu):
    gate=decide(stats)
    dump(DATA/"decision.json",gate)
    e=stats["contrasts"]
    get=lambda a,d,k:e[f"M3-{a}:{d}"]["combined"][k]
    questions=[
        ("三 Seed 是否复现",f"C2 相对 M1 的逐 Seed 差 {', '.join(delta(e['M3-M1:C2']['seeds'][str(s)]['unique'],100,2) for s in PLAN['seeds'])} pp。合并判定 {gate['status']}。"),
        ("相对同曝光 MLE",f"C2 Δ {delta(get('M1','C2','unique'),100,2)} pp。"),
        ("相对参数匹配 MLE",f"C2 Δ {delta(get('M2','C2','unique'),100,2)} pp。"),
        ("相对冻结 MatterGPT",f"C0 Δ {delta(get('M0','C0','unique'),100,2)}，C2 Δ {delta(get('M0','C2','unique'),100,2)} pp。"),
        ("C0 退化是否复现",f"相对 M1 合并 Δ {delta(get('M1','C0','unique'),100,2)} pp。每 Seed 见主表。"),
        ("C2 增益是否稳定",f"对 M1/M2 跨 Seed 力度条件 {gate['c2_positive_in_all']}。"),
        ("训练集外结构",f"相对 M1 的 C2 训练外 Δ {delta(get('M1','C2','novel'),100,2)}，相对 M0 Δ {delta(get('M0','C2','novel'),100,2)} pp。"),
        ("训练集记忆",f"相对 M0 的 C2 已见结构 Δ {delta(get('M0','C2','seen_unique'),100,2)} pp，配合真实匹配/近邻看分布。"),
        ("几何多样性",f"相对 M1 的 C0、C2 三 Seed 最低保留比分别 {num(min(gate['geometry_ratios'][0]),3)} / {num(min(gate['geometry_ratios'][1]),3)}。"),
        ("形成能代理误差",f"C2 vs M1 {delta(get('M1','C2','proxy_mae'),1,4)}，vs M0 {delta(get('M0','C2','proxy_mae'),1,4)} eV/atom。"),
        ("合理唯一结构吞吐",f"固定计时面板 C0/C2 相对于 M1 的吞吐比 {num(gate['throughput_ratio']['C0'],3)} / {num(gate['throughput_ratio']['C2'],3)}。"),
        ("数据与计算效率",f"M3T 近似等活跃 GPU 时间的 C0/C2 差分别 {delta(e['M3T-M1:C0']['combined']['unique'],100,2)} 与 {delta(e['M3T-M1:C2']['combined']['unique'],100,2)} pp。固定 token 曝光、辅助标签和 GPU·h 分开。"),
        ("是否需 SLICES 专用机制","若目标是论文独立算法，需要独立机制和可证伪的新对照。"),
        ("标准 MTP 能否独立创新","A 级领域适配。B/C 均无本轮机制和实验支持。"),
        ("是否转向 Mamba-2","STOP 后优先进行短序列因果缓存与 H20 内核门。当前阶段仅有备选设计。"),
        ("是否已获得第二点","目前没有。即使出现强端点证据，标准 K=2 仍是已有方法迁移。"),
    ]
    reasons="\n".join("- "+line for line in gate["stops"]) or "无预注册明确 STOP 项。"
    md("decision",f"""
# P46 最终判定｜{gate['status']}

【由数据推断】按预注册判定，算法原创等级为 A。

{reasons}

{table(["预注册放行项","结果"],[(k,"PASS" if v else "未过") for k,v in gate['required'].items()])}

{table(["最终问题","证据与范围"],questions)}

[主要生成表](P46_generation_results.md) · [近邻与记忆](P46_novelty_and_memorization_analysis.md) · [备选方案](P46_backup_architecture_plan.md) · [原创性依据](P46_novelty_audit.md)。
""")
    (HERE/"README.md").write_text(f"""# P46｜K=2 MTP 三训练 Seed 独立复核

**{gate['status']}。原创性 A 级。** 主矩阵 12,000 请求，活跃训练时钟对照 3,000 请求，单独计时 2,400 请求。实际单卡总用量 {gpu['total_s']/3600:.5f} GPU·h。C0/C2 分开处理。三次冻结 M0 是采样区块。

- [最终判定与 16 问](reports/P46_decision.md)
- [实验摘要 CSV](reports/P46_experiment_summary.csv) · [逐 Seed 生成结果](reports/P46_generation_results.md) · [冻结分析](reports/P46_preregistered_analysis.md)
- [训练日志汇总](reports/P46_training_results.md) · [统一验证 NLL](reports/P46_validation_nll.md) · [GPU 预算](reports/P46_compute_budget.md)
- [几何多样性](reports/P46_diversity_analysis.md) · [三视图近邻与训练记忆](reports/P46_novelty_and_memorization_analysis.md) · [重复计时](reports/P46_throughput_analysis.md)
- [历史身份](reports/P46_historical_audit.md) · [原创边界](reports/P46_novelty_audit.md) · [备选架构](reports/P46_backup_architecture_plan.md)
- [完整逐样本和模型档案](runs/) · [最终 SHA256 清单](SHA256SUMS)
""")
    print(gate["status"],gate["stops"],flush=True)


def main():
    stats=data(DATA/"generation_statistics.json")
    gpu=audit_and_training()
    generation(stats)
    novelty()
    decision(stats,gpu)


if __name__=="__main__":
    main()
