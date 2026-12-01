"""Assemble P78 reports from a sealed development selection and independent receipts."""
import csv
from pathlib import Path
from statistics import median

from common78 import CORE,METHOD,OLD,OUT,P77,read,dump

R=OUT/"reports"
HISTORY=read(P77/"analysis/checkpoint_metrics.json")
SELECTION=read(OUT/"manifests/P78_checkpoint_selection.json")["selected"]
COST=read(OUT/"manifests/historical_training_cost.json")
ARMS=read(OUT/"manifests/test_arms.json")
TEST=read(OUT/"test/analysis/metrics.json")
DELTA=read(OUT/"test/analysis/pairwise_bootstrap.json")
OPTIONS=read(OUT/"configs/execution_lock.json")
DISPATCH=read(OUT/"configs/test_dispatch.json")
GPU=read(OUT/"logs/gpu_budget.json")
N=DISPATCH["n"]


def write(name,values):
    (R/f"P78_{name}.md").write_text("\n".join(values)+"\n")


def table(headers,rows):
    return ["","| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
            *["| "+" | ".join(map(str,r))+" |" for r in rows],""]


def f(x,n=2):
    return "—" if x is None else f"{x:.{n}f}"


def irange(v):
    return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


def ci(q):
    return f"{q['delta_pp']:+.2f} {irange(q['centered95'])}"


def row_method(x):
    return TEST[ARMS[x]["case"]]


def cost(x):
    v=ARMS[x]
    return COST[f"{v['selected_method_arm']}s{v['step']:04}"]


def outcomes(method,measure="ALIGNN"):
    return row_method(method)["metrics"][measure]


def as_pct(x):
    return f(x)+"%"


def hit_on_valid(row,measure):
    v=row["metrics"][measure]
    return v["hits"]*row["n"]/v["valid"] if v["valid"] else None


def baseline_history(a,s=2000):
    return HISTORY[f"{a}s{s:04}"]


def snap(a,b,field):
    return DELTA[f"{a} - {b}"][field]


def write_gen():
    x=["# P78 独立生成结果","",
       f"主目标 −1.00 ± 0.35 eV/atom。{N} 条新请求/逻辑臂，{N//20} 个独立请求批。六个主臂配对，"
       f"一组训练权重种子要求统计区间仅限该训练 Seed。实际物理生成 {len(TEST)*N} 条，含另列的探索性历史或同步对照。失败进入分母。"
       "同权重和温度若产生别名，所有指标继承对应同一物理组。",
       "",
       "主联合产出采用冻结 ALIGNN，辅助用 P0。命中是代理结果。严格/扩展新颖性分别相对于 1,903/23,583 个已审计参考。"]
    rows=[]
    for k,v in ARMS.items():
        r=row_method(k);a=outcomes(k);b=outcomes(k,"P0")
        rows.append([k,v["scope"],v["step"],r["reasonable"],N-r["reasonable"],as_pct(a["unique"]),as_pct(a["novel"]),
                     as_pct(a["expanded_novel"]),as_pct(a["joint"]),as_pct(b["joint"]),
                     as_pct(r["exposure"]["train"]),as_pct(r["duplicate_pp"])])
    x+=table(["逻辑臂","用途","步","合理数","失败","合理唯一","严格库外","扩展库外",
              "ALIGNN 联合","P0 联合","微调训练集命中","重复/全请求"],rows)
    x+=table(["臂","ALIGNN 有效命中","P0 有效命中","ALIGNN MAE","P0 MAE","有效评分 A/P0",
              "几何均距","E2/E3 个数","解码秒","重构服务秒","匹配墙秒"],
             [[k,f(hit_on_valid(row_method(k),"ALIGNN"))+"%",f(hit_on_valid(row_method(k),"P0"))+"%",
               f(outcomes(k)["mae"],4),f(outcomes(k,"P0")["mae"],4),
               f"{outcomes(k)['valid']}/{outcomes(k,'P0')['valid']}",f(row_method(k)["diag"]["geometry_mean"],4),
               f'{row_method(k)["diag"]["e2_unique"]}/{row_method(k)["diag"]["e3_unique"]}',
               f(row_method(k)["generate_s"]),f(row_method(k)["cpu_worker_s"]),f(row_method(k)["match_wall_s"])]
              for k in ARMS])
    x+=["## 配对 Bootstrap","",
        "主要比较前三项，全部 4,000 次在同一成组权重下重建各臂结构代表。原始和中心化区间均展示。少数重复重抽组会影响集合型比例的中心。区间不含训练 Seed 变化或评价器误差。"]
    compare=[]
    for name,r in DELTA.items():
        q,p=r["ALIGNN"]["joint"],r["P0"]["joint"]
        v=r["ALIGNN"]["novel"]
        compare.append([name,ci(q),irange(q["raw95"]),f(q["relative_pct"]),ci(p),irange(p["raw95"]),ci(v),irange(v["raw95"])])
    x+=table(["比较","ALIGNN Δ [中心化 95% CI]","ALIGNN 原始 CI","ALIGNN 相对 %","P0 Δ [中心化 95% CI]",
              "P0 原始 CI","严格库外 Δ [中心化 95% CI]","严格库外原始 CI"],compare)
    x+=["[原始重抽结果](../test/analysis/pairwise_bootstrap.json) · [逐请求结构匹配和代理](../test/analysis/) · [请求域](../manifests/test_requests.json)"]
    write("independent_generation_results",x)


def report_cost():
    x=["# 训练学习效率","",
       "历史训练成本从实际留存日志恢复，按保存步累计活跃 CUDA event 时钟及截至保存步观察回执的持卡墙钟分别计量。前者含训练前后向、梯度、优化器和该段 GPU 争用。后者含冷启动、验证和存档。A2 的原有进程交接边界只能分配上端，较晚步数还包含 87 次已记录的重复尝试。完整训练的峰值 allocator 内存和分时检查的 NVML 最大观测量分开列，早期真实峰值未记录。",
       "",
       "每步的完整主干前向由历史源码复算。BSP/打乱各两条主干路径及一次联合 backward，K2 一次主干与一个额外预测块及一次联合 backward。表中是永久更新轨迹的主训练步计数。配套验证与梯度探针含在持卡时间，重试不增加最终有效曝光。"]
    rows=[]
    for k in CORE:
        q=cost(k)
        rows.append([k,q["step"],q["exposures"],q["generation_tokens"],q["auxiliary_examples"],
                     q["auxiliary_labels"],f'{q["training_backbone_forward"]}/{q["training_extra_block_forward"]}/{q["training_backward_calls"]}',
                     f(q["synchronized_event_s"],3),f(q["synchronized_update_wall_s"],3),
                     f(q["held_to_save_s"]/3600,5),q["rerun_completed_updates"],
                     f(q["max_observed_process_resident_mib"],0),
                     f(q["full_arm_peak_reserved_bytes"]/(2**30),3) if q["step"]>0 else "—",
                     as_pct(outcomes(k)["joint"])])
    x+=table(["方法","步","生成曝光","生成标签","辅助样本","辅助标签","主干/额外块/反传",
              "活跃 event 秒","更新墙秒","截至保存 GPU·h","重复尝试","观测常驻 MiB","全臂峰值预留 GiB","新 ALIGNN 联合"],rows)
    bsp,k2=cost("BSP"),cost("K2")
    def ratio(k):
        return bsp[k]/k2[k] if k2[k] else None
    x += ["实际选定 BSP/K2 活跃训练时间比分别见下表。BSP 与 K2 的保存点若不满足统计非劣效，成本比不代表固定性能效率。两卡共享负载使时间比作为该次记录。",
          ""]
    x+=table(["费用定义","BSP","K2","BSP / K2"],
             [[k,f(bsp[v],3),f(k2[v],3),f(ratio(v),4)] for k,v in (
              ("累计活跃 CUDA 秒","synchronized_event_s"),
              ("保存观察持卡秒（A2含交接）","held_to_save_s"),
              ("有效生成样本曝光","exposures"),("生成目标 Token","generation_tokens"))])
    h0=COST["A3s0500"];h1=COST["A2s1000"]
    x+=["历史 P77 的 BSP500 与 K21000 是回溯配对。"
         f"当时活跃训练时间 {h0['synchronized_event_s']:.3f}/{h1['synchronized_event_s']:.3f} 秒，"
         f"时间比 {h0['synchronized_event_s']/h1['synchronized_event_s']:.4f}，生成曝光 {h0['exposures']}/{h1['exposures']}，"
         "不能用这两个历史性能点替代新选择的模型。真实点之间没有作速度或产出插值。",
         "",
         "## 部署成本"]
    x+=table(["方法","解码秒/请求","合理唯一/1,000 请求","严格库外/1,000","ALIGNN 联合/1,000","P0 联合/1,000"],
             [[k,f(row_method(k)["generate_s"]/N,4),f(10*outcomes(k)["unique"],1),f(10*outcomes(k)["novel"],1),
               f(10*outcomes(k)["joint"],1),f(10*outcomes(k,"P0")["joint"],1)] for k in CORE])
    x+=["## 选步与正式生成的额外成本"]
    for phase in ("dev","test"):
        wall=sum(v["wall_s"] for v in GPU if v["work"][1]==phase)
        cpu=read(OUT/phase/"reconstruction/formal_receipt.json")
        align=read(OUT/phase/"evaluators/receipt_78.json")
        x.append(f"- {phase} 持卡 {wall/3600:.4f} GPU·h，重构 {cpu['n']} 条，阶段 CPU 流水墙钟 {cpu['wall_s']:.1f} 秒，ALIGNN {align['count']} 条、墙钟 {align['wall_s']:.1f} 秒。两个墙钟包含等待上游，存在时间重叠。")
    if (OUT/"logs/test_resume_receipt.json").exists():
        recovery=read(OUT/"logs/test_resume_receipt.json")
        prior=read(OUT/"logs/test_reconstruction_at_interruption.json")
        x.append(f"- 一次会话中断后，复用 {recovery['sample_records_already_complete']} 条已保存解码。测试 CPU 表中墙钟是完成段。中断前重构最后一张收据为 {prior['n']} 条和 {prior['wall_s']:.1f} 秒，前段预测没有完整墙钟收据。持卡包括两段全部开销。")
    x+=["",
         "[历史逐步资源与权重](../manifests/historical_training_cost.json) · [本次实际账本](../logs/resource_ledger.csv) · [成本和权衡图](../figures/P78_tradeoff.pdf)"]
    write("training_efficiency",x)


def nondominated(row):
    def beats(u,v):
        fit=u[0]>=v[0] and u[1]>=v[1] and u[2]<=v[2]
        return fit and u!=v
    return [k for k,q in row.items() if not any(beats(v,q) for j,v in row.items() if j!=k)]


def pareto():
    points={}
    for k in CORE:
        z=outcomes(k)
        points[k]=[z["novel"],z["joint"],cost(k)["synchronized_event_s"]]
    frontier=nondominated(points)
    x=["# 性能权衡与训练集回现","",
       "横坐标为严格库外合理唯一，纵坐标为 ALIGNN 联合产出。第三个优化维度为历史活跃训练秒，越少越好。"
       "独立测试的点估计前沿包括 "+ "、".join(frontier)+"。图和机读清单对历史 P77 回溯与 P78 新请求分别计算前沿，"
       "点估计不把未检验区间变为已证优势。"]
    entries=[]
    for a,name in METHOD.items():
        h=baseline_history(a)
        r=row_method(name)
        entries.append([name,ARMS[name]["step"],f(h["exposure"]["train"]),f(r["exposure"]["train"]),
                 f(100*h["metrics"]["ALIGNN"]["funnel"]["n"]),f(100*r["metrics"]["ALIGNN"]["funnel"]["n"]),
                  f(h["duplicate_pp"]),f(r["duplicate_pp"]),
                  f(h["metrics"]["ALIGNN"]["novel"]),f(r["metrics"]["ALIGNN"]["novel"])])
    x+=table(["方法","选步","历史末步训练匹配 %","新早停匹配 %","历史末步库外/唯一 %","新库外/唯一 %",
              "末步重复 %","早停重复 %","末步严格库外 %","早停严格库外 %"],entries)
    x+=["P77 末步与 P78 早停使用不同随机请求，以上是分面描述。匹配率的减少与缓解后期集中一致。"
         "具体因果仍可能由训练步数、组成、序列分布和模型目标共同决定。",
         "",
         "[Pareto 与成本轨迹](../figures/P78_tradeoff.pdf) · [冻结 P77 漏斗](../../P77_finetuning_capability_retention/reports/P77_degradation_decomposition.md)"]
    write("pareto_and_retention_analysis",x)
    dump(OUT/"test/analysis/pareto.json",dict(points=points,panel="independent_test_only",frontier=frontier))
    return frontier


def budget():
    assert all(x["status"] is not None for x in GPU)
    total=sum(x["wall_s"] for x in GPU)
    assert total<=3600
    p=OUT/"logs/resource_ledger.csv"
    with p.open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(("type","host","physical_gpu","uuid","work","wall_s","gpu_h","code"))
        for x in GPU:
            w.writerow(("GPU",x["host"],x["card"],x["uuid"]," ".join(x["work"]),x["wall_s"],x["wall_s"]/3600,x["status"]))
        for k in ("dev","test"):
            for label,p in (("reconstruction","reconstruction/formal_receipt.json"),("ALIGNN","evaluators/receipt_78.json"),
                            ("stats summary","analysis/cpu_receipt.json")):
                r=read(OUT/k/p)
                wall=r.get("wall_s",r.get("summarize_s"))
                w.writerow(("CPU","compute-2","","",f"{k} {label}",wall,0,0))
    return total/3600


def decision(frontier,consumption):
    q0=snap("BSP","Frozen","ALIGNN")["joint"]
    p0=snap("BSP","Frozen","P0")["joint"]
    v0=snap("BSP","Frozen","ALIGNN")["novel"]
    qk=snap("BSP","K2","ALIGNN")["joint"]
    pk=snap("BSP","K2","P0")["joint"]
    vk=snap("BSP","K2","ALIGNN")["novel"]
    qs=snap("BSP","BSP-Shuffled","ALIGNN")["joint"]
    ts=ARMS["BSP"]["step"]
    if ts==ARMS["BSP-Shuffled"]["step"]:
        mechanism_pair="BSP-Shuffled"
    elif "Matched-Shuffled" in ARMS:
        assert ARMS["Matched-Shuffled"]["step"]==ts
        mechanism_pair="Matched-Shuffled"
    else:
        mechanism_pair=None
    mech=snap("BSP",mechanism_pair,"ALIGNN")["joint"] if mechanism_pair else None
    support=ts>0 and mech is not None and mech["centered95"][0]>0
    main_ok=ts>0 and q0["delta_pp"]>=OPTIONS["joint_min_pp"] and q0["centered95"][0]>0
    proxy_ok=p0["centered95"][1]>=0
    guard=v0["delta_pp"]>=-OPTIONS["strict_dev_guard_pp"]
    margin=OPTIONS["noninferiority_pp"]
    ni={s:r["centered95"][0]>-margin for s,r in (("ALIGNN",qk),("P0",pk),("Strict",vk))}
    strong_loss=qk["centered95"][1]<-margin
    clear_label_loss=(mech if mech else qs)["centered95"][1]<0
    b,k=cost("BSP"),cost("K2")
    event_ratio=b["synchronized_event_s"]/k["synchronized_event_s"] if k["synchronized_event_s"] else None
    held_ratio=b["held_to_save_s"]/k["held_to_save_s"] if k["held_to_save_s"] else None
    cheap=bool(ts>0 and event_ratio is not None and held_ratio is not None and
               max(event_ratio,held_ratio)<=1-OPTIONS["training_cost_min_relative"])
    efficient=all(ni.values()) and cheap and support
    beatsk=qk["centered95"][0]>0 and pk["centered95"][1]>=0
    full=main_ok and proxy_ok and guard and support and (beatsk or efficient)
    tough=v0["delta_pp"]<=-margin and v0["centered95"][1]<0
    pcf=main_ok and proxy_ok and tough and not full
    if not main_ok or not ts or strong_loss or clear_label_loss:
        status="STOP"
        bsp="STOP-BSP"
        next_step="归档当前 BSP 生成路线，保留已验证的 K=2 MTP 为强对照"
        pcf=False
    elif full or (efficient and proxy_ok and guard):
        status="GO"
        bsp="GO-EFFICIENCY" if efficient else "GO-BSP"
        next_step=("低频结构—属性辅助监督的等实测成本对照" if efficient else "普通 BSP 早停的独立训练 Seed 复验")
        pcf=False
    else:
        status="CONDITIONAL GO"
        bsp="CONDITIONAL GO"
        next_step=("一次标准冻结教师 KL 保持微调的最小验证" if pcf else "一次新训练 Seed 的普通早停复核")
    pcf_status="有条件申请一个成熟基线的验证" if pcf else "STOP-PCF（当前不放行）"
    gates=dict(main_replicated=main_ok,p0_not_negative=proxy_ok,strict_point_guard=guard,
               homogeneous_label_contrast=support,clear_label_loss=clear_label_loss,clear_strong_comparator_loss=strong_loss,
               noninferiority=ni,training_time_both_costs_lower_20pct=cheap,
               go_bsp=full,go_efficiency=efficient,pcf_scope=pcf)
    output=dict(status=status,bsp=bsp,pcf=pcf_status,recommendation=next_step,gates=gates,step=ts,
                selected_steps={n:ARMS[n]["step"] for n in SELECTION},new_main_requests=6*N,
                actual_dev_requests=17*OPTIONS["n_dev"],actual_test_requests=len(TEST)*N,
                event_cost_ratio=event_ratio,holding_cost_ratio=held_ratio,gpu_hours=consumption,
                same_step_mechanism_pair=mechanism_pair)
    dump(OUT/"test/analysis/decision.json",output)

    head=["# P78 下一阶段算法建议","",f"**{next_step}。**","",
         f"主联合相对冻结 {ci(q0)} pp，相对 K=2 {ci(qk)} pp。P0 对冻结为 {ci(p0)} pp。"
         f"严格库外相对冻结 {ci(v0)} pp。两种成本口径比和非劣效支撑同时用于效率判断。"]
    head+=table(["方向","独立收益证据","判断"],[
        ["BSP 原监督","新面板主效应与等步打乱对照",bsp],
        ["数据高效学习","历史曝光与同步耗时分开，实际非劣效必须通过","有实用效率证据" if efficient else "未放行"],
        ["普通早停","同一开发规则选步，新测试全部端点","保留成熟基线和当前权衡"],
        ["PCF","主收益和严格库外仍有明确权衡时可证伪",pcf_status],
        ["自适应能力保持","需先有固定保持算法的增量证据","未放行"],
    ])
    if pcf:
        head+=["下一阶段若获授权，唯一训练方向是标准冻结教师 KL 正则。"
               "沿同一启动权重、旧 C2 和开发护栏，对比普通早停 BSP 与 BSP 加固定 teacher-to-student KL，"
               "另保留相同曝光的 K=2 及冻结对照。训练阶段的保持压力用固定原始前缀定义。"
               "训练保留普通早停和匹配训练秒两条记录。必须在新请求上同时守住严格库外和主联合，"
               "保全两种代理、同等步数和算力的反例。这个损失是成熟基线，独立算法贡献仍有待有针对性的增量。"
               "P36/P37 用 C2 教师模仿合法性；本建议针对预训练条件概率分布漂移，"
               "历史 P64 并未实训这种目标。"]
    elif status=="STOP":
        head+=["当前只推荐归档，不推荐新的训练方向。把选择流程与复验失败记录写入论文的边界。"
               "具有竞争力的历史单点仍是回溯证据。"]
    else:
        head+=["下一阶段只验证上述一个方向，用独立请求与同时间强对照。预先冻结主要联合和库外护栏。"
               "单 Seed 的训练权重不足以把成熟早停升级为独立算法贡献。"]
    head+=["","[完整门禁](../test/analysis/decision.json) · [配对结果](P78_independent_generation_results.md)"]
    write("next_algorithm_recommendation",head)

    allr=["# P78 最终裁决","",f"**{status}。{bsp}。{pcf_status}。**","",
          f"开发实际 {17*OPTIONS['n_dev']} 请求，正式六臂 {6*N} 请求，另有等步机制匹配时另计，"
          f"实际新测试 {len(TEST)*N} 请求。合计 {consumption:.4f} GPU·h。本轮只使用已存权重。"]
    allr+=table(["方法","开发选步","开发 ALIGNN 联合 %","开发严格库外 %","独立 ALIGNN 联合 %","独立 P0 联合 %"],
              [[name,r["step"],f(r["joint_pp"]),f(r["novelty_pp"]),f(outcomes(name)["joint"]),f(outcomes(name,"P0")["joint"])]
               for name,r in SELECTION.items()])
    allr+=[f"新请求相对冻结的 BSP 联合差为 ALIGNN {ci(q0)} pp、P0 {ci(p0)} pp，严格库外 {ci(v0)} pp。"
          f"相对早停 K=2 为 ALIGNN {ci(qk)} pp、P0 {ci(pk)} pp。"
          "CI 为请求组中心化 95% 区间，原始区间见结果。",
          "",
          "## 逐问题回答"]
    attr=(
        f"同训练步 Shuffled 对照 {ci(mech)} pp。"+("存在该次权重的条件性支持。" if support else "区间未建立真实监督对生成的独立收益。")
        if mech else "未做同训练步打乱对照。早停打乱差异混合了训练步数与监督。")
    memory=f"BSP 历史末步匹配 {baseline_history('A3')['exposure']['train']:.2f}%，独立早停面板 {row_method('BSP')['exposure']['train']:.2f}%。不同请求，描述性。"
    notes=[
        "上表列出四个已封存选择和新测试结果。",
        ("独立开发同样选中 BSP500，历史最佳点获得一次独立选择。独立生成是否保持由后续条目决定。"
         if ts==500 else "开发未选 BSP500，说明历史排序未直接迁移。补充候选独立列出。"),
        "主复制门通过。" if main_ok else "主复制门未通过。",
        f"BSP 对冻结的主增量 {ci(q0)} pp。严格库外差 {ci(v0)} pp，权衡按同一面板比较。",
        f"BSP 对早停 MLE 的 ALIGNN 差 {ci(snap('BSP','MLE','ALIGNN')['joint'])} pp。",
        f"BSP 对早停 K=2 的 ALIGNN/P0 差 {ci(qk)} / {ci(pk)} pp。",
        f"相对选步 Shuffled 的 ALIGNN 差 {ci(qs)} pp。",
        attr,
        f"非劣效下界 −2 pp。ALIGNN {ni['ALIGNN']}、P0 {ni['P0']}、严格库外 {ni['Strict']}。区间同点数分别列出。",
        f"活跃时间 BSP/K=2 比 {f(event_ratio,4)}，历史持卡保存观察比 {f(held_ratio,4)}。共享负载与交接会影响比值。",
        f"真实分析中 BSP/K=2 的有效生成曝光为 {b['exposures']}/{k['exposures']}。联合及结构非劣效和监督证据同时制约数据效率判定。",
        memory,
        "普通早停对应较少的后期结构回现。跨面板比较无法确定消除了全部退化。",
        f"严格库外护栏通过 {guard}。BSP 相对冻结的结构、训练成本与两个联合终点分开报告。",
        pcf_status+"。保持机制尚无新训练证据。",
        "当前证据只到单训练 Seed 的独立请求。第二创新点证据仍不足。",
        "如果预训练分布保持下一次能在相同算力下同时改善两端，才有独立研究价值。当前仅根据预设门决定是否申请。",
        next_step+"。本轮训练成本仅从历史账本重建。",
    ]
    allr+=table(["编号","结论"],list(enumerate(notes,1)))
    allr+=["P78 的早停性能前沿依点估计计算，成员为 "+ "、".join(frontier)+"。单训练 Seed 和代理窗口是全部结论的范围。",
           "",
           "[成本账本](../logs/resource_ledger.csv) · [原始 Bootstrap](../test/analysis/pairwise_bootstrap.json) · [下一步](P78_next_algorithm_recommendation.md)"]
    write("final_decision",allr)
    print(output,flush=True)


def export():
    with (R/"P78_experiment_summary.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(("partition","arm","scope","step","n","reasonable","unique_pp","strict_novel_pp","expanded_novel_pp",
            "alignn_joint_pp","p0_joint_pp","train_match_pp","duplicate_pp","alignn_mae","p0_mae","generation_s","reconstruction_cpu_s",
            "matching_cpu_s","active_train_s","holding_to_checkpoint_s","training_exposures"))
        for name,v in ARMS.items():
            r=row_method(name); a=outcomes(name); p=outcomes(name,"P0"); h=cost(name)
            w.writerow(("independent",name,v["scope"],v["step"],r["n"],r["reasonable"],a["unique"],a["novel"],a["expanded_novel"],
                        a["joint"],p["joint"],r["exposure"]["train"],r["duplicate_pp"],a["mae"],p["mae"],r["generate_s"],
                        r["cpu_worker_s"],r["match_wall_s"],h["synchronized_event_s"],h["held_to_save_s"],h["exposures"]))


def main():
    assert all(x in ARMS for x in CORE) and N>=100
    all_rows={q["case"] for q in ARMS.values()}
    assert all_rows==set(TEST)
    write_gen()
    h=budget()
    report_cost()
    f=pareto()
    decision(f,h)
    export()

if __name__=="__main__":
    main()
