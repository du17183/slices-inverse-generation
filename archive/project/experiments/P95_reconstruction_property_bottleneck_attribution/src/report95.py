"""Publish the CPU replay, reconstruction and property attribution."""
from collections import Counter
from statistics import mean
import re

from common95 import *
from analyse95 import FLAGS,NAMES,PAIRS

HIST=read(HOME/"manifests/history_rows.json")
D=read(HOME/"manifests/analysis_results.json")
W=read(HOME/"manifests/replay_completed.json")
P94=read(P[94]/"manifests/aggregation.json")
P92REL="../../"+P[92].name
P93REL="../../"+P[93].name
P94REL="../../"+P[94].name
P74REL="../../"+P[74].name
P75REL="../../"+P[75].name
P82REL="../../"+P[82].name
P76REL="../../"+P["76R"].name
BACKEND="../../../repositories/SLICES-v4.0.2/src/slices"


def fmt(v,d=2):
    return NA if v is None else f"{v:.{d}f}"


def pct(x,y):
    return fmt(100*x/y) if y else NA


def change(x,d=2):
    return f"{x:+.{d}f}"


def ci(xs):
    return "["+", ".join(change(x) for x in xs)+"]"


def T(headers,rows):
    return "\n".join("| "+" | ".join(str(x).replace("|","/") for x in row)+" |" for row in [headers,["---"]*len(headers),*rows])


def md(name,*parts):
    (HOME/"reports"/f"P95_{name}.md").write_text("\n\n".join(p.strip() for p in parts if p)+"\n")


def hs(ed=93,arm=None):
    return [r for r in HIST if r["edition"]==ed and (arm is None or r["arm"]==arm)]


def arm_stats(a):
    keys=[v for key,v in D["cells"].items() if key.startswith("93/") and key.endswith("/"+a)]
    out=Counter()
    for v in keys:
        out.update({k:q for k,q in v.items() if isinstance(q,int)})
    return out


def funnel_table():
    rows=[]
    for a in ARMS:
        rs=[q for q in D["funnel"] if q["edition"]==93 and q["strata"]=="overall" and q["arm"]==a]
        s=lambda phase:sum(q["observed_pass"] for q in rs if q["phase"]==phase)
        rows.append((a,s("native"),"≥"+str(s("compatible_matrix")),"≥"+str(s("initialized_geometry")),
                    s("final_cif"),s("unique")))
    return T(("模型","原生图通过","相容矩阵已证","几何初值已证","最终 CIF","合理唯一"),rows)


def error_rows():
    subgroup={a:hs(arm=a) for a in ARMS}
    arr=[]
    def ct(f):return [sum(f(z) for z in subgroup[a]) for a in ARMS]
    funcs=[
        ("P74 尺寸错误",lambda r:r["failure_attribution"]=="P74_ARC_RHS_MISMATCH","旧矩阵构造合同"),
        ("断连商图且相对平移欠定",lambda r:r["native"] and r.get("quotient_components",0)>1,"欠定的图输入域，与异常栏可重叠"),
        ("缺 lattice_basis 后 NoneType",lambda r:"in get_metric_tensor" in (r["traceback"] or "") and "NoneType" in (r["reconstruct_error"] or ""),"缺返回值保护，秩和搜索路径分开"),
        ("GFN-FF 目标域日志 / None",lambda r:"line 1816" in (r["traceback"] or "") and "math domain error" in (r["error_log_tail"] or ""),"已见域错误签名，缺旧实际槽阵列"),
        ("初值 Cholesky 非正定",lambda r:r["failure_attribution"]=="LINEAR_ALGEBRA","数值实现/初值，浮点根因未定位"),
        ("优化晶胞塌缩（日志）",lambda r:r["failure_attribution"]=="OPTIMIZATION_CELL_COLLAPSE","优化失败，P93 无已证"),
        ("写出后几何拒绝",lambda r:r["failure_attribution"]=="GEOMETRY_REJECTED","原规则拒绝"),
        ("看门狗超时",lambda r:r["status"]=="WATCHDOG_TIMEOUT","中间阶段未知"),
    ]
    for a,func,note in funcs:arr.append((a,*ct(func),note))
    return T(("失败/状态",*ARMS,"证据定位"),arr)


def structural_summary():
    ix={a:{k:arm_stats(a)[k] for k in ("unique","novel","full")} for a in ARMS}
    geo={a:[c["graph"] for c in P94["pipeline"] if c["edition"]==93 and c["arm"]==a] for a in ARMS}
    return T(("指标",*ARMS),[
       (name,*(pct(ix[a][k],1500) for a in ARMS)) for name,k in (
           ("合理唯一率 %","unique"),("共同库外合理唯一率 %","novel"),("CIF 成功率 %","full"))]+
       [(name,*(fmt(mean(r[k] for r in geo[a]),4 if k=="geometry_mean" else 2) for a in ARMS)) for name,k in
           (("E2类/Seed","e2_unique"),("E3类/Seed","e3_unique"),("几何描述符距离","geometry_mean"))]+
       [("合理端点中 ≥9 CIF原子 %",*(pct(sum(r["reasonable"] and r["cif_natoms"]>=9 for r in hs(arm=a)),
                                          arm_stats(a)["reasonable"]) for a in ARMS))])


def total_props(a,p):
    return [q for q in D["property"] if q["edition"]==93 and q["arm"]==a and q["proxy"]==p]


def property_table():
    def row(a):
        x,y=(total_props(a,p) for p in ("ALIGNN","P0"))
        n=sum(z["novel"] for z in x)
        xa=sum(z["novel_hit"] for z in x)
        yp=sum(z["novel_hit"] for z in y)
        paired=[r for r in D["disagreement"] if r["edition"]==93 and r["arm"]==a and r["subset"]=="novel" and r["pair"] is None]
        return (a,n,pct(xa,n),pct(yp,n),pct(sum(z["both"] for z in paired),n),pct(xa,1500),pct(yp,1500))
    return T(("模型","库外合理唯一数","ALIGNN条件命中%","P0条件命中%","双代理类命中%","ALIGNN联合%","P0联合%"),
             [row(a) for a in ARMS])


def replay_summary():
    out=[]
    for a in ("PRA_ONLY","BASE_ONLY","BOTH_PASS","BOTH_FAIL"):
        all_=[r for r in W["per_input"] if r["pair"].rsplit("_",1)[0]==a]
        rebuilt=[r for r in W["results"] if r["pair"].rsplit("_",1)[0]==a]
        out.append((a,len(all_),sum(r["original_full"] for r in all_),
                    sum(r["repeat_full"][0] for r in all_),sum(r["repeat_full"][1] for r in all_),
                    sum(r["child_status_pair"] for r in all_),
                    sum(r["repeat_CIF_sha_equal"] is True for r in all_),
                    sum(r["matrix"].get("FP32",{}).get("status")=="PASS" and r["matrix"].get("FP64",{}).get("status")=="PASS" for r in rebuilt if "matrix" in r),
                    NA))
    return T(("配对类型","SLICES","原CIF","重复1 CIF","重复2 CIF","状态一致","CIF SHA重复逐位","有同输入双精度证书复核次数","后端版本敏感"),out)


def choices():
    return T(("方向","定位证据","独立机制条件","计划资源","决策"),[
      ("Reconstruction-Aware Generation","冻结样本失败标签含 194 个可复现的旧矩阵错误","只有修复后跨后端/独立几何一致的失败可用作监督","本轮 0 GPU·h，后续训练未估定","HOLD"),
      ("Property-Conditioned Transformer","已有条件注入及 P82 干预正向；P93 仅固定目标","可观测因果瓶颈及独立评价链缺失","本轮 0 GPU·h，不申请","INCONCLUSIVE"),
      ("Structure-Property Joint Representation","PRA 沿用条件投影，完整融合 logits/Hidden 缺失","现有记录无法隔离联合表示收益","本轮 0 GPU·h，不申请","HOLD"),
      ("Backend Engineering","断连尺寸错误同签名，缺基返回值被后续使用","按分量求解与参数族合同，显式检查返回值；工程正确性","0 GPU·h，建议首次 48 历史输入×2，6 CPU worker","GO 只准备单独工程验证"),
      ("新结构化 Transformer 搜索","PRA 结构收益真实，后端混杂与真实属性未闭合","保留 C2/K2 统一工具，先隔离评价基线","0 GPU·h，未放行新队列","HOLD"),
    ])


def history():
    streams=[]
    for k,v in D["cells"].items():
        m=k.split("/")
        streams.append((*m,v["n"],v["native"],v["full"],v["reasonable"],v["unique"],v["novel"]))
    p93=next(q for q in P94["factorial"]["ALIGNN_joint"] if q=="PRA-K2−K2")
    p=rows(HOME/"reports/P95_evidence_provenance.csv")
    md("data_integrity_audit","# P95 证据链核验",
       "【已直接核查】P92 正式的七格 2,100 条和 P93 正式的十二格 6,000 条均可追溯。P94 封存文件逐键连回"
       "原请求带、原生成块、CPU 重构回执、冻结匹配与属性预测。历史条目按轮次/Seed/方法/Request ID 隔离。"
       "同 Seed 重复 Request ID 来自跨臂配对。独立 Sample ID 共 8,100 个。P93 指标逐格复算一致。",
       T(("轮次","Seed","方法","请求","原生图","CIF","合理","唯一","库外唯一"),streams),
       "【已直接核查】任务说明引用的 P93 **+3.93 pp，95% CI [−4.56,+12.43]** 对应 **PRA-K2−PRA-MLE**。"
       "**PRA-K2−K2** 的冻结主结果为 **+1.93 pp，Seed 95% CI [+1.65,+2.22]**。未改 P93/P94 历史判定。",
       f"【已直接核查】原始收据上绑定了模型权重 SHA、训练 Seed、生成批 Seed、重构 Seed、CIF 与配对身份。"
       f"本轮记录 {len(p):,} 个源路径，标明是直接重读、P94 边界认证或父清单。"
       "正式目录所有产物保持只读。仅 CPU 查询硬件，管理命令无法访问本沙箱驱动；CPU 不受影响。",
       "[统一请求索引](P95_unified_request_index.csv) · [证据与 SHA](P95_evidence_provenance.csv) · "
       f"[P94 完整性]({P94REL}/reports/P94_data_integrity_audit.md)")


def funnel():
    entries=[]
    for s in SEEDS:
        for a in ARMS:
            for d in D["funnel"]:
                if d["seed"]!=s or d["arm"]!=a or d["strata"]!="overall": continue
                entries.append((s,a,d["phase_label"],d["requests"],d["observed_pass"],d["observed_fail"],
                      d["unknown"],d["not_reached"],fmt(d["conditional_observed_pct"]),fmt(d["case_cpu_wall_median_s"])))
    md("generation_funnel_analysis","# P95 逐阶段漏斗",funnel_table(),
       "【已直接核查】生产代码先完成 GFN-FF 目标及矩阵初值、L-BFGS-B 几何优化、力场精修，再写最终 CIF。"
       "成功返回的 CIF 可证明达过矩阵、初值和优化路径。NO_REFINED_ENDPOINT 可确认前两种嵌入。历史没有每个失败样本的内部"
       "栈，所以表中的中间成功数为可核实下界。条件百分比只用明确 PASS/FAIL，NOT_REACHED 与 UNKNOWN 单列。"
       "终态返回和 BFGS 收敛分别统计，体积坍缩、几何不合理与超时分别保留。",
       T(("Seed","模型","阶段","N","已证成功","已证失败","未知","未进入","可观测条件%","重构墙钟中位秒"),entries),
       "[分节点、边数、分量、轴、秩与自环漏斗](P95_recomputed_funnel.csv) · [生产 CPU 入口](../../../scripts/evaluate.py:65)")


def failure():
    r=read(P[75]/"gfnff_patch/summary.json")
    t=[]
    for a in ARMS:
        f=arm_stats(a)
        t.append((a,f["native"],f["disconnected"],pct(f["disconnected"],f["native"]),f["lift_infinite"],
                  f["disconnected_full"],f["connected"],f["connected_full"],pct(f["connected_full"],f["connected"]),
                  f["failed_array_sizes"]))
    ex=[]
    for ed in (92,93):
        for kind in range(4):
            rr=[z for z in hs(ed) if z["failure_attribution"]=="P74_ARC_RHS_MISMATCH" and z["quotient_components"]==kind+1]
            if rr:
                ex.append((ed,kind+1,len(rr),min(z["nodes_exact"] for z in rr),max(z["nodes_exact"] for z in rr),
                           min(z["edges_exact"] for z in rr),max(z["edges_exact"] for z in rr),
                           str(dict(Counter(z["axis_count"] for z in rr))),rr[0]["id"],rr[0]["traceback_shapes"]))
    md("reconstruction_failure_attribution","# P95 重构失败根因",error_rows(),
       "【已直接核查】P92 的 **88** 个和 P93 的 **194** 个已记录数组尺寸异常全部来自原生弧矩阵乘法。"
       "逐个用冻结 Parser 归一边和连通分量验算，错误中的形状严格是 `(m,m) × (m+k−1,3)`。"
       "形状与 P74 独立恢复的 142 个病例是同一个函数签名。有限商图出现 k 个分量时，独立星行数只需 n−k。"
       "把多出来的右端行修齐只能求弧，跨分量位置仍有至少 `3(k−1)` 自由度。",
       T(("模型","原生接受","断连商图","断连占比%","提升有无限多分量的请求","断连CIF","连通商图","连通CIF","连通条件%","数组错误中不同SLICES"),t),
       T(("轮次","分量数","异常数","最小节点","最大节点","最小边","最大边","轴分布","例","原错误形状"),ex),
       "【已直接核查】相同电压轴覆盖不能保证三维周期。P93 还存在 **45** 条 lattice_basis 缺失后 NoneType 异常。"
       "其中 19 条池化环电压秩为 2，6 条秩 3 且提升指数 >1，20 条秩 3 且提升指数 1。最后一组的搜索失败根因未定位。"
       "P93 四条 GFN-FF 目标返回 None 同时有 math domain error 日志。P75 在另一批三个病例证明了零电压自环造成槽别名"
       "和负开方，两种精度均复现。P93 仅有历史堆栈及部分重放诊断，不能将四条全部自动归入同一个内部槽机制。"
       "零电压自环也出现于正常端点。P93 初值出错还有一条不正定 Cholesky。",
       "【已直接核查】P92 与 P93 记录的是相同 SLICES v4.0.2 源路径和槽形状合同，"
       "冻结入口以 econnn、strategy=4、精确去重、BFGS 默认 fmax=0.2、100 步，窗口 90 s。"
       "原 Worker 将 np.random 与 Python random 重置为采样批种子加候选下标。诊断当前源码 Git HEAD 为 "
       "`94ef8e079b69c37138159805e3c701b8df87a5d7`，版本和资产哈希见源清单。",
       "【当前无法识别】两轮全量依赖版本、OS 与 BLAS 逐节点冻结证据不足。历史原堆栈与当前入口一致，"
       "没有发现跨臂系统性版本切换。可留存相同声明合同，不能把单版本复跑解释为版本鲁棒性。",
       "[逐异常节点和证书](P95_reconstruction_error_catalog.csv) · "
       f"[P74 冻结报告]({P74REL}/reports/P74_final_decision.md) · [P75 守卫]({P75REL}/gfnff_patch/guarded_targets.py) · "
       f"[旧弧乘法]({BACKEND}/tobascco_net.py:968) · [旧阶段]({BACKEND}/core.py:1801)")


def replay():
    x=W["results"]
    z=W["per_input"]
    n_orig=sum(r["original_full"] for r in z)
    reproducible=sum(r["original_full"] and all(r["repeat_full"]) for r in z)
    b=sum(r["repeat_CIF_sha_equal"] is True for r in z)
    cmp=sum(r["repeat_E3"] is True for r in z)
    same=sum(r["child_status_pair"] for r in z)
    before=sum(r["status"]==[r["original_status"],r["original_status"]] for r in z)
    compat=[r["matrix"] for r in x if r.get("matrix",{}).get("same_shape_as_original") is True]
    wrong=[r["matrix"] for r in x if r.get("matrix",{}).get("same_shape_as_original") is False]
    num=lambda y,typ:max((r[typ]["relative_residual"] for r in y if r.get(typ,{}).get("status")=="PASS"),default=None)
    data=[(name,len(v),fmt(max((r["condition"] for r in v if r["condition"] is not None),default=None),3),
           NA if num(v,"FP32") is None else f'{num(v,"FP32"):.3g}',NA if num(v,"FP64") is None else f'{num(v,"FP64"):.3g}',
           NA if not any("max_abs_arc_difference" in r for r in v) else f'{max(r["max_abs_arc_difference"] for r in v if "max_abs_arc_difference" in r):.3g}')
          for name,v in (("原 RHS 已相容",compat),("独立诊断相容 RHS",wrong))]
    rows_=[]
    for t in z:
        rows_.append((t["pair"],t["side"],t["ed"],t["seed"],t["arm"],t["quotient_components"],t["original_status"],
                      "/".join(t["status"]),t["parser_same"],t["repeat_CIF_sha_equal"],t["repeat_E3"],t["history_E3"],
                      t["history_CIF_sha_equal"]))
    shape_repeats=sum(r["original_failure_type"]=="P74_ARC_RHS_MISMATCH" and r.get("matrix",{}).get("same_shape_as_original") is False
                      and r["status"]=="RECONSTRUCTION_FAIL" for r in x)
    p75=Counter(r.get("P75",{}).get("status","NOT_RUN") for r in x)
    stat=Counter(r["status"] for r in x)
    good_old=sum(all(r["history_E3"]) for r in z if r["original_full"] and all(r["repeat_full"]))
    return ["# P95 同一 SLICES 的 CPU 配对回放",
      f"【已直接核查】运行前封存 24 个配对、48 条独立历史 SLICES。执行两轮共 **{len(x)} 次** CPU 回放。"
      f"原历史有 {n_orig} 个 CIF，**{reproducible}/{n_orig}** 输入两轮均恢复 CIF。"
      f"两轮终态状态一致 {same}/{len(z)}，同时与原正式状态一致 {before}/{len(z)}。"
      f"两轮 CIF 逐位同 SHA {b} 个，双向 E3 同结构 {cmp} 个。两轮均与历史 E3 匹配 {good_old} 个。"
      "这里的匹配只检验冻结几何容差，单版本重复不能证明跨主机逐位确定性。",
      replay_summary(),
      f"【已直接核查】回放中原尺寸错误且复现不相容数组的记录 **{shape_repeats}**。P75 的状态计数为 `{dict(p75)}`，"
      "对无外部几何锚的断连图保留参数族，无唯一 CIF。每个采样输入保存 Parser SHA、原生接受、矩阵、阶段、L-BFGS-B、"
      "最终 CIF、精修结果和 CPU 时间。没有改写归档端点。",
      T(("矩阵组","重复数","最大 κ2","最大 FP32 相对残差","最大 FP64 相对残差","FP32/FP64 弧最大差"),data),
      "【当前无法识别】相容系统的双精度计算只验证弧，不能消除 RHS 行数错误。未把 GFN-FF、精修及几何阈值改用另一精度。"
      "没有第二版同一完整后端的因果对照，也没有改变初始化 RNG。数学上欠定与精度检验分开。",
      f"【已直接核查】持久化 CPU 日志记录 6 个单线程 worker，持久批墙钟 {W['wall_s']:.1f}s（包括本次启动，先前已完成的冷启动收据复用），"
      f"函数 CPU 时间合计 {W['cpu_seconds']:.1f}s，状态 {dict(stat)}。一次冷启动批被中止后继续，已保留日志。"
      "正式复核禁用终态 OAM-L 形成能预测，只调用原 OAM-S 改变几何。它保持计算路径到最终几何，终态评价器异常不在本合同内。",
      T(("组","侧","历史轮次","Seed","方法","分量","原状态","两次状态","Parser相同","两次SHA","两次E3","与历史E3","与历史SHA"),rows_),
      "[输入冻结](../manifests/replay_roster.json) · [重复收据](P95_reconstruction_replay_results.csv) · "
      "[为何移除终态单点](../manifests/replay_energy_boundary.md)"]


def attribution():
    examples=[]
    for a,b in (("PRA-MLE","MLE"),("PRA-K2","K2")):
        x,y=arm_stats(a),arm_stats(b)
        delta=x["full"]-y["full"]
        n=x["native"]-y["native"]
        d=y["disconnected"]-x["disconnected"]
        c=(y["connected"]-y["connected_full"])-(x["connected"]-x["connected_full"])
        assert delta==n+d+c
        examples.append((a+"−"+b,change(n,0),change(d,0),change(c,0),change(delta,0)))
    md("model_vs_backend_attribution","# P95 模型分布与后端因果边界",structural_summary(),
       T(("配对对照","原生通过数差","少遇断连的差","连通后端失败减少","最终 CIF 净差"),examples),
       "【已直接核查】冻结后端在 P93 原生接受的断连商图上为 **0/199** 最终 CIF。"
       "两条 PRA 路径减少了这类输入。上述身份式把观察增量精确加回，说明旧后端下名义结构收益多来自"
       "它能处理的输入域进一步扩大。连通图本来也可因整数格基、GFN-FF/数值和优化失败。",
       "【由数据推断】PRA 改变了生成字符串的分布，并提高这些生成序列在旧后端的可处理性。断连图不自动属于无效晶体。"
       "无跨分量物理约束时，它只给出一族结构。冻结后端对合法但欠定图的尺寸崩溃是工程错误。"
       "反复对同一输入从相同前缀回放，只能采证稳定性。对能够处理欠定性的另一后端，PRA 的结构排序和效应大小未知。",
       "【当前无法识别】不存在把 +54/+45 唯一因果分摊给 Transformer、旧后端、数值精度和初始化的实验。"
       "E2/E3 类较多与平均几何距离变大分别判断。PRA 两路的历史平均几何距离都略降。",
       "[CPU 同输入证据](P95_paired_reconstruction_replay.md) · [E2/E3历史证书](P95_reconstruction_failure_attribution.md)")


def prop():
    pr=[]
    for q in D["property"]:
        if q["edition"]==92 and q["arm"] not in ("MLE","K2","PRA-MLE"):continue
        pr.append((q["seed"],q["arm"],q["proxy"],q["n"],q["scored"],q["raw_hits"],
          q["unique_hit"],q["novel_hit"],fmt(q["novel_hit_pct"]),fmt(q["joint_pct"]),fmt(q["mean_e"],4),fmt(q["median_e"],4),fmt(q["sd_e"],4),
          "/".join(fmt(i,3) for i in q["e_quantiles"]),fmt(q["mae"],4),f"{q['under_window']}/{q['over_window']}"))
    alt=[]
    for q in D["disagreement"]:
        if q["edition"]!=93 or q["pair"] not in ("PRA-MLE−MLE","PRA-K2−K2"):continue
        alt.append((q["seed"],q["pair"],q["subset"],q["n"],q["both"],q["ALIGNN_only"],q["P0_only"],q["neither"],q["missing"],
                    fmt(q["disagree_pct"]),q["size_bins"],q["composition_freq"],q["e2_classes_n"]))
    gain=[(q["seed"],q["pair"],q["proxy"],change(q["delta_pp"]),change(q["structure_volume_pp"]),change(q["conditional_hit_pp"]))
          for q in D["gains"] if q["edition"]==93]
    md("property_conditioning_attribution","# P95 属性条件命中与分布",property_table(),
      "【已直接核查】PRA-MLE 的库外条件 ALIGNN 由 798/1247 至 825/1307，PRA-K2 对 K2 则由 855/1309 至 884/1363。"
      "联合率增量来自扩大库外结构池。P0 宏均值方向较小，K2 加到 PRA 的 P0 联合变化逐 Seed **+5.2、+7.0、−3.6 pp**。"
      "与目标绝对距离、分位数和命中分母均保留。P92 只作为独立历史，并未与 P93 合并。",
      T(("Seed","模型","代理","请求","可评分","端点命中","唯一类中命中","库外类中命中","条件%","联合%",
          "均值","中位","SD","P05/P25/P50/P75/P95","MAE","低/高窗外"),pr),
      T(("Seed","对照","代理","联合Δpp","结构池项","池内命中项"),gain),
      "【由数据推断】对 \(J=Nh\)，对称划分为 \(\Delta N\,\bar h+\bar N\,\Delta h\)。这是算术分解。"
      "同请求新增和 E3 对方目录无直接见证是两个事件。上面的类别字段按预测属性，如同一类不同成员分别命中两个代理会入双命中。",
      T(("Seed","对照","集合","N","双中","仅ALIGNN","仅P0","双失","缺失","分歧%","节点","D20000配方频率","该臂E2类"),alt),
      "【已直接核查】P76R D1 中 ALIGNN 精确率 **71/89=79.78%**，低于冻结门 80%。P0 为 **75/87=86.21%**。"
      "历史评价集合有 465 个独立 DFT 标签结构，P92/P93 的生成端点没有同一结构身份直接绑定标签。"
      "REAL_PROPERTY_CONTROL_UNRESOLVED。",
      "[属性统计](P95_property_distribution_results.csv) · [逐子集代理分歧](P95_evaluator_disagreement.csv) · "
      f"[P76R D1]({P76REL}/reports/P76R_evaluator_validation.md)")


def internal():
    p82=P[82]/"reports/P82_condition_intervention_results.md"
    entries=[]
    per=[]
    roles=[]
    for ln in p82.read_text().splitlines():
        if not ln.startswith("|"):continue
        q=[s.strip() for s in ln.strip("|").split("|")]
        if q and q[0] in ("D20000 MLE","D20000 K2") and len(q)==6:
            entries.append(tuple(q))
        if q and re.match("A[34]-82[123]$",q[0]) and len(q)==12:
            per.append((q[0],q[1],q[2],q[3],q[4],q[6],q[8],q[9],q[10]))
        if q and re.match("A[34]-82[123]$",q[0]) and len(q)>13 and q[1] in ("NODE","U","V","PERIOD"):
            roles.append((q[0],q[1],q[2],q[7],q[8],q[10]))
    md("internal_condition_path_analysis","# P95 条件信息模型内部路径",
       "【已直接核查】官方 MatterGPT 把形成能标量通过 prop_nn 投影成前置 Token，晶系 one-hot 通过 sym_nn 前置到独立分支。"
       "两支保持因果 self-attention，再拼接、线性变换、LayerNorm 后由 Vocab Head 读出。PRA 复用同一路径，"
       "额外把融合后隐状态投影为 Query，声明位隐状态投影为 Key，融合后 h 也负责 Gate。"
       "所以按数据流属性可能进入 Query/Key 和 Gate。K2 的标准辅助头用于拟合 t+2，正式生成只用主输出。",
       "【已直接核查】P82 的四目标交换是另一历史队列。D20000 MLE/K2 的宏平均 ALIGNN **45.42%/50.21%**，"
       "生成响应斜率 **0.9474/0.8298**。K2 的正确条件和交换条件均提高得分，ALIGNN 差 36.25→38.65 pp，"
       "P0 差 6.04→5.42 pp。均值更高与更强的因果条件敏感性不能互换。",
       T(("P82方法","代理","正确%","交换%","差 pp","Seed 95%"),entries),
       T(("P82臂","实际权重","正确ALIGNN%","交换%","ALIGNN差","P0差","正确NLL","错误NLL","差"),per),
       (T(("P82 case","角色","N","Raw JS","C2多候选 JS","C2 Top1变化"),roles) if roles else
        "P82 已封存的相同前缀按角色的分布证据详见来源，P95 未重算未保存的原始 logits。"),
       T(("Seed","方法","真实条件NLL","置换条件NLL","差","Token"),[(q["seed"],q["arm"],fmt(q["original_nll"],5),
             fmt(q["swap_nll"],5),fmt(q["delta"],5),q["tokens"]) for q in D["condition"]]),
       "【已直接核查】P93 PRA-K2 对 PRA-MLE 的固定教师前缀置换罚分三个 Seed 都上升。"
       "P93 自由生成只有一个目标，MULTI-TARGET RESPONSE NOT IDENTIFIABLE。"
       "P94 指针开关证据已封存，不能单凭其 Gold 概率代替同前缀不同属性下的指针分布。",
       "【当前无法识别】P93 的逐层 Δh、完整词表 Δp、逐头 Attention、非端点 Gate，以及同一前缀下替换属性后的"
       "裸指针和 Gate 均为 NOT AVAILABLE。P93 留出有端点真值概率与置换后的 NLL，可以观察输出敏感性，"
       "无法把属性信号的衰减精确定位到层、角色或 Pointer。P82 的按角色证据不转用到 PRA。",
       "[官方条件投影](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py:268) · "
       f"[PRA 读出]({P92REL}/src/models92.py:251) · [P82 角色与交换]({P82REL}/reports/P82_condition_intervention_results.md) · "
       f"[P82 目标]({P82REL}/reports/P82_multitarget_condition_control.md)")


def decisions():
    md("model_evaluator_data_bottleneck","# P95 模型、评价器与标签覆盖",
       "【已直接核查】单目标代理中 PRA 新增的库外结构提高了结构池的分母，ALIGNN 的池内条件命中反而略降。"
       "PRA-MLE 的 124 个新增库外请求中，40 双中、33 仅 ALIGNN、1 仅 P0、50 双失。PRA-K2 对 K2 的 90 个新增中，"
       "37 双中、18 仅 ALIGNN、2 仅 P0、33 双失。合计分歧分别 34/124＝27.42%、20/90＝22.22%。"
       "两个数字不能与真实 DFT 错误率互换。",
       "【已直接核查】冻结 D20000 的形成能标签为现有训练监督，已通过 P94 的组/曝光清点。"
       "P93 PRA-MLE 结构上的新增库外里未见组成占很大部分，独立 DFT 标签没有直接匹配。"
       "D1 上的误差界来自基准标签，不能直接给生成端点误差修正。D3 只评同组成排序，和自由生成有选择差异。",
       "【由数据推断】构成变化与原代理偏差足以解释为何局部真实控制未被识别。"
       "P82 的因果条件对照显示模型能够用形成能信息，P93 缺对条件机制、训练目标还是评价器误差的单独识别。"
       "模型内部根因判定 **INCONCLUSIVE**，**REAL_PROPERTY_CONTROL_UNRESOLVED**。",
       f"[独立势验证边界]({P76REL}/reports/P76R_evaluator_validation.md) · [P93分歧](P95_evaluator_disagreement.csv)")

    md("reconstruction_backend_recommendation","# P95 后端工程准入",
       "【由数据推断】单列确定性工程修复。进入矩阵前输出每个商分量、环电压秩、提升指数和相对自由度。"
       "依照 P75 的相容弧系统和结构族合同，对欠定的断连组件返回参数族和状态。连通无格基应在传播 None 前给出明确信号。"
       "GFN-FF 保护保持径向和角向分离，任何几何和原子位点缺乏充分观测均维持 UNKNOWN。"
       "只支持独立分支，旧固定源码及旧 C2 仍用于只读对照。",
       "【可证伪设计】首测建议复用这 48 个历史输入、逐式和可读 CIF 对照两遍。另用 P74/P75 已冻结合成图作为边界，"
       "沿用原 90 秒限时。全部已验证断连在第一次调用不再报生的 shape exception，必须保留欠定标记。"
       "正常连通图的体系、顺序、原数值阈值和双向 E3 均需达到旧回放的合约。任何输入丢失、未知被变成成功、唯一 CIF 误报或连通回归立即 STOP。"
       "首测 6 单线程 CPU worker，计划墙钟 3–12 分钟（参考本轮冷启动、缓存和已保存的 worker 时长），0 GPU·h。",
       "【当前无法识别】要证明修复还能产生独立晶体，需要公共晶胞及跨分量向量/坐标观测并取唯一性证明，另行设计。"
       "修复门先解决软件正确性。它不构成第二个深度学习算法。",
       "[输入清单](../manifests/replay_roster.json) · [原组件代码](../../P75_component_aware_reconstruction/src/component_reconstructor.py:138)")

    md("next_algorithm_recommendation","# P96 候选准入 · 仅后端工程方向",choices(),
       "【由数据推断】只推荐 Backend Engineering。重构感知训练需要由后端谱系之外的可靠标签，"
       "条件 Transformer 需要同前缀逐层证据与多目标自由生成的独立模式。"
       "在补齐这些前置前，当前证据无法给出改变架构能提高生成质量的可检验单独预测。"
       "先修确定性错误，再测条件生成，不自动开启实验。",
       "[后端工程门](P95_reconstruction_backend_recommendation.md)")

    same=sum(r["child_status_pair"] for r in W["per_input"])
    both=sum(r["original_full"] and all(r["repeat_full"]) for r in W["per_input"])
    answers=[
      "【已直接核查】原生图之后。两路最终 CIF +54/+45。",
      "【已直接核查】P93 的 194/194 形状错误与 P74 同一弧乘法签名，P92 还有 88 条。",
      "【已直接核查】原生接受的断连 101→52、34→12。欠定性由图组件自由度决定。",
      f"【已直接核查】有限回放的历史成功输入有 {both}/24 两次均写 CIF。只适用于封存的验证子集。",
      f"【已直接核查】两次固定环境与 RNG 的终端状态一致 {same}/48。CIF SHA 和 E3 匹配另表。",
      "【已直接核查】原异常为尺寸不相容，两种精度均不会修复维度。兼容矩阵残差可测，改变全链精度的影响当前无法识别。",
      "【由数据推断】固定后端观察增量精确为 +54/+45。模型改变了序列分布，其他后端下的独立模型收益无法识别。",
      "【已直接核查】减少 49/22 个断连接受输入是算术项。对新后端能否重构和排序变化无法识别。",
      "【已直接核查】E2/E3 覆盖类增多，冻结几何平均距离两路略降。",
      "【由数据推断】结构净增多数来自 ≥9 位点，基线也偏大。节点规模的因果差异未隔离。",
      "【已直接核查】未见配方与多元组成细分都已列出。D20000 的未见配方和另一臂目录中的未见配方各有不同含义。",
      "【由数据推断】库外结构数增加同时池内 ALIGNN 条件命中略降。没有证据唯一归因于模型。",
      "【已直接核查】固定前缀置换损失对 K2 更敏感。P82 四目标可辨条件作用，P93 多目标与真实形成能响应不可识别。",
      "【已直接核查】PRA 沿用原属性投影与前置 Token，Pointer 使用融合 h，条件能否独立影响 Pointer 分布尚未知。",
      "【已直接核查】同请求新增库外组的分歧分别 34/124、20/90。属性分歧不是 DFT。",
      "【当前无法识别】P76R 精确率与 P93 两代理差异说明不确定，不能转移误差率到新端点。",
      "【由数据推断】现有稳态失败混有软件缺陷和欠定性，暂缓使用这些标签训练重构感知模型。",
      "【由数据推断】现有证据无法单独定位模型条件注入瓶颈，暂缓条件 Transformer。",
      "【由数据推断】只推荐单列 CPU 后端正确性任务，先修尺寸与缺基返回值保护及欠定输出。",
      "【由数据推断】维持 P94 停止 PRA 机制探索的裁决。结构化 Transformer 新实验待后端和评价契约闭合。",
    ]
    md("final_decision","# P95 最终裁决 · GO 仅限后端工程建议",
      "【已直接核查】同一后端上，PRA 减少了进入重构的断连图，这一项解释两组 CIF 净增中的 49/54 和 22/45。"
      "同输入 CPU 回放和维度证书均复现 P74 路径。是否改善真实形成能为 **INCONCLUSIVE / REAL_PROPERTY_CONTROL_UNRESOLVED**。"
      "PRA 仍作为消融，第二算法创新未确立，P96 仅有一个后端工程候选。0 GPU·h。",
      "## 表一 逐级重构",funnel_table(),"## 表二 失败原因",error_rows(),"## 表三 结构产出",structural_summary(),
      "## 表四 属性控制",property_table(),"## 表五 敏感性",replay_summary(),"## 表六 P96",choices(),
      "## 20 问","\n".join(f"{i}. {q}" for i,q in enumerate(answers,1)),
      "[完整性](P95_data_integrity_audit.md) · [根因](P95_reconstruction_failure_attribution.md) · [回放](P95_paired_reconstruction_replay.md) · "
      "[属性](P95_property_conditioning_attribution.md) · [P96准入](P95_next_algorithm_recommendation.md)")


def main():
    history(); funnel(); failure()
    md("paired_reconstruction_replay",*replay())
    attribution(); prop(); internal(); decisions()
    print("11 reports written")


if __name__=="__main__":main()
