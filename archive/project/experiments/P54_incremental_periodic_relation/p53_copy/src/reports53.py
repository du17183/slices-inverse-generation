"""Render P53 reports from the audited intermediate evidence."""
from collections import Counter
from statistics import mean
import subprocess

from common53 import DATA, REPORT, ROOT, csvrows, digest, dump, experiment, load, table

def report(name,s):
    (REPORT/f"P53_{name}.md").write_text(s.strip()+"\n")

def tab(cols,rows):
    return "\n".join(["|"+"|".join(cols)+"|","|"+"|".join(["---"]*len(cols))+"|",
                      *("|"+"|".join(map(str,row))+"|" for row in rows)])

def f(x,d=4):
    return "—" if x is None else f"{x:.{d}f}"

def graph_reports(a,c,z):
    views=csvrows(REPORT/"P53_equivalence_statistics.csv")
    historic=csvrows(DATA/"historical_view_manifest.csv")
    counts=Counter(x["historic_status"] for x in historic)
    blocks=[]
    for typ in ("train","val"):
        v=[r for r in views if r["split"]==typ]
        yes=[r for r in v if r["status"]=="UNIQUE"]
        blocks.append([typ,a["corpus"][typ],len(v),len(yes),sum(r["status"]=="AMBIGUOUS" for r in v),
           sum(r["status"]=="NO_SAME_CHART_WITNESS" for r in v),sum(int(r["matched_events"])>0 for r in yes),
           sum(int(r["reversed_oriented_slots"] or 0)>0 for r in v)])
    report("equivalent_serialization_audit",f"""
# 真实多视图与源 CIF

P20 的 2,141 组共 10,705 个正式候选，平均 4.695 个认证视图，95.10% 的组至少两个。P29 核对 10,738 条含锚和补充候选。20,060 对中 11 对通过源 CIF 匹配但彼此未通过，涉及 cif_0308、cif_1081、cif_1478。P53 延续隔离这三个组的替代项以及源 CIF、缺重构、持出碰撞等失败视图。几何认证沿用双向 StructureMatcher 的 ltol=.2、stol=.3、angle_tol=5°。P29/P27 工程子集仅 1,847 训练和 238 验证。P26 的其他 56 个训练组仍在历史范围，未混入。

{tab(["划分","晶体","认证替代","唯一节点映射","歧义","无同图表映射","至少一次严格前缀对齐","存在反向边槽的视图"],blocks)}

全部源 CIF 重新用冻住的 EconNN/原胞流程构图。相对历史 P20 编码参考和冻结锚分别获得 {a['cif_encoder_status']} 与 {a['cif_status']}。逐组确认源 CIF SHA，回映核对元素、方向、三元组和重数。全历史重构状态 {dict(counts)}。不同重构可来自同一拓扑图，几何一致性不能只靠图判定。历史重构全部复用。

[全历史及失败视图](../data/historical_view_manifest.csv) · [源 CIF](../data/cif_input_manifest.csv) · [11 对冲突](../../P29_serialization_cfg/data/historical_11_view_pairs.csv) · [真实节点和边槽映射](../data/graphs_and_witnesses.jsonl.gz) · [单视图表](P53_equivalence_statistics.csv)
""")
    report("causal_prefix_audit",f"""
# 因果前缀回放

复用 P18 PrefixGraph 与 P30 Prefix。同一流中阶段、覆盖、已提交键和由 P30 掩码确定的合法候选均按前缀获取。完整有向原始边序列与官方文本解析逐项相等。部分 U 或 U/V 只进 partial，直到周期 token 消费后才提交。首 EOS 固定已有图，EOS 后的 PAD 不更新图。非法端点及非法周期词拒绝。覆盖不全的早 EOS 不能当成合法闭合。剩余预算只由冻结 415 和实际前缀长度推导。

实际保存 {sum(c['events'].values()):,} 个快照，其中原锚 {c['events']['CANONICAL_PROBE']:,}，唯一映射替代 {c['events']['UNIQUE']:,}。逐真实前缀做截断、缩短、反转、边替换和 EOS/padding 等 {c['variant_checks']:,} 次后缀干预重放。Token ID、状态、提交图、覆盖、合法集合差异为 {c['mismatches']}。输入是该快照及外部条件的确定函数。已构造同一合法前缀的不同尾部，监督标签改变、输入不变。{c['nonempty_changed_labels']:,} 个真实非空目标与空余图的区分通过。未获取隐藏状态。

首次执行在数据 JSON 还原后 list 与 tuple 比较失败。将边显式转为 tuple 后重跑，失败日志和首次空快照保留。冻结语法、数据及阈值未改。

[测试回执](../data/causality.json) · [P18](../../P18_graph_attention_cpu/src/prefix_graph.py) · [P30](../../P30_constrained_curriculum/src/mask30.py) · [第一次失败](../data/attempt_001/prefix.log)
""")
    report("future_information_leakage","""
# 输入与未来监督隔离

因果探针只接已消费 Token 推导出的图、合法面板、可见组成及外部形成能和晶系。特征函数接口没有 CIF、完整标签、终态计数、最终序列长或完整图节点映射。在已进入边段的三个事件上，所有合法节点已经声明。事件从前缀整数计数，固定第 2、8、16 条边，没有用终长比例选择输入。

输入和未来多重集分开成两个归档，训练监督仅凭 key 关联。最终边数和长度仅传给两个命名为 Offline 的嵌套控制，Oracle 直接读取标签。这些结果只说明上限或控制混杂。跨视图映射只用作验收，未进入线上输入和前缀特征。训练与验证按 Crystal Group 隔离，无测试集超参优化。R1 只在拟合时以阳性节点对定义条件图像标签，验证对全部节点对用预测概率，不能误作真阳性 oracle。

没有验证不存在于本阶段的 Transformer 读出。未来必须对训练头做隐藏状态与梯度因果测试。

[前缀输入](../data/prefix_state_manifest.jsonl.gz) · [未来标签](../data/future_relation_targets.jsonl.gz) · [特征](../src/features53.py)
""")
    structs=load(DATA/"chart_fixtures.json")["cases"]
    scopes=[]
    for name in ("node","edge_order","reverse_subset","reverse_all","basis","switch","combined"):
        ss=[r for r in structs if r["case"]==name]
        scopes.append([name,len(ss),f"{max(r['max_displacement_error'] for r in ss):.2e}",
          f"{max(r['max_distance_error'] for r in ss):.2e}",sum(r["changed_outside_ternary"]>0 for r in ss),
          sum(r["matcher"] is True for r in ss) if name=="combined" else "—"])
    n=sum(r["n"] for r in a["by_view"] if r["status"]=="UNIQUE")
    p=z["aligned"]
    report("serialization_invariance",f"""
# 同图、多视图与同前缀

{n:,} 个真实唯一映射替代项的完整电压边多重集全部 exact。36 个既有 CIF 的表示变换保持原物理边位移及周期距离。原生词法方向反转用小合成三元组确认；历史混合反转使用已存三维重构。组合变换还用原容差双向 StructureMatcher。未重新给全反转文本跑三维重构。

{tab(["变换","案例","最大边位移差 Å","最大最短距离差 Å","含超三符号电压","双向结构匹配"],scopes)}

前缀先按可观察的声明、提交、覆盖和有电压关系计数对齐，再核对已提交边多重集。共 {a['available_events']:,} 个双方均有事件的视图对，{a['progress_events']:,} 个进度计数一致，只有 {a['strict_events']:,} 个提交关系相同。该子集的未来多重集 Jaccard 和 exact 都为 1。按视图计，{a['aligned_views']:,}/{n:,}（{a['aligned_views']/n:.2%}）至少一次严格对齐。不同提交子图的标签可不同，即使原晶体相同。完整表示一致、局部图一致和模型预测一致分开。

验证集第 8 事件的严格同信息视图共有 {p['matched_heldout']} 对。B3 节点对探针在回映后的最大概率差 {f(p['max_score_error'],8)}，阈值集合 exact {p['exact']}/{p['matched_heldout']}，平均 Jaccard {f(p['mean_jaccard'])}，非空集 {p['nonempty_prediction_pairs']} 对。另在 64 个真实部分图的三个已知整数图表变换下检查 13,119 个节点对，B3 的图派生候选特征全部一致，这是输入特征合同。未验证完整模型跨 GL 的周期电压概率、余边联合预测或全部 7,788 个视图的预测一致性。

[变换和几何回执](../data/chart_fixtures.json) · [映射及事件](../data/graphs_and_witnesses.jsonl.gz) · [B3 特征合同](../data/feature_and_set_contracts.json) · [模型探针回执](../data/probe_results.json)
""")

def probe_reports(z):
    pairs=[[k,f(p["delta_macro_AP"]),f"[{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}]",
      f(p["group_NLL_delta"]),f(p["signflip_p"],5),p["positive_truth_groups"]] for k,p in z["paired"].items()]
    report("relation_information_value",f"""
# 前缀图的独立信息量

R2 预测当前已声明节点对是否还有未来边。Count 包含可见组成、节点数、已提交边数、已消费长度、晶系及形成能。Graph 额外包含前缀度数、邻接、邻域和原生图像统计。B3 用对节点顺序不敏感的拓扑特征及当前回路秩等规约不变量。Offline-B0 与其 Graph 嵌套臂都有真实总边数与长度，只用于控制，禁止部署。Oracle 直接使用标签。

{tab(["配对","宏 AP 增量","晶体 95% CI","group NLL 差","NLL 双侧置换 p","正例组"],pairs)}

以晶体为配对单位，2,000 次 bootstrap，5,000 次符号随机置换，seed 530042。宏 AP 排除无正例组，NLL、F1、Exact 保留该事件全部可用组。效应刻画同条件线性补全，可能依赖近邻、已出现节点对或局部度数。图特征是原始 Token 前缀的确定函数，提供的是相对计数基线的可提取信息。不能推断相对完整前缀额外获得信息，也不能推定共享 Transformer 的增益或物理因果。

[逐臂指标](P53_cpu_probe_results.md) · [统计回执](../data/probe_results.json)
""")
    base=[]; rest=[]
    for a,v in z["arms"].items():
        p=v["R2"]["8"]
        base.append([a,p["groups"],p["candidates"],p["positives"],*[f(p[k]) for k in
               ("macro_ap","micro_ap","macro_f1","micro_f1","exact","brier","ECE")]])
        if "R1" in v:
            r=v["R1"];m=v["multiedge"]
            rest.append([a,*[f(r[k]) for k in ("macro_ap","micro_ap","macro_f1","micro_f1","exact_multiset")],
                         *[f(m[k]) for k in ("macro_ap","micro_f1","brier")]])
    r3=[[a,p["n"],f(p["R2_merges"]),f(p["rmse_merges"]),f(p.get("delta_R2")),f(p.get("partial_R2")),
           f(p["rank_growth_AP"]),p["rank_growth_positives"]] for a,p in z["R3"].items()]
    cv=[[k,*[f(v) for v in a],f(mean(a))] for k,a in z["grouped_cv_ap"].items()]
    report("cpu_probe_results",f"""
# CPU 探针结果

{z['corpus']['train_groups']} 个训练组、{z['corpus']['val_groups']} 个验证组，三个固定事件合计 {z['corpus']['candidate_pairs']:,} 个候选节点对。固定 Logistic Regression 及 Ridge，划分按晶体。Random 为固定 RNG 分数，Majority 为训练正例率，Oracle 为真值。没有训练 Transformer 或测试集调参。

{tab(["R2 臂（第8事件）","组","候选","正例","宏 AP","微 AP","宏 F1","微 F1","Exact","Brier","ECE10"],base)}

R1 用预测节点对概率乘以在训练正例上拟合的 27 个图像分数。在验证遍历所有节点对，不提供真阳性。自环取唯一方向代表。阈值固定 0.5。探针每三元组最多预测一份，因此多重集 Exact 更严格。R1 是因子化概率基线，未声称联合地学习多个关系之间的依赖。另报节点对仍有至少两条未来边的结果。

{tab(["臂","R1 宏 AP","R1 微 AP","R1 宏 F1","R1 微 F1","多重集 Exact","多边宏 AP","多边微 F1","多边 Brier"],rest)}

{tab(["R3 臂","组","合并数 R²","RMSE","增量 R²","partial R²","秩增 AP","秩增正例组"],r3)}

{tab(["R2 训练内部组 CV","折1","折2","折3","折4","均值"],cv)}

第 2/16 事件的 R2 全指标以及每组配对区间在 JSON。计算全部 0 GPU·h。

首次训练与逐候选打分完成后，汇总 JSON 拒绝 NumPy 标量类型。转换为 Python 整数后按相同随机流、模型参数和划分重跑，保留首次预测和错误日志。原始预测文本一致性见复跑回执。

[逐候选预测](../data/probe_validation_predictions.jsonl.gz) · [完整结果](../data/probe_results.json)
""")

def decide(a,c,z):
    n=sum(r["n"] for r in a["by_view"] if r["status"]=="UNIQUE")
    total=sum(r["n"] for r in a["by_view"])
    b=z["paired"]["Graph-Count"];d=z["paired"]["Offline-B0+Graph-Offline-B0"]
    cov=a["aligned_views"]/n
    g={"representation":n/total>=.70 and a["cif_status"]=={"MATCH":2085},
       "causality":c["mismatches"]==0,
       "information":all(t["delta_macro_AP"]>.02 and t["ci"][0]>0 for t in (b,d)),
       "real_early_alignment":cov>=.15}
    verdict="CONDITIONAL GO" if all(g[k] for k in ("representation","causality","information")) else "STOP"
    scope="仅继续 CPU 标签及目标验证，GPU Pilot 未放行。" if verdict=="CONDITIONAL GO" else "关闭当前方案的 GPU 计划。"
    dump(DATA/"decision.json",dict(verdict=verdict,scope=scope,gates=g))
    report("candidate_architecture",f"""
# 关系头的准入

**{verdict}。{scope}** 现有真实多视图的等价早期前缀覆盖 {cov:.2%}。当前不定稿 GPU 网络。若能补到可观测等价的成对前缀，最小后续对照才是原 H1 与 C0/C2、仅训练期读取因果节点的关系槽、等容量独立 BCE、联合候选槽和关闭一致性消融。原生 H1 保持推理唯一入口。跨组件规约和三字符出域仍需处理，不能直接使用完整图的 U/V 映射初始化在线记忆。

先用 CPU 验证真实监督覆盖、候选表达和效益开销。若只有人工等价对、真实常见前缀仍无法对齐，或联合机制未超过边际预测，则终止。目前的集合损失是设计，未训练或批准任何 GPU Pilot。

[方法与成本](P53_relation_loss_design.md)
""")
    rows=[["表示",f"{sum(a['corpus'].values()):,} 个 CIF 图匹配，{n:,}/{total:,} 个唯一电压图映射",g["representation"]],
          ["因果",f"{c['variant_checks']:,} 次尾部扰动，输入差异 {c['mismatches']}",g["causality"]],
          ["独立信号",f"宏 AP +{b['delta_macro_AP']:.4f}，离线控制总边数和长度后 +{d['delta_macro_AP']:.4f}",g["information"]],
          ["真实前缀覆盖",f"{a['aligned_views']:,}/{n:,}，{cov:.2%}，门槛 15%",g["real_early_alignment"]]]
    report("decision",f"""
# P53 最终判定

**{verdict}。{scope}** 可保留因果图补全的 CPU 证据。当前未建立硕士论文第二核心算法。

{tab(["门","观测","状态"],[[k,v,"PASS" if ok else "FAIL"] for k,v,ok in rows])}

1–8. SLICES 由带元素节点和整数电压边组成，原生构图与规则核对均已执行。真实视图在唯一同图表映射下可保持完整边多重集。节点重编号、边顺序、方向取负、基改变和坐标包裹均通过显式证书及物理回代。任意无证书跨基或超胞图没有全局规范化保证。真实相同完整图的两个早期前缀经常提交了不同边。

9–13. 逐前缀无损恢复已提交关系。未发现尾部泄漏。将完整余边关系用作监督是合规的。轻量探针证明现有前缀的拓扑超出同组成、晶系与规模等简单特征的预测信息，不代表对新模型或生成的收益。

14–16. P20 测检索，本轮测部分图补全，没有直接比较性能。P35 预测当前边，R1 的监督目标是未来关系多重集合。Hungarian 能去槽次序并表示重复及空槽，额外节点与电压等价必须独立解决。现有算法已覆盖补全、周期多重关系与集合预测的单项机制。

17–20. 不放行 GPU。先验证真正共享部分图的视图能否达到同信息配对门，并对联合关系输出和等容量的独立边际做 CPU 证伪。若只能在人工固定对应上得到一致，或联合机制没有增量，关闭当前关系辅助线。标准 K=2 保留。

compute-2 CPU Only，GPU 0 GPU·h。nvidia-smi 只用于预检。无 Transformer 前向或训练、无新结构、新生成及 DFT。

[历史和 CIF](P53_equivalent_serialization_audit.md) · [等价一致](P53_serialization_invariance.md) · [统计](P53_relation_information_value.md) · [文献定位](P53_novelty_audit.md)
""")
    records=[]
    def item(metric,scope,val,n,ci=("","")):
        return dict(metric=metric,scope=scope,value=val,denominator=n,ci_low=ci[0],ci_high=ci[1])
    records.extend([item("CIF_same_chart","train_val",a["cif_status"].get("MATCH",0),2085),
       item("unique_graph_mapping","certified_views",n,total),
       item("strict_early_alignment","unique_views",a["aligned_views"],n),
       item("causal_conflicts","suffix_variants",c["mismatches"],c["variant_checks"])])
    for k,p in z["paired"].items():
        records.append(item("delta_macro_AP",k,p["delta_macro_AP"],p["positive_truth_groups"],p["ci"]))
    for k,v in z["arms"].items():
        for q,p in v["R2"].items(): records.append(item("macro_AP_R2",f"{k}:event{q}",p["macro_ap"],p["groups"]))
        if "R1" in v: records.append(item("macro_AP_R1",k,v["R1"]["macro_ap"],v["R1"]["candidates"]))
    table(REPORT/"P53_experiment_summary.csv",records)
    return verdict

def provenance():
    files=load(DATA/"input_sha256.json")
    more=[ROOT/"experiments/baseline_joint_seed42/vocab.json",ROOT/"p15_20261122/src/constraints.py",
       ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py",ROOT/"repositories/SLICES-PLUS/invcryrep/invcryrep.py",
       ROOT/"repositories/MatterGPT/MatterGPT/1_train_generate/model.py",
       experiment(18)/"src/prefix_graph.py",experiment(30)/"src/mask30.py"]
    for i in (18,19,20,26,29,30,35,41,43,49,50,51,52):
        more.extend(p for p in (experiment(i)/"reports").glob("P*.md") if "decision" in p.name or "equivalent_view_audit" in p.name)
    for p in more:
        files[str(p.relative_to(ROOT))]=digest(p)
    for k,v in files.items():
        assert digest(ROOT/k)==v
    dump(DATA/"input_sha256.json",files)
    dump(DATA/"source_versions.json",{n:subprocess.check_output(["git","rev-parse","HEAD"],
         cwd=ROOT/"repositories"/n,text=True).strip() for n in ("SLICES","SLICES-v4.0.2","MatterGPT","SLICES-PLUS")})

def main():
    a=load(DATA/"graph_audit.json");c=load(DATA/"causality.json");z=load(DATA/"probe_results.json")
    graph_reports(a,c,z)
    probe_reports(z)
    print(decide(a,c,z),flush=True)
    provenance()

if __name__=="__main__":
    main()
