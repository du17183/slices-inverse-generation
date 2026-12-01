"""Construct numerical tables using only P98 and historical archived tabulations."""
import csv
import json
import math
import statistics as st
from collections import defaultdict
from audit98 import ARMS, OUT, P, tab

REP=OUT/"reports"
SEEDS=(9301,9302,9303)
S=tab(REP/"P98_seed_level_results.csv")
D=tab(REP/"P98_pointer_distance_results.csv")
Q=tab(REP/"P98_pointer_candidate_analysis.csv")
T=tab(REP/"P98_compute_efficiency.csv")
pr93={(int(r["seed"]),r["arm"]):r for r in S if r["cohort"]=="P93/P96"}
comparisons=(("PRA-MLE","MLE"),("PRA-K2","K2"),("PRA-K2","PRA-MLE"),("K2","MLE"))
T_CRIT_DF2=4.302652729696142


def table(header, lines):
    yield "| "+" | ".join(header)+" |"
    yield "| "+" | ".join(["---"] * len(header))+" |"
    for r in lines:
        yield "| "+" | ".join(map(str,r))+" |"


def fmt(v):
    return f"{float(v):.2f}"


def signed(v):
    return f"{float(v):+.2f}"


def pct(v):
    return "NOT AVAILABLE" if v=="NOT AVAILABLE" else f"{100*float(v):.2f}%"


def output(name, parts):
    (REP/f"P98_{name}.md").write_text("\n".join(parts)+"\n")


def relative(mid, base):
    return 100*(mid/base-1)


def interval(d):
    m, sd = st.mean(d), st.stdev(d)
    h=T_CRIT_DF2*sd/math.sqrt(3)
    return m,sd,m-h,m+h


def effect_text(d):
    m,sd,l,h=interval(d)
    return ["/".join(map(signed,d)),signed(m),fmt(sd),f"[{l:+.2f}, {h:+.2f}]",f"{sum(x>0 for x in d)}/{sum(x==0 for x in d)}/{sum(x<0 for x in d)}"]


def structural():
    arms=[]
    for metric in ("CIF_written_pct","qualified_CIF_pct","reasonable_unique_pct","common_novel_unique_pct",
                   "E2_pct","E3_pct","structure_duplicate_pct","geometry_diversity","composition_count",
                   "composition_entropy_nats","ALIGNN_joint_pct","P0_joint_pct"):
        for a in ARMS:
            v=[float(pr93[s,a][metric]) for s in SEEDS]
            arms.append([metric,a,*map(fmt,v),f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"])
    p93_effects=[]
    for a,b in comparisons:
        for metric in ("native","native_disconnected","CIF_written","qualified_CIF","reasonable_unique",
                       "common_novel_unique","E2","E3","ALIGNN_joint","P0_joint"):
            d=[(int(pr93[s,a][metric])-int(pr93[s,b][metric]))/5 for s in SEEDS]
            p93_effects.append([a+"−"+b,metric,*effect_text(d)])
    funnel=defaultdict(lambda:defaultdict(int))
    for r in tab(P[95]/"reports/P95_recomputed_funnel.csv"):
        if r["edition"]=="93" and r["strata"]=="overall":
            for field in ("observed_pass","observed_fail","unknown","not_reached"):
                funnel[(r["arm"],r["phase"])][field]+=int(r[field])
    old_stages=[[phase,*("/".join(str(funnel[a,phase][k]) for k in ("observed_pass","observed_fail","unknown","not_reached"))
                         for a in ARMS)] for phase in ("generation","parser","native","compatible_matrix","arc_solve",
                           "initialized_geometry","optimization_reached_endpoint","relax_converged","final_cif",
                           "reasonable","unique","novel")]

    choices=[("原生通过","native"),("原生通过后断连","native_disconnected"),("旧形状异常，断连子集","old_matrix_errors"),
             ("P96 弧解成功，含参数族","matrix_solved"),("旧连通后未写 CIF","old_connected_no_cif"),
             ("写出 CIF","CIF_written"),("写出后几何不合格","new_geometry_rejections"),("几何合格","qualified_CIF"),
             ("合理唯一","reasonable_unique"),("共同库外合理唯一","common_novel_unique"),("E2","E2"),("E3","E3")]
    counts={k:{a:sum(int(pr93[s,a][k]) for s in SEEDS) for a in ARMS} for _,k in choices}
    steps=[[lab,*(counts[k][a] for a in ARMS),*[f'{counts[k][a]-counts[k][b]:+d}' for a,b in comparisons[:2]]] for lab,k in choices]
    separate=[]
    for r in S:
        if r["cohort"] in ("P92/P96","P92_C0_descriptive","P97_target_macro"):
            n=int(r["requests"])
            def f(k):
                return fmt(r[k+"_pct"]) if r[k+"_pct"] else fmt(100*int(r[k])/n)
            separate.append([r["cohort"],r["seed"],r["arm"],n,f("reasonable_unique"),f("common_novel_unique"),f("ALIGNN_joint"),f("P0_joint")])
    p97c=[r for r in tab(P[97]/"reports/P97_paired_contrasts.csv") if r["target"]=="macro" and r["contrast"] in
         ("PRA-K2−K2","PRA-MLE−MLE") and r["metric"] in ("alignn_joint","p0_joint","unique","novel")]
    # Face-value within-arm conditional diversity: sums class catalogues, not cross-seed union.
    dist=[]
    for a in ARMS:
        rr=[pr93[s,a] for s in SEEDS]
        def nodes(key):
            d=defaultdict(int)
            for r in rr:
                for k,v in json.loads(r[key]).items():
                    d[k]+=v
            return d
        n=nodes("qualified_cif_nodes")
        dist.append([a,sum(v for k,v in n.items() if k.isdigit() and int(k)<=4),
                     sum(v for k,v in n.items() if k.isdigit() and 5<=int(k)<=8),
                     sum(v for k,v in n.items() if k.isdigit() and int(k)>=9),
                     n["UNKNOWN"],round(st.mean(float(r["composition_count"]) for r in rr),2),
                     round(st.mean(float(r["geometry_diversity"]) for r in rr),4)])
    output("three_seed_structural_benefit",[
        "# P98-D 三训练 Seed 结构复算","",
        "【已直接核查】P95 原请求原文 SHA 与 P96 逐行交叉键在 8,100 行唯一吻合，P93 取 6,000 个正式 C2 请求（3 个训练 Seed × 4 臂 × 500）。单目标 −1.00±0.35 eV/atom。P96 修复复用同一几何端点，所有该样本集实际 CIF SHA 保持一致。原 P93 的预设主要指标为 ALIGNN 联合，P98 将结构作为本轮复核主终点，不追溯改变原判定。","",
        "## 表三 逐训练 Seed 结构值","",
        *table(["指标","臂","9301","9302","9303","均值 ± Seed SD"],arms),"",
        "带 pct 的分母均是 500 请求，结构重复率是 (合格 CIF−E3)/合格 CIF。E2 按冻结周期电压图证书，E3 按冻结结构匹配代表；此处按每 Seed 每臂计目录数，跨臂重合不等于零，库外以共同参考库为准。节点、组成直方图见 CSV。几何距离为冻结标准化描述符均距，下表保留到四位。","",
        *table(["臂","≤4","5–8","≥9","未知","平均组成数/Seed","几何描述符均距"],dist),"",
        "## 配对效应（百分点）","",
        *table(["对照","指标","9301/02/03","均值","SD","双侧 Seed 95% CI","正/零/负"],p93_effects),"",
        "【由数据推断】同训练 Seed 的差为单位，t 分布 df=2。三个种子对总体异质性的估计有限。P96 已有 4000 次按同 Seed 请求组重抽的辅助区间，合理唯一率两条对照分别为 [+2.55,+4.35] 与 [+2.49,+3.89] pp。该区间条件于现有模型权重，仅用于辅助。","",
        "## 旧后端到 P96 的归因（各臂累计 1500 请求）","",
        *table(["漏斗","MLE","K2","PRA-MLE","PRA-K2","PRA−MLE","PRA-K2−K2"],steps),"",
        "【已直接核查】旧 CIF 恒等式为 原生通过增量−断连增量−连通未写 CIF 增量。PRA−MLE 为 −1+49+6=54，PRA-K2−K2 为 +20+22+3=45。194 个旧弧矩阵异常都属于断连路径（98/34/50/12），已在 P96 正确修复构造；199 个断连图均成为保留相对布局自由度的参数族，仍无唯一 CIF。形状错误的差不可再加到断连差。连通后端减少的 6/3 个失败是净差，不可全分给几何初始化或优化。资格检查使两路 CIF 净增变为 54/44；重复 CIF 的净变化 +2/−4 后，合理唯一净增 52/48。共同库外再净增 60/54。","",
        *table(["旧阶段","MLE","K2","PRA-MLE","PRA-K2"],old_stages),"",
        "旧阶段列的格式为 PASS / FAIL / UNKNOWN / 未到达，沿用 P95 观察规则。写 CIF 可用作到达标记。未写 CIF 的初始化和优化收到的信息常不足，优化收敛与保存端点也不是同一量。P96 未对四臂全部连通终点再优化，无法把剩余 6/3 个连通差全归因到初值生成、优化成功或其下游。","",
        "【由数据推断】单 Seed 平均 E2 覆盖约 +17/+15.33 类，E3 +17.33/+16 类；几何描述符均距在两条对照均降低。几何覆盖的类数提高与距离下降可以同时发生。P94 跨臂一对一见证、结构尺寸与训练组成频次保留，无法用未匹配或库外替代材料物理可信度。","",
        "## 实验轮次隔离","",
        *table(["队列","Seed","臂","请求","唯一%","库外%","ALIGNN 联合%","P0 联合%"],separate),"",
        "P92_C0 每臂 100 是单 Seed 初步证据；P92/P96 每臂 300 是独立的 C2 目录。P97 每 Seed×每臂 4×200，表中结构分组为目标内去重后取宏平均，CSV 的 E2/E3 与组成数为四个目标内目录数求和，不能视为跨目标唯一计数。P97 重用 P93 训练 Seed，故未合并请求、未增加训练单位。","",
        *table(["P97 对照","指标","四目标宏均值 pp","Seed 95% CI"],[[r["contrast"],r["metric"],signed(r["mean"]),r["CI"]] for r in p97c]),"",
        "[逐 Seed 数据](P98_seed_level_results.csv) · [P95 独立阶段记录](../../P95_reconstruction_property_bottleneck_attribution/reports/P95_recomputed_funnel.csv) · [P96 后端证据](../../P96_component_aware_backend_repair/reports/P96_historical_model_re_evaluation.md) · [P94 跨臂覆盖证书](../../P94_pra_structure_property_attribution/reports/P94_structural_diversity_attribution.md) · [P97 原统计](../../P97_multitarget_pra_k2_validation/reports/P97_paired_contrasts.csv)",
    ])


def pointer():
    chosen=[r for r in D if r["seed"]=="pooled_9301_9303" and r["stratum"]!=">96"]
    dist=[[r["arm"],r["stratum"],r["n"],*[pct(r[k]) for k in ("pointer_top1","pointer_top3","pointer_top5",
           "top1","legal_top1","invalid","rejected")]] for r in chosen]
    sub=[[r["arm"],r["stratum"],r["n"],*[pct(r[k]) for k in ("pointer_top1","pointer_top3","pointer_top5","top1","gate")],
          fmt(r["pointer_entropy"]),pct(r["same_element_wrong_top1"])]
         for r in Q if r["seed"]=="pooled_9301_9303" and r["arm"].startswith("PRA")]
    long={r["arm"]:r for r in D if r["seed"]=="pooled_9301_9303" and r["stratum"]==">96"}
    long_table=[[a,r["n"],pct(r["pointer_top1"]),pct(r["top1"]),pct(r["legal_top1"]),
                 ("NOT AVAILABLE" if r["fusion_minus_off"]=="NOT AVAILABLE" else signed(100*float(r["fusion_minus_off"])))]
                for a,r in long.items()]
    stable=[[r["seed"],r["arm"],r["n"],*[pct(r[k]) for k in ("pointer_first_ok","pointer_second_ok",
                        "pointer_both_ok","pointer_same_prediction","final_both_ok")]]
            for r in Q if r["stratum_type"]=="first_second_same_node"]
    output("pointer_functional_analysis",[
        "# P98-E Pointer 和实际端点预测","",
        "【已直接核查】P93 每个训练 Seed 128 个冻结教师前缀结构。每臂三个 Seed 共 31,576 个端点，>96 为 11,012 个。逐位置验证目标词表 ID、节点号、声明位置、距离及候选数量，重算分布归一、Top-5 和同元素异节点。Top-k 是单真值进入前 k 的 recall。裸指针无效 Top-1 为 0（仅在其可见支持上选），融合无效定义为全词表 Top-1 非数字或指向不可寻址编号，与 C2 拒绝率分别报告。C2 内排名按归档严格大于的名次，罕见 ties 不区分。","",
        "## 表四 引用距离","",
        *table(["臂","距离 (Token)","端点","裸 Top‑1","裸 Top‑3","裸 Top‑5","融合 Top‑1","C2 内 Top‑1","融合无效","C2 拒绝"],dist),"",
        *table(["臂（>96）","端点","裸 Top‑1","融合 Top‑1","C2 内 Top‑1","开启−关闭真值概率 pp"],long_table),"",
        "【由数据推断】P94 先逐 Seed 再等权汇总，裸头 Top‑1 为 9.13%→13.70%。本表按 11,012 端点合并，结果为 9.14%→13.70%。比较对象为两种 PRA，普通 MLE/K2 无裸头。相对于各自的无 PRA 基线，融合 Top‑1 在 >96 只有约 +0.09 / +0.03 pp。分 97–128、>128 的方向不同，不能宣称模型已经稳定提高了长引用。同前缀和同权重关门后，>96 真值概率平均回升约 0.23/0.25 pp。历史键逆序使真值概率下降，说明身份映射包含可利用信息。自由生成中的关门干预没有同期证据。","",
        "## 候选数量、角色及节点身份","",
        *table(["臂","分层","端点","裸 Top‑1","裸 Top‑3","裸 Top‑5","融合 Top‑1","平均门","熵 nats","裸错同元素"],sub),"",
        "同元素竞争由候选槽的真实声明 token 对比真值槽定义；裸错同元素分母为整个对应层，并且预测节点 ID≠真值 ID。候选数量由可见声明计算。候选越多，分层数据里裸 Top‑1 降低、熵上升；同元素有竞争的难度混有候选数量和距离。重复引用依相同真实 (结构、节点 ID、声明位置) 的先后排序，不以元素是否一样来近似。在某个上下文正确不代表其他上下文会预测同一个节点。静态缓存所读键相同是代码事实，跨自由生成路径的可重复正确率未作因果验证。","",
        *table(["Seed","臂","重复节点数","裸头第一次对","裸头第二次对","裸头两次都对","裸头两次同 ID","融合头两次都对"],stable),"",
        "配对分析仅取有≥2次真实引用的节点的前两次，未把后续重复计成更多独立节点。相同预测可同时错误，故同时报告两次正确率。P92 仍是单 Seed 探索。","",
        "【当前无法核查】融合词表完整 logits、融合 Top‑5、完整隐藏态、条件置换后的全套裸指针、单阶段 GPU kernel 时间均未保存。可用的逐位置 Gate 方位分位数、合法集合真值排名、指针和词表各自对真值的贡献见 CSV。角色 U/V 指向真实端点，并未把熵或 Gate 视为结构收益的因果证据。","",
        "[距离 CSV](P98_pointer_distance_results.csv) · [候选 / 身份 CSV](P98_pointer_candidate_analysis.csv) · [P93 原存档程序](../../P93_pra_k2_synergy_validation/src/diagnostics93.py:103) · [P94 历史指针干预](../../P94_pra_structure_property_attribution/reports/P94_pointer_mechanism_analysis.md)"
    ])


def compute():
    r=[r for r in T if r["seed"]=="pooled"]
    main=[[x["cohort"],x["arm"],x["total_training_params"],x["added_vs_MLE"],
           "201472+" if x["pointer_params"]!="0" else "0",x["cache_B"],f'{float(x["allocated_peak_GiB"]):.3f}',
           *map(lambda k:fmt(x[k]),("mean_ms","p50_ms","p95_ms","unique_per_min","novel_per_min","unique_per_h","novel_per_h"))]
          for x in r]
    contrasts=[]
    for c in ("P92","P93","P97"):
        lookup={x["arm"]:x for x in r if x["cohort"]==c}
        for a,b in comparisons[:2]:
            if a not in lookup:
                continue
            x,y=lookup[a],lookup[b]
            contrasts.append([c,a+"−"+b,*[signed(relative(float(x[k]),float(y[k])))+"%" for k in
                                           ("mean_ms","unique_per_min","novel_per_min")]])
    output("compute_value_analysis",[
        "# P98-F 推理成本与结构效率","",
        "【已直接核查】P92、P93 从正式 generation receipt 复算；P97 从 48 格 480 个历史 batch 成本。用于吞吐的分母是历史 held_segment_s 求和，包含同步和当批读出封装；不含新加载、重构、性质评估和整体墙钟。延迟为 20 请求 batch 摊还，P50/P95 按批分布；不是单请求排队延迟。请求分子采用当轮同冻结合同。","",
        "## 表五 计算与产出","",
        *table(["队列","臂","训练参数","增量 vs MLE","额外线性与点积 FLOPs/行步","附加 cache B","峰值 allocated GiB",
                 "平均 ms","P50 ms","P95 ms","合理唯一/分","库外/分","合理唯一/h","库外/h"],main),"",
        *table(["队列","对照","耗时变化","合理唯一吞吐变化","库外吞吐变化"],contrasts),"",
        "【已直接核查】PRA 新增 2×512×96+512+1=98,817 参数；K2 新增 3,152,384 个只用在训练辅助头。增量每行步，Q/K 各 98,304 FLOPs（乘加记为 2），20 个点积共 3,840，Gate 线性 1,024，合计约 201,472；除法、排序、FP32 转换、掩码、词表 logsumexp、logaddexp、scatter、softmax 的额外元素级运算不计入这一数字。指针没有 Value。约 154,160 B/20 请求批的追加已记录缓存来自 153,600 B 的指针键与 560 B 其余 local buffers（按记录之差），标准 KV 545,259,520 B。代码每步投影 Key，只有声明时写入。路由关闭仍计算融合分支再选择，不能把路由率当等比例节时。","",
        "【由数据推断】两种 PRA 在 P97 都降低 GPU 推理时间归一化产出。PRA-K2 比 K2 多约 17.47% 摊还时间，C2 的 CPU 掩码与状态更新时间稍低，不能解释这个增加。主要额外计算路径已经识别；GPU kernel、Python 调度、NVML 负载和状态写入的独立成本均未测。也不能用加总的 CPU worker 秒当端到端墙钟。P93 的 PRA-MLE 绝对合理唯一吞吐略升，P92 和 P97 均下降。P94 曾用逐 Seed 速率均值；本表是总分子/总时间，故有小差。","",
        "[完整成本 CSV](P98_compute_efficiency.csv) · [冻结 P94 成本](../../P94_pra_structure_property_attribution/reports/P94_compute_cost_attribution.md) · [冻结 P97 成本](../../P97_multitarget_pra_k2_validation/reports/P97_inference_and_evaluation_cost.md) · [计时定义源码](../../P86_large_scale_transformer_innovation_search/src/generate86.py:29)"
    ])


if __name__=="__main__":
    structural()
    pointer()
    compute()
