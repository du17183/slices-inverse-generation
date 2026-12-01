"""Write evidence-based CPU stage reports without using GPU pilot outcomes."""
from collections import Counter,defaultdict
from itertools import combinations
import math

import numpy as np

from io28 import HERE,PLAN,CENTER,HALF,ARMS,MODES,read,rows,csv_out
from mbr28 import dmbr_greedy,dmbr_improve,medoids,mbr_expected


def table(header,records):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join("---" for k in header)+" |",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in records]])


def value(v,places=4):
    return "未定义" if v is None or v=="" else f"{float(v):.{places}f}"


def save(leaf,text):
    with (HERE/"reports"/f"P28_{leaf}.md").open("x") as h:
        h.write(text.strip()+"\n")


def reaudit():
    r=read(HERE/"p27_readout_reaudit/metrics.json")
    outcomes=read(HERE/"p27_readout_reaudit/all_outcomes.json")
    data=[]
    for k in r["group_metrics"]:
        if k["scope"] not in {"all","center"}:
            continue
        before,after=k["before"],k["after"]
        data.append([k["scope"],k["arm"],k["decoder"],after["n"],
            f"{before['parsed']}→{after['parsed']}",f"{before['reasonable']}→{after['reasonable']}",
            f"{before['unique']}→{after['unique']}",after["hits"],value(after["proxy_mae"])])
    out=[]
    baseline_ids={}
    for arm in ("T0","T1","T0equal"):
        for d in MODES:
            baseline_ids[arm,d]={k["candidate_id"]:k for k in outcomes if k["arm"]==d and k["model_arm"]==arm and
                                k["condition"]["formation_energy_per_atom"]==CENTER}
    for dec in MODES:
        for b in ("T0","T0equal"):
            a,c=baseline_ids["T1",dec],baseline_ids[b,dec]
            ids=sorted(a)
            assert set(ids)==set(c) and all(a[i]["rng_seed"]==c[i]["rng_seed"] for i in ids)
            the_set={key:set(v["after"]["unique_ids"]) for v in r["group_metrics"] if v["scope"]=="center"
                     for key in [(v["arm"],v["decoder"])]}
            x={i:int(a[i]["sample_id"] in the_set["T1",dec])-int(c[i]["sample_id"] in the_set[b,dec]) for i in ids}
            rng=np.random.default_rng(PLAN["seed"])
            grouped={label:[x[i] for i in ids if a[i]["block"]==label] for label in (0,3)}
            pct=100*np.quantile(np.concatenate([rng.choice(g,(10000,len(g))) for g in grouped.values()],axis=1).mean(1),[.025,.975])
            out.append([f"T1−{b}",dec,round(100*np.mean(list(x.values())),2),f"[{pct[0]:+.2f}, {pct[1]:+.2f}]"])
    failures=[[k["arm"],"、".join(f"{a} {n}" for a,n in k["after"]["failures"].items())]
           for k in r["group_metrics"] if k["scope"]=="all" and k["decoder"]=="C0"]
    save("P27_C0_readout_reaudit",f"""
# P28 对 P27 首 EOS 的结构重评

**确认 C0 读出错误。P27 的等算力 STOP 保留，C0 的固定监督量结论更新。** 冻结权重和 560 条已存 token 均在 SHA 后重读。C0 共 280 条，其中 {r['replayed_C0']} 条有合法非空首 EOS 前缀并通过入口，余下失败保留在分母。C2 280 条逐原始 token 对账并复用原端点。

P16 的采样返回 x[:,1:]，输入 BOS 已在其中移除。P15 readout 把所有 “<” 删除却保留首 EOS 后的其他 token。官方 SLICES strategy 4 的 parser 直接按 ASCII 空格切分晶系编码、元素和整数边三元组，不处理 LM 的 BOS/EOS/PAD。P28 只在首 EOS 截断，保留晶系编码及三个位置的边方向。验证全部 ID 在固定 183 词内，正文任何新生成 BOS 都拒绝。无 EOS 时 C0 标记失败。C2 的历史满窗无 EOS 行逐个比对了原字符串，其判定和身份按冻结规则保留。新结果用原 P14 的图、NequIP S+L 重构、几何阈值及 P27 的双向 StructureMatcher。

{table(["范围","臂","解码","请求","解析前→后","合理前→后","合理唯一前→后","代理命中","代理 MAE"],data)}

{table(["C0","修复后状态分布（56 条/臂）"],failures)}

中心目标的同随机请求块配对 bootstrap 结果如下。区间不包含训练种子间变异。

{table(["比较","解码","合理唯一差 pp","95% CI pp"],out)}

C0 中心 T1 8/28，而短预算 T0 0/28，证明原 C0 全零结论有读出偏差。等算力直接训练 11/28，C2 则保持 T1 23/28、T0equal 24/28、T0 27/28。T1 的主目标代理命中在 C0/C2 仍均为零。结构恢复与形成能控制需分别解释，单种子证据不足以反转放行。所有 Outcome 均保留历史身份和新证据路径。

[原始 token 对账](../p27_readout_reaudit/token_reconciliation.csv) · [逐请求 560 条](../p27_readout_reaudit/all_outcomes.json) · [分层前后结果](../p27_readout_reaudit/metrics.json) · [历史读出](../../../p15_20261122/src/infer.py#L119) · [原生结构验证](../../../scripts/evaluate.py#L65)
""")


def property_audit():
    r=read(HERE/"data/proxy_audit.json")
    c=read(HERE/"data/chgnet_calibration.json")
    data=[]
    for arm,s in [*r["summary"].items(),("P3 CHGNet",c["metrics"])]:
        for bin_ in ("all","true_near","true_low","true_high"):
            if bin_ not in s:
                continue
            m=s[bin_]
            data.append([arm,bin_,m["n"],value(m["mae"]),value(m["rmse"]),value(m["r2"]),
                         value(m["spearman"]),value(m["coverage_80"]),value(m["mean_width_80"]),m["both_in_window"]])
    d=[]
    for b,ss in r["paired_delta"].items():
        for z,n in ss.items():
            d.append([f"P0−{b}",z,value(n[0]),f"[{n[1]:+.4f},{n[2]:+.4f}]"])
    composition=[]
    for x,m in r["summary"]["P0"].items():
        if x.startswith(("n_elements_","contains_")):
            composition.append([x,m["n"],value(m["mae"]),value(m["coverage_80"])])
    save("property_predictor_audit",f"""
# P28 形成能代理

**P0 通过本轮目标窗门。P3 CHGNet 未通过第二代理门。** P0 是冻结 NequIP OAM-L 加元素参考能。P1 为组成特征 ExtraTrees，P2 另用长度、节点覆盖、边和平移特征。P1/P2 拟合 1,478 个，校准 369 个，统一独立 238 个验证组。P0 在 369+238 个原 CIF 实际单点评价，P26 快照标签逐任务 DFT 可认证为 0。没有读冻结 Test 做阈值或拟合。

P0/P1/P2 在校准组按预测能量区域建立分层 split-conformal 80% 预测区间。目标窗按真实快照值划分，因条件化选择不能把总体 conformal 覆盖保证搬到每个分层。目标窗全宽 0.70 eV/atom，P0 的名义 80% 区间平均宽度 0.783，过窗/不过窗的单条结论仍有不确定性。P0 与简单基线差使用配对组重抽 15,000 次。

{table(["模型","验证分层","n","MAE","RMSE","R²","Spearman","80%覆盖","平均区间宽度","真／预测同窗数"],data)}

{table(["比较","分层","配对 MAE 差","95% CI"],d)}

{table(["P0 组成分层","n","MAE","覆盖"],composition)}

独立模型 P3 使用本地归档 CHGNet 0.3.0 权重。直接能量及用于目标窗的组成参考偏移分开，246 个校准组拟合元素偏移，另 123 个组拟合误差分位数，验证仍为原 238 个。CHGNet 与 OAM-L 架构和权重不同，也共享材料数据库领域，本轮不作为独立真实物性。其验证目标窗 MAE 0.317 eV/atom，高于预写 0.175，故不用于正式属性比较。P0 目标窗 MAE 0.091，较单数预测需同时给区间。P0 未参与 FUDGE 判别器训练，可作独立于该判别器的第二预测路径。MBR 若用 P0 选样，则另需通过门的终点评价器。

[主代理机器指标与全部分层](../data/proxy_audit.json) · [逐项预测](../data/predictor_validation_rows.csv) · [CHGNet 诊断](../data/chgnet_calibration.json) · [CHGNet 权重身份](../data/chgnet_cpu_receipt.json)
""")


def prefix_audit():
    r=read(HERE/"data/prefix_results.json")
    data=[]
    for name,m in r["models"].items():
        for f,mm in m["summary"].items():
            data.append([name,f,mm["n"],*[value(mm[k]) for k in ("mae","nll","brier","ece","coverage_80","sigma","width")]])
    blocks=[]
    for name,g in r["gate"].items():
        for f in ("0.5","0.9"):
            for b,v in g["detail"][f]["comparisons"].items():
                blocks.append([f"{name}−{b}",f,value(v["abs_error"][0]),
                               f"[{v['abs_error'][1]:+.4f},{v['abs_error'][2]:+.4f}]",
                               value(v["brier"][0]),f"[{v['brier'][1]:+.4f},{v['brier'][2]:+.4f}]"])
    base=read(HERE/"data/fudge_unconditional_base/summary.json")
    smoke=read(HERE/"data/fudge_cpu_smoke/evaluation_receipt.json")
    save("fudge_discriminator_results",f"""
# P28 前缀未来判别器

**D2 GRU 通过，D3 冻结 Transformer 线性高斯头未通过。** 所有判别器均以 25/50/75/90% 真前缀和快照形成能拟合，1,478／369／238 结构组拟合/校准/验证，无外部 Alex 或未来 token。观察前缀长度用于概率校准，真实全长只用于离线构造四档，不输入模型、也不参与在线校准索引。

D0 是组成，D1 加已见长度。D2 为词嵌入、单层 GRU、一个高斯均值/尺度输出头，D3 从严格加载的 P27 无监督骨干 LN 取最后一个可见 token 的上下文并训练线性高斯头。各前缀分别输入，CPU 前缀因果检查通过。D2 同一模型的长前缀误差及预估不确定性较低。独立校准组修正尺度，并以残差分位数报告预测区间。Brier 校准的是落入固定窗口的概率。

{table(["模型","前缀","n","MAE","NLL","Brier","ECE","80%覆.","均值σ","平均区间宽"],data)}

{table(["比较","前缀","MAE差","95% CI","Brier差","95% CI"],blocks)}

固定门要求 50% 与 90% 两档都优于 D0/D1 两个对照且覆盖在范围内。D2 两档通过，D3 不准入。离线金标前缀与模型生成的分布不同，在线是否有效由单独端点验证。

P27 无监督权重的独立 CPU 工程抽样中，C0 有 {base['counts']['C0']['reasonable']}/8 合理结构，C2 有 {base['counts']['C2']['reasonable']}/8。α0 参考一致及本轮 8 条 CPU 探针闭合，工程门为 {smoke['engineering_pass']}。P14、P17 M1、P27 各条件臂严格读权重通过，均已有监督条件，因此没有把 D2 边际事件概率直接再乘到这些条件权重上。

[逐组前缀分布与配对区间](../data/prefix_results.json) · [逐前缀预测](../data/prefix_validation_predictions.csv) · [CPU 基权重身份](../data/fudge_unconditional_base/checkpoint_audit.csv) · [CPU 推理回执](../data/fudge_cpu_smoke/evaluation_receipt.json)
""")


def mbr_audit():
    pool=read(HERE/"data/candidate_pool_summary.json")
    m=read(HERE/"data/mbr_summary.json")
    csv=rows(HERE/"data/mbr_sets.csv")
    setup=[]
    for mode,z in pool["groups"].items():
        f=m["cohorts"][mode]
        setup.append([mode,z["raw"],z["graph_pass"],z["geometry_pass"],f["geometry_groups"],
          z["historical_gpu_exposure_rows"],value(z["historical_gpu_seconds_batches_touching_K"]),
          value(z["historical_cpu_request_service_seconds"]),value(f["weighted_ess"]),f["gate"]])
    save("candidate_pool_audit",f"""
# P28 固定候选池

每解码 64 个原请求，冻结 P14 形成能 seed 42，来源为 P17 M0 已有 C0/C2 推理，按原 ID 0–63 一次锁定，不按性质或有效性抽取，不合并两个解码。目标 −1.0 eV/atom。权重、token、首 EOS、CIF、组归属、P0 数值、P3 诊断均留证。CPU 用同权重 teacher-force 含首 EOS 的输出，记录 raw logP 和每 token logP。无 EOS 的记整个 415 窗的 raw logP，保留原始失败。其值不含 top-p/top-k/C2 mask，因此和生成提议概率有区别。

{table(["解码","原请求","原图通过","合理","结构组","历史GPU覆盖请求","历史GPU秒","历史CPU服务秒","概率权重ESS","阶段"],setup)}

历史时间为全部接触到这 64 个输出的四批合计，每批原为 20，惰性复用没有单独 64 请求的 GPU 实测。当前 MATLAB/MLIP 物性无新独立真实标签。结构参考、几何和验收规则不跨解码合并。P0 校准半宽可得，CHGNet 终点评价门未通过，因此不实例化属性风险对照 M2/M7 的正式选择。输出中 P0 身份只作结构选样后描述。

[冻结候选清单](../data/locked_candidate_pool.json) · [追加组身份](../data/mbr_pool_enriched.json) · [来源和预算](../data/candidate_pool_summary.json) · [选择方法](P28_mbr_selection_results.md)
""".replace("MATLAB/MLIP","MLIP"))
    data=[[z["decoder"],z["k"],z["method"],z["group_unique"],z["novel_to_train"],value(z["mean_pair_distance"]),
         value(z["element_jaccard"]),value(z["P0_mae"]),z["P0_hits"],f"{1000*float(z['wall_s']):.3f}"] for z in csv]
    save("mbr_selection_results",f"""
# P28 多样化候选选择

**结构 MBR 只提供固定池探索证据，属性驱动 MBR BLOCKED。** 共 42 组选择，两个固定候选池，各方法同一有效几何筛选、相同 Top k。M0 是固定随机种子，M1 概率排序，M3 是几何候选按收敛/晶格条件质量再组内去重的 Best-of-64，M4 为远点贪心，M5 两版分别为材料结构质量与纯 DMBR，M6 为周期结构 medoids。M2/M7 落在独立代理门之外。结构分量在 M5 权重 λ=0.3，参考项 0.5，纯版保留同一 λ。披露多组目标 k 和算法路径，结果为精确集合统计，单 seed 未做假独立的样本区间。

{table(["解码","k","方法","组唯一","新颖组","结构距离","元素 Jaccard","P0 MAE描述","P0命中","CPU 选择 ms"],data)}

主参考为有效候选的等权结构分布，按原 DMBR 公式避开自比较。softmax(raw logP) 有效样本数约 3，在 25/52 个合理候选上会强烈集中，未用作主选择。C0/C2 的 Top 10，M5 材料版比几何 Best-of-64 的平均结构距离高，但均低于模型概率排序。各选集在两池中均为合理几何与唯一结构，增量主要是内部结构距离，且与优化目标相关。M6 在 C2 部分结合较低 P0 MAE 和较高结构距离，固定池描述不构成独立性质提升，更不足以放行两代理验证。M5 在 C2 Top 10 的选后 P0 MAE 为 1.004，对照 M3 为 0.995。评估端点全部已有，性价比瓶颈是原候选重构，而非毫秒级重排。

[机器选择表及全部 Sample ID](../data/mbr_sets.csv) · [固定池门与计算时间](../data/mbr_summary.json) · [距离矩阵 C0](../data/C0_similarity.npy) · [距离矩阵 C2](../data/C2_similarity.npy)
""")


def unit_mbr():
    sim=np.array([[1,.9,.3,.2],[.9,1,.2,.1],[.3,.2,1,.6],[.2,.1,.6,1.]])
    u=np.full(4,.25)
    expected=mbr_expected(sim,u)
    a=dmbr_greedy(range(4),expected,sim,1,.3)
    assert a==[int(np.argmax(expected))]
    k=2
    x=medoids(sim,u,range(4),k)
    exact=min(float(np.min((1-sim)[list(t)],axis=0)@u) for t in combinations(range(4),k))
    assert abs(float(np.min((1-sim)[x],axis=0)@u)-exact)<1e-12
    g=dmbr_greedy(range(4),expected,sim,k,.3)
    h=dmbr_improve(g,range(4),expected,sim,.3)
    def score(t):
        return expected[t].mean()-.3*sim[t[0],t[1]]
    assert score(h)>=score(g)-1e-12
    print("P28 MBR core toy equal weights, k1, objective preservation, medoid optimal toy PASS")


if __name__=="__main__":
    unit_mbr()
    reaudit()
    property_audit()
    prefix_audit()
    mbr_audit()
    print("CPU stage reports complete")
