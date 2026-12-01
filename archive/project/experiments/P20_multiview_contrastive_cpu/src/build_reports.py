"""Render the quantitative P20 deliverables from complete, frozen outputs."""
import csv
from statistics import mean

from common import DESIGN,HERE,PROPERTIES,load,write

REPORTS=HERE/"reports"
NAMES={
    "C0_frozen_M1":"C0：冻结 M1",
    "token_histogram":"token 直方图",
    "composition_only":"元素计数诊断",
    "C1_augmentation":"C1：双视图性质监督",
    "C2_InfoNCE":"C2：仅 InfoNCE",
    "C3_joint":"C3：性质监督 + InfoNCE",
}


def data(name):
    return load(HERE/"data"/f"{name}.json")


def report(filename,content):
    with (REPORTS/filename).open("x") as dest:
        dest.write("\n".join(content)+"\n")


def fraction(num,den):
    return f"{num:,}/{den:,}（{100*num/den:.2f}%）"


def value(x,precision=3):
    return "未测" if x is None else f"{x:.{precision}f}"


def effect(x,precision=3):
    if x is None:
        return "未测"
    low,high=x["ci95"]
    return f"{x['delta']:+.{precision}f} [{low:+.{precision}f}, {high:+.{precision}f}]"


def mean_key(arm,key):
    values=[row[key] for row in arm]
    return mean(values) if all(x is not None for x in values) else None


def view_report(view,pilot):
    lines=[
        "# 官方增强与重构统计","",
        f"固定 {DESIGN['official_random_view_target']} 个不同官方视图，另记录冻结源字符串，重合时只运行一次重构。"
        "有效数以最大两两匹配集合计，官方候选缺失、图拒绝、三维失败及配对冲突都保留在请求分母。","",
        "| 划分 | 晶体 | 官方不同字符串数 | 完整三阶段终态 | 对源 CIF 认证 | 平均有效视图 | ≥2 | ≥3 | ≥5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train","val","all"):
        v=view[split]
        c=v["counts"]
        lines.append(
            f"| {split} | {v['n']:,} | {c['all_official']:,} | {fraction(c['complete_final'],c['all_official'])} "
            f"| {fraction(c['positive_source'],c['all_official'])} | {v['avg_valid']:.3f} | "+
            " | ".join(fraction(v["coverage"][str(k)],v["n"]) for k in (2,3,5))+" |"
        )
    a=view["all"]
    c=a["counts"]
    vs=100*(c["all_official"]-c["positive_source"])/c["all_official"]
    unqualified=c["all_official"]-sum(int(k)*n for k,n in a["mutually_valid_k"].items())
    edits=a["body_token_edit_distance_official_pairs"]
    tim=a["reconstruction_wall_s_per_view"]
    stages=data("timing_pilot"),data("timing_remaining")
    lines.extend([
        "",f"逐源 CIF 认证失败占 {vs:.2f}%。计入互相匹配额外剔除后，无效视图为 "
        f"{fraction(unqualified,c['all_official'])}。对源 CIF 都通过的 {c['official_matched_pairs_tested']:,} 个官方视图对中，"
        f"{c['official_matched_pairs_but_different']:,} 对彼此未通过。"
        f"这些配对冲突使 {c['official_positive_excluded_by_pair_check']:,} 个视图不进入最终正样本池。"
        f"冻结原字符串单独有 {fraction(c['frozen_source_3d_matches'],a['n'])} 匹配原 CIF。","",
        "## 变体与重复","",
        f"内部序列化尝试 {c['serializer_outputs']:,}。其中重复输出 {c['serializer_duplicates']:,}。"
        f"官方候选 {c['source_same_text']:,} 条与冻结源文本完全相同。"
        f"节点出现位置变化 {c['node_order_changed']:,} 条，边序变化 {c['edge_order_changed']:,} 条。"
        f"以官方再编码为参照，正文长度改变 {c['nonzero_length_change']:,} 条。"
        f"同结构视图的 {edits['n']:,} 个无序文本对的 token 编辑距离平均 {edits['mean']:.2f}，"
        f"中位数 {edits['median']:.0f}，P5–P95 为 {edits['p05']:.0f}–{edits['p95']:.0f}。","",
        f"每晶体的规范化文本计数分布为 {a['canonical_distinct_k']}。"
        "规范化字符串分叉可以发生在本轮已证实的图重编号上。"
        f"不同 Group ID 共用完全相同官方字符串的种类数为 {len(a['official_views_with_exact_strings_shared_by_group'])}。"
        f"图见证通过 {c['explicit_witness']:,}/{c['all_official']:,}。","",
        "## 失败与执行耗时","",
        "| 状态 | 官方案例 |","| --- | ---: |",
    ])
    for label,n in sorted(a["failure_status"].items()):
        lines.append(f"| {label} | {n:,} |")
    lines.extend([
        "",f"先导固定 128 组的平均有效数为 {pilot['all']['avg_valid']:.3f}。"
        f"先导（{stages[0]['workers']} worker）墙钟 {stages[0]['wall_s']:.1f} 秒，"
        f"其余组（{stages[1]['workers']} worker）墙钟 {stages[1]['wall_s']:.1f} 秒。"
        f"单官方视图实际用时均值 {tim['mean']:.2f} 秒，中位数 {tim['median']:.2f} 秒，P95 {tim['p95']:.2f} 秒。"
        "源 CIF 比对和同组端点比对都保留。完整变体覆盖率适用于本地开发集和该物理重构后端。","",
        "[汇总统计](../data/view_statistics.json) · [原始图及文本](../data/encoding.jsonl) · "
        "[先导重构逐条](../data/reconstruction_pilot.jsonl.gz) · [其余重构逐条](../data/reconstruction_remaining.jsonl.gz) · "
        "[正对身份](../data/pair_manifest.json)",
    ])
    report("P20_augmentation_statistics.md",lines)


def aggregate_arm(rows):
    return {k:mean_key(rows,k) for k in ("r1","r5","r10","positive","negative","rank_effective",
        "equivalence_roc_auc","hard_r1","hard_groups","groups")}|{
        "mae":{q:mean([row["mae"][q] for row in rows]) for q in PROPERTIES},
        "cross_view_probe_gap":{q:mean([row["cross_view_probe_gap"][q] for row in rows]) for q in PROPERTIES}
    }


def probe_report(result):
    x=data("embedding_manifest")
    lines=[
        "# Frozen M1 研究与 CPU 线性探针","",
        f"按已验权重 {x['checkpoint_sha256']} 运行联合任务 seed42 M1。原生模型 strict CPU load，"
        f"特征取最终 LN 后、LM Head 前 512 维。缓存 {x['views']:,} 个已过文本、图检查的候选，"
        "只有再经过三维互相匹配的视图可进入任何拟合或检索。为消除外部标签拷贝，"
        "提取时所有结构输入同一形成能、带隙和晶系条件。"
        f"三条长度跨档的独立批推理核对最大误差 {x['batch_vs_single_max_abs']:.3g}。"
        "均值池只用正文。EOS 池取读入首个 EOS 后的状态，窗长不足的结构组从 EOS 分析单独剔除。"
        "未改词表或加 CLS。验证集对本轮投影训练留出，M1 已在历史开发流程使用既定划分。","",
        "## 同预算轻量对照","",
        "同组选择两条完整的认证视图。不同组且不同约化化学式方可成为负样本。"
        "保守排除全部同化学式项以及确切文本冲突。"
        "InfoNCE 对两种检索方向使用同一个 32 维线性投影、单位向量余弦、温度 0.1 和对角正样本。"
        "三组种子、三种训练头全部共享原 M1，各 120 次 AdamW 更新与同组批序列。"
        "C1 仅用训练集标签标准化后的双视图回归。C2 仅用 InfoNCE。"
        "C3 同双视图回归并加入 0.25×InfoNCE。C0 是冻结 M1。三种训练头的输入和曝光相同。"
        "这里的 C0–C3 是探针编号，解码对照另指 P16 的 C0/C2。"
        "另报正文 token 直方图和元素计数的无训练结构区分诊断。"
        "训练后用相同 Ridge 读出预测两项真实性质标签，并只在 val 作评价。","",
    ]
    for pool in ("mean","eos"):
        r=result[pool]
        lines.extend([
            f"## {'正文 Mean' if pool=='mean' else 'EOS'} 池化","",
            f"{r['n_train']:,} 训练、{r['n_val']:,} 留出结构组。结果对可训练头取三种子平均。"
            "R@K 在每组两个方向等权，已按组平均，排序并列按平均秩。",
            "",
            "| 表示 | R@1 % | R@5 % | R@10 % | 正例／负例余弦 | 同元素集合 R@1 % | 结构身份 AUC | 有效秩 | 形成能 MAE | 带隙 MAE |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for label,rows in r["stats"].items():
            a=aggregate_arm(rows)
            lines.append(f"| {NAMES[label]} | {a['r1']:.2f} | {a['r5']:.2f} | {a['r10']:.2f} | "
                         f"{a['positive']:.4f}／{a['negative']:.4f} | {value(a['hard_r1'],2)} | "
                         f"{a['equivalence_roc_auc']:.4f} | {a['rank_effective']:.2f} | "
                         f"{a['mae'][PROPERTIES[0]]:.5f} | {a['mae'][PROPERTIES[1]]:.5f} |")
        subset=r["stats"]["C0_frozen_M1"][0]
        lines.extend([
            "",f"同元素集合异化学式子集有 {subset['hard_groups']} 个查询组和 "
            f"{subset['hard_negative_pairs']} 个有方向的负对。总体负对 {subset['negative_pairs']:,}。"
            "ROC AUC 配对标签为同 Group ID 的认证视图或保守异组负例。"
            "这里的结构身份任务仍可以用化学组成解决，不能据此声称能区分同组成多晶型。",
            "",
            "| 比较 | R@1 pp（95% CI） | 同元素集合 R@1 pp（95% CI） | 形成能 MAE 差 | 带隙 MAE 差 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for comp,contrast in r["contrasts"].items():
            name=" − ".join(NAMES[x] for x in comp.split("_minus_"))
            lines.append("| "+name+" | "+" | ".join(effect(contrast[m],4 if "abs" in m else 2)
                         for m in ("r1","hard_r1","eform_abs","bandgap_abs"))+" |")
        lines.extend([
            "", "同组面板的不同随机头先取均值，再按 Group ID 重抽 10,000 次。"
            "逐种子结果、跨视图读出差、loss、预测和组级身份均有记录。"
            "有效秩取中心化特征协方差特征值归一后的指数熵。", "",
        ])
    lines.extend([
        "C1 是 CPU 线性表示探针中的等曝光增广对照。实际 MatterGPT 的普通随机化 AR 训练仍待对照，"
        "CPU 结果只反映表示读出。更强的验证需要同初始权重、等有效 token、等预算、"
        "相同官方视图与相同 C0/C2 解码规则比较原始 AR、随机视图 AR、随机视图 AR+InfoNCE。"
        "仅 InfoNCE 可作为表示对照，若用于生成须安排相同预算的 AR 适配以及适配对照。"
        "现阶段不存在新生成结果。","",
        "[缓存身份](../data/embedding_manifest.json) · [全部探针指标与区间](../data/probes.json) · "
        "[逐确认组预测](../data/probe_group_results.csv) · [对照实现](../src/run_probe.py)",
    ])
    report("P20_frozen_representation_probe.md",lines)


def decision(view,probe,scale):
    x=probe["mean"]
    comp=x["contrasts"]["C3_joint_minus_C1_augmentation"]
    m3=aggregate_arm(x["stats"]["C3_joint"])
    m1=aggregate_arm(x["stats"]["C1_augmentation"])
    simple=aggregate_arm(x["stats"]["composition_only"])
    prop_ratio={k:m3["mae"][k]/m1["mae"][k]-1 for k in PROPERTIES}
    threshold=DESIGN["probe_property_error_guard_relative"]
    checks={
        "train_multi_coverage":view["train"]["coverage"]["2"]/view["train"]["n"]>=DESIGN["min_multi_train_fraction"],
        "val_multi_coverage":view["val"]["coverage"]["2"]/view["val"]["n"]>=DESIGN["min_multi_val_fraction"],
        "confirmation_size":x["n_val"]>=DESIGN["min_quorum_confirm_groups"],
        "paired_R1_gain_over_C1":comp["r1"]["delta"]>=DESIGN["probe_min_r1_gain_pp"] and comp["r1"]["ci95"][0]>0,
        "3_seed_direction":all(e>0 for e in comp["per_seed_r1"]),
        "noncollapse":all(z["rank_effective"]>=DESIGN["probe_min_effective_rank"] for z in x["stats"]["C3_joint"]),
        "property_guard":all(r<=threshold for r in prop_ratio.values()),
        "structural_increment_beyond_composition":False,
        "dual_target_generation_support_confirmed":False,
    }
    assert len(set(r["reduced_formula"] for r in data("pair_manifest")["val"]))==x["n_val"]
    assert scale["splits"]["train"]["target_support"]["0.35"]["both"]==19
    # Both unmet scientific gates require evidence absent from the frozen validation layout.
    result=dict(status="STOP",checks=checks,property_relative_changes=prop_ratio,
                primary=comp,chemistry_only_r1=simple["r1"],
                same_formula_val_pairs=0,accelerator_hours=0,
                end_to_end_independent_gain_over_AR_augmentation=None)
    write("data/decision.json",result)
    lines=[
        "# P20 结论与全模型放行判断","",
        "**STOP 当前多视图对比学习线。** 本轮的周期图和三维等价审计支持构造有效的正例。"
        "额外收益与条件生成数据支持没有通过总体放行。","",
        "| 判据 | 结果 |","| --- | --- |",
        f"| 每个划分中至少 50% 组有两个认证视图 | train {fraction(view['train']['coverage']['2'],view['train']['n'])}，"
        f"val {fraction(view['val']['coverage']['2'],view['val']['n'])} |",
        f"| 确认 ≥60 个组 | {x['n_val']} 个 |",
        f"| 联合探针比同曝光增广对照 R@1 高至少 5 pp 且 CI 下界>0 | {effect(comp['r1'],2)} pp，"
        +("PASS" if checks["paired_R1_gain_over_C1"] else "FAIL")+" |",
        f"| 三 seed 增益方向一致 | {[round(z,3) for z in comp['per_seed_r1']]} pp |",
        f"| 三 seed 有效秩 ≥4 | {[round(z['rank_effective'],2) for z in x['stats']['C3_joint']]} |",
        f"| 性质留出误差最多增加 5% | 形成能 {100*prop_ratio[PROPERTIES[0]]:+.2f}%，带隙 "
        f"{100*prop_ratio[PROPERTIES[1]]:+.2f}% |",
        f"| 几何身份的额外判别证据 | 未建立。同元素集合子集的结构仍是不同化学式，"
        f"该子集查询组 {int(simple['hard_groups'])}，纯组成 R@1 为 {value(simple['hard_r1'],2)}%。"
        "验证集没有同化学式的不同结构对 |",
        "| 独立的联合性质条件支持 | 当前 ±0.35 目标邻域 train 19 个组、val 6 个组。完整作者 Alex-20 仍未取得 |",
        "| 相比普通随机化增强的生成增益 | 未测。CPU 两臂比较线性投影和标签读出 |",
        "",
        f"全组平均 {view['all']['avg_valid']:.3f} 个认证视图。"
        "这支持接下来把图见证和端点核对用于数据准备，由留存的普通增强进行复用。"
        f"联合探针在正文池的 R@1 {m3['r1']:.2f}%，相对冻结 M1 "
        f"{effect(x['contrasts']['C3_joint_minus_C0_frozen_M1']['r1'],2)} pp。"
        f"元素计数参照 R@1 {simple['r1']:.2f}%。"
        "多个字符串共享同一体系，检索中可仅凭化学身份找回，无从推断端到端属性准确率、结构质量或实际多样性。","",
        "开发数据足以做小规模机制和计算机算法工程检验。下一步优先补齐带源 ID 的标签和几何数据，"
        "然后分别检验 **连续属性／区间编码** 和 **按图闭合难度组织的等曝光课程训练**。"
        "两条候选的归因对象不同，保留共同 C0/C2 和相同的权重、训练计算、数据及评测分母。"
        "它们目前没有完成独立论文创新的证据。","",
        "[数据可靠性](P20_dataset_scale_audit.md) · [重构证据](P20_augmentation_statistics.md) · "
        "[探针结果](P20_frozen_representation_probe.md) · [候选与最低成本](P20_algorithm_candidates.md) · [机器判定](../data/decision.json)",
    ]
    report("P20_decision.md",lines)


def export_table(view,probe,scale):
    rows=[]
    def add(stage,split,arm,metric,n,estimate,unit="",low="",high="",notes=""):
        rows.append([stage,split,arm,metric,n,estimate,low,high,unit,notes])
    for split,x in scale["splits"].items():
        for key,counts in x["target_support"].items():
            for metric in ("eform","band_gap","both"):
                add("dataset_support",split,"frozen",f"{metric}_window_{key}",x["n"],counts[metric],"crystals")
    for split,v in view.items():
        for k,n in v["coverage"].items():
            add("reconstructed_views",split,"official",f"at_least_{k}",v["n"],n,"groups")
        add("reconstructed_views",split,"official","mean_mutually_matching_views",v["n"],v["avg_valid"],"views/group")
        for key,n in v["failure_status"].items():
            add("view_status",split,"official",key,v["counts"]["all_official"],n,"views")
    for pool in ("mean","eos"):
        x=probe[pool]
        for label,arms in x["stats"].items():
            for a in arms:
                arm=label+"/"+str(a["init_seed"])
                for metric in ("r1","r5","r10","positive","negative","positive_minus_negative",
                               "rank_effective","hard_r1","equivalence_roc_auc"):
                    add(pool,"val",arm,metric,a["hard_groups"] if metric=="hard_r1" else a["groups"],
                        a[metric],"percent" if metric.startswith("r") and metric[-1].isdigit() or metric=="hard_r1" else "")
                for k,unit in zip(PROPERTIES,("eV/atom","eV")):
                    for name in ("mae","cross_view_probe_gap"):
                        add(pool,"val",arm,k+"_"+name,a["groups"],a[name][k],unit)
        for arm,a in x["contrasts"].items():
            for key,v in a.items():
                if not isinstance(v,dict):
                    continue
                add(pool,"val",arm,key,v["groups"],v["delta"],"pp" if key in ("r1","hard_r1") else "",
                    low=v["ci95"][0],high=v["ci95"][1],notes="Group ID paired bootstrap of group-mean seed effects")
    with (REPORTS/"P20_experiment_summary.csv").open("x",newline="") as dest:
        w=csv.writer(dest)
        w.writerow(("stage","split","arm","metric","denominator","estimate","ci95_lo","ci95_hi","unit","notes"))
        w.writerows(rows)
    print(f"PASS: {len(rows)} summary metric rows",flush=True)


def main():
    view=data("view_statistics")
    pilot=data("view_statistics_pilot")
    probe=data("probes")
    scale=data("scale_audit")
    view_report(view,pilot)
    probe_report(probe)
    decision(view,probe,scale)
    export_table(view,probe,scale)


if __name__=="__main__":
    main()
