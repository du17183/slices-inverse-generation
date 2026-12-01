"""Assemble P21 results and an independently scoped decision for each route."""
import csv
from statistics import mean

from common import DESIGN,HERE,load,write

DIR=HERE/"reports"
SEEDS=DESIGN["seeds"]
PROPS={"eform":"形成能","bandgap":"带隙"}
METRICS={"nll":"正文+EOS NLL","endpoint_error":"端点错误率","tok_error":"正文+EOS Token 错误率",
         "eos_error":"终止词 Top‑1 错误","eos_nll":"终止词 NLL"}


def read(name):
    return load(HERE/"data"/f"{name}.json")


def report(name,text):
    (DIR/f"P21_{name}.md").open("x").write("\n".join(text)+"\n")


def ci(d,k=5):
    e=d["point"]
    l,h=d["ci95"]
    return f"{e:+.{k}f} [{l:+.{k}f}, {h:+.{k}f}]"


def conditions(c,basis):
    result=[
        "# 冻结模型的条件响应","",
        "三份形成能与三份带隙 M1 已严格在 CPU 加载。"
        "每次固定真实晶体 SLICES、晶系与权重，只替换数值条件。"
        "训练支持取 1%–99% 分位，替代值附近 ±0.35 内至少 8 个已知结构。"
        "带隙正值单取分位，零点单列。主结果是按正文+首 EOS 归一化的 NLL，尾部 PAD 排除。"
        "差值为替代减真值，正值代表真条件较优。同组替代条件和三 seed 先等权，"
        "10000 次区间以结构 Group ID 配对重抽。三个训练种子共享评价晶体。",
        "",
        "| 属性 | 有标签 train/val | train 取值范围，零标签 | 进入总体比较 / 238 | 有支持的主要条件范围 |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for t,key in PROPS.items():
        x=basis["stats"][t]
        sup=c[t]["support"]
        n=c[t]["effects"]["all"]["all"]["signed_nll"]["n"]
        result.append(f"| {key} | {x['train']['n']}/{x['val']['n']} | "
                      f"{x['train']['min']:.5f} 到 {x['train']['max']:.5f}，{x['train']['zeros']} 个零值 | "
                      f"{n} | {sup['low']:.5f} 到 {sup['high']:.5f}"+("，另含 0" if t=="bandgap" else "")+" |")
    result.extend([
        "", "总体无训练支持的真值为形成能 4 组、带隙 2 组，逐条件输出保留。"
        "正带隙有效训练组 680，val 为 105。各候选允许性固定后再比较。"
        "真值排名从 1 开始，胜率对平局计半分，近距条件为 ±0.175，中距 ±0.35，"
        "远距为训练端点且与真值至少相隔 0.70。所有评价均留在冻结开发验证集。","",
        "| 属性与样本 | 距离 | 组数 | ΔNLL nat/token [95% CI] | 真值胜率 | 平均名次 ／候选数 | TV | 逐 seed ΔNLL |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for t,k,s in (("eform","形成能","all"),("eform","形成能双侧","two_sided"),
                  ("bandgap","带隙","all"),("bandgap","非零带隙","positive"),("bandgap","零带隙","zero")):
        for family,m in c[t]["effects"][s].items():
            a=m["signed_nll"]
            seeds="/".join(f"{r:+.5f}" for r in a["seed_means"].values())
            result.append(f"| {k} | {family} | {a['n']} | {ci(a)} | {100*m['win']['point']:.1f}% | "
                          f"{m['rank']['point']:.2f} / {m['n_candidates']['point']:.2f} | "
                          f"{m['tv']['point']:.4f} | {seeds} |")
    result.extend(["","## 分布变化和标签距离","","| 属性 | 真值 NLL | 真值排首比例（包含并列） | 中心化 Logits RMS | JS nat | 最高词改变比例 | 似然最佳条件的标签 MAE | 单晶内距离–NLL 相关 |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for t in PROPS:
        m=c[t]["effects"]["all"]["all"]
        result.append(f"| {PROPS[t]} | {m['true_nll']['point']:.5f} | {100*m['true_best']['point']:.2f}% | "
                      f"{m['centered_logit_rms']['point']:.5f} | {m['js']['point']:.5f} | "
                      f"{100*m['argmax_shift']['point']:.2f}% | {m['abs_attr_error_of_mle']['point']:.5f} | "
                      f"{m['within_crystal_distance_nll_corr']['point']:.3f} |")
    result.extend([
        "", "形成能在所有距离、三种子上方向稳定。近距响应虽可辨，但改善幅度低于 "
        "0.005 nat/token 实用门。带隙两侧子集和非零子集在远距可辨。"
        "非零带隙近距无稳定优势，中距三种子点估计均为负；绝对幅度小且区间跨零。"
        "整体带隙均值掩盖了零标签比例及距离不对称。真实条件的优势用配对而非单调性检验。"
        "最后一列先按每晶体计算目标偏离程度与 NLL 的 Spearman 再求均值。"
        "上表的标签 MAE 是在给定真实序列上从候选输入反查条件，和新生成端点的属性误差不同。",
        "", "[原始九模型回执](../logs/inference.log) · [各子组全部指标与区间](../data/condition_response.json) · "
        "[逐结构各 seed 配对](../data/condition_group_summary.csv)",
    ])
    report("condition_response",result)


def length_control(b,h,r):
    out=[
        "# 图难度是否解释长度以外的错误","",
        "三个联合任务 M1 对 1,903 train 和 238 val 的真实序列做前向。"
        "端点位置及真值与 P19 的逐 token 分组吻合。"
        "P0 为正文长度样条，P1 为图字段，P2 为两者。"
        "Ridge 以五折 Group ID 控制选择正则，同一结构三种子先求误差平均再重抽。"
        "教师强制模型的 val 评价固定，训练组的 OOF 表只用于离线难度。"
        "AUC 的正类为训练上四分位确定的高误差定义。EOS Top‑1 直接使用错／对。","",
        "| 误差 | P0/P1/P2 val R² | P0/P1/P2 val MAE | P0/P1/P2 val AUC | P2 vs P0 partial R² | 图增量 vs 长度+节点数+元素数+晶系 |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for k,label in METRICS.items():
        row=b["result"][k]
        vals=[]
        for metric in ("val_r2","val_mae","val_auc"):
            vals.append(" / ".join(f"{mean(row[str(s)][arm][metric] for s in SEEDS):.4f}" for arm in ("P0","P1","P2")))
        out.append(f"| {label} | "+" | ".join(vals)+" | "+ci(row["contrasts"]["P2_vs_P0"],4)+" | "+
                   ci(row["contrasts"]["S2_vs_S0"],4)+" |")
    nll=b["result"]["nll"]["contrasts"]
    rho=b["diagnostics"]["seed_pairs"]
    out.extend([
        "",f"NLL 的 P2−P0 partial R² 三种子分别为 {[round(x,4) for x in nll['P2_vs_P0']['by_seed']]}。"
        f"实际 NLL 难度秩三对 Spearman 为 {[round(x['observed_spearman'],3) for x in rho]}，"
        f"预测秩为 {[round(x['predicted_spearman'],3) for x in rho]}。"
        "P2 在长度之外有明确增量。加强基线后，NLL、端点和总体 Token 错误的增量均不确定。"
        "EOS 错误和 EOS NLL 仍有正向增量。单字段相关和退化字段见原表。","",
        "## 历史生成失败","",
        f"共 {h['n_all']} 条正式记录，其中原始解码 C0 {h['n_c0']} 条。"
        "P15 诊断账本的 900 行与 P14 同请求、同随机流且 token 一致，"
        "当作同一批保留别名。本轮 P15 的 E0 是独立采样，P16 其余约束臂只作分类。"
        f"不同请求出现相同 token 串的哈希种类 {h['replay_overlap']['text_hash_cross_request_collisions']}，"
        "按请求身份保留；比较中排除了算法臂间复用批 RNG。原因分类在已见终点上做，"
        "见过 cap、未覆盖与提前 EOS 可重叠。下表按合理、超上限、可解析未覆盖 EOS、其余的优先级。"
        "P14 文献账本的 127 是 396 个节点覆盖拒绝中的超 cap 数。这里的全请求超 cap 分类分母不同。","",
        "| 原始解码 | 请求 | 合理 | >20 | 可寻址提前 EOS 未覆盖 | 其他解析失败 | 其他几何/图/重构 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for stage in ("P14","P15","P16"):
        x=h["source_counts"][stage+":C0"]
        a=[x.get(y,0) for y in ("REASONABLE","ABOVE_NODE_CAP","EARLY_EOS_UNCOVERED","OTHER_PARSE")]
        num=sum(x.values())
        out.append(f"| {stage} | {num} | "+" | ".join(map(str,a))+f" | {num-sum(a)} |")
    out.extend([
        "", "按 checkpoint 权重与生成批 RNG 分折，外层 GroupKFold、内层选 Logistic 正则，"
        "控制归档来源、任务、训练 seed、目标晶系及最终长度样条。条件数值在同任务内固定，"
        "因此由任务哑变量吸收，不能估计目标变化的效应。固定前 40 个已见 token 提取图状态。"
        "20/40/60 个 token 处到达并仍未结束的分母为 "
        +"/".join(str(h["prefix_coverage"][str(t)]["n"]) for t in (20,40,60))
        +" / 1,260。主分析中的 11 条未到 40 的记录保留在全请求账本。"
        "95% CI 按 75 个原生成批重抽。长度控制属于回顾性关联。","",
        "| 终点 | 事件数 / 1,249 | 长度控制 AUC | 图+元数据 AUC | 长度+图 AUC | ΔAUC [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k,label in (("unreasonable","终态不合理"),("early_eos","可寻址提前 EOS 未覆盖")):
        m=h["metrics"][k]
        out.append(f"| {label} | {m['cases']} | {m['auc']['P0']:.4f} | {m['auc']['P1']:.4f} | "
                   f"{m['auc']['P2']:.4f} | {ci(m['contrast'],4)} |")
    no_len=h["metrics"]["unreasonable"]["diagnostic_without_final_length"]
    out.extend([
        "",f"去掉在线不可得的最终长度，任务与种子基线为 {no_len['P0']:.4f}，加入同前缀图后为 {no_len['P2']:.4f}。"
        "原始结论不能归因于复杂拓扑。作为事后灵敏度，去掉 40 token 时已经超 cap 或不可解析请求，"
        f"保留 {r['n']} 组。只用长度及元数据 AUC {r['levels']['length']:.4f}，"
        f"加简单节点、边数、覆盖和当前部分边为 {r['levels']['length_nodes_edges_coverage']:.4f}，"
        f"加全图快照为 {r['levels']['length_graph']:.4f}。"
        f"全图相对简单计数差 {ci(r['added_over_simple_observations'],4)}。"
        "此结果提示历史预警主要能由已观察的简单状态解释，不能直接转化为课程训练收益。"
        "本轮 RMSE/R² 采用固定集合，bootstrap 表达条件于已训练模型的分组采样不确定度。","",
        "[Ridge 逐组预测](../data/teacher_models_predictions.csv) · [预测与特征分布](../data/teacher_metrics.json) · "
        "[归档计数与分层 AUC](../data/history_metrics.json) · [真实失败逐项](../data/history_features.jsonl) · "
        "[可寻址敏感性](../data/history_addressable_sensitivity.json)",
    ])
    report("length_control_analysis",out)


def curriculum(stats):
    ref=stats["42"]
    rows=[
        "# 等曝光课程日程和算力合同","",
        "路线 B 的课程阶段只做 CPU 日程核对。冻结 train 中每个晶体及序列正文保留。"
        "用同一固定长度桶与随机批内索引形成各 epoch 的相同 batch 多重集。"
        "原正文、首 EOS、变长尾批、步号学习率计划及优化器都不按臂变化。"
        "每个样本在每 epoch 曝光一次。前一轮从易到难重排完整批，第二轮难度四分位交错，"
        "第三轮各臂共同随机顺序。S0 三轮只随机重排相同批。所有负控制与主动处理共用训练 seed。","",
        "| 臂 | 顺序来源 | seed42 首四分之一批的平均正文+EOS 长度 | 同区原子数 |",
        "| --- | --- | ---: | ---: |",
    ]
    names={
        "S0":"同批随机顺序","S1":"正文长度","S2":"训练组 P1 的 OOF 图误差",
        "S3":"长度秩与 OOF 全图相对长度增量秩等权","Snode":"节点数，机制去混淆对照",
    }
    for k,name in names.items():
        x=ref[k][0]
        rows.append(f"| {k} | {name} | {x['mean_top_quarter_length']:.2f} | {x['mean_top_quarter_nodes']:.2f} |")
    x=ref["S0"][0]
    rows.extend([
        "",f"每 seed 每 epoch **{x['updates']} updates、{x['sequence_count']} 组、"
        f"{x['effective_tokens']:,} 有效 token**，三 epoch 总计 357 步。"
        f"seed42 以批内最长正文+EOS 动态补齐时，首轮每臂都为 {x['padded_tokens']:,} 个模型 token；"
        "另外两训练种子在各自日程内也精确相同。若采用全长 415 原生填充，各臂也相同。"
        "实际训练优化器、精度与步号学习率方案尚待冻结。"
        "CPU 核验完整 batch 多重集与每组曝光，未训练 MatterGPT。","",
        "历史外推中，完整图比简易节点／边／覆盖预测的优势未成立。"
        "通用图课程暂缓。独立的候选应收窄到 EOS 困难度，"
        "先用真前缀预报误差的残差检查，比对 Snode 与长度组内随机课程，"
        "确认排序仍有差异且未把节点上限规则当成果。若清楚保留跨度，再单独申请训练。"
        "可证伪主结果以同 Checkpoint、同更新数、共同 C0/C2 的合理且唯一结构产出和早停未覆盖率为准。"
        "训练误差曲线、长度与难度组构成、属性偏移、多样性及服务时间均保留。",
        "", "[各 seed 排程清单](../data/curriculum_plan_dry_run.json) · [同预算审计](../data/curriculum_equal_exposure.json) · "
        "[技术验证](../src/auxiliary_checks.py)",
    ])
    report("curriculum_design",rows)


def decision(c,b,h,r,z):
    checks={
        "eform_all_response":c["eform"]["effects"]["all"]["all"]["signed_nll"]["point"]>=.005,
        "positive_gap_local_stable":False,
        "eform_interval_support":z["intervals"]["eform"]["main_unique_groups"]/1903>=.8,
        "all_gap_interval_support":z["intervals"]["bandgap"]["main_unique_groups"]/1903>=.8,
        "new_encoding_trained_or_validated":False,
        "graph_vs_length":b["result"]["nll"]["contrasts"]["P2_vs_P0"]["ci95"][0]>.02,
        "general_graph_vs_simple":b["result"]["nll"]["contrasts"]["S2_vs_S0"]["ci95"][0]>0,
        "history_vs_length":h["metrics"]["unreasonable"]["contrast"]["ci95"][0]>.02,
        "history_vs_simple_addressable":r["added_over_simple_observations"]["ci95"][0]>0,
        "equal_schedule_exposure":True,
    }
    status={"continuous":"CONDITIONAL GO","interval":"CONDITIONAL GO","graph_difficulty":"CONDITIONAL GO",
            "general_curriculum":"STOP"}
    write("data/decision.json",dict(status=status,checks=checks,full_model_training=False,gpu_hours=0))
    out=[
        "# P21 双路线裁决","",
        "| 方向 | 判定 | 最主要的证据 |","| --- | --- | --- |",
        "| 连续属性编码 | CONDITIONAL GO | 已辨识三种子粗粒度响应。正带隙近距优势未建立，适合先做小型 RBF 接口和同参数 MLP 对照 |",
        "| 目标区间编码 | CONDITIONAL GO | 形成能区间数据构造门通过。带隙零点与非零段需区分，数据覆盖仅支持分段设计 |",
        "| 图闭合难度建模 | CONDITIONAL GO | 长度以外增量成立。强控制后总体 NLL 证据不足，EOS 两项仍有有限增量 |",
        "| 通用图难度课程 | STOP 当前方案 | 等曝光可实现，但在可寻址历史前缀上，完整图预测未超过简单计数。在证实 EOS 特定难度前暂停训练 |",
        "",
        "## 两条独立的下一步",
        "",
        "1. **非零带隙的局部连续条件。** 保留原线性前缀，首先比较常数预算的 RBF 残差、非线性 MLP 和原线性。"
        "只在有标签覆盖的真值邻域和三种子上检查 NLL 与真假区分，并保留零值和远值护栏。"
        "Fourier 在当前冻结响应和未训练特征证据下不值得直接投入正式训练。"
        "区间宽度的第一项工程验证可先用形成能，保持宽度零的原接口。"
        "A 暂不进入完整模型 GPU Pilot，独立小模块结果仍缺。",
        "2. **EOS 专项的、按规模控制的难度。** 先固定更强简单基线，量化 EOS 误差残差能否稳定地识别困难样本。"
        "若确有增量，只推进 EOS 学习难度的排序验证，对照等曝光、节点数、长度、同冻结解码。"
        "通用图复杂度课程暂不进入 GPU Pilot。每条路线各自消融，不混用条件编码与数据排序。",
        "",
        "本轮的条件似然证据只来自冻结模型和真实序列。误差、结构回溯和课程日志只建立受控关联。"
        "所有保持的历史记录均复核，test 不用于参数选择。没有改动模型、词表和 C0/C2。",
        "",
        "[条件](P21_condition_response.md) · [区间](P21_interval_encoding_design.md) · "
        "[图与历史失败](P21_length_control_analysis.md) · [课程](P21_curriculum_design.md) · [机器判定](../data/decision.json)",
    ]
    report("decision",out)


def table(c,b,h,r,z):
    output=[]
    def add(route,comparison,metric,n,point,ci=(None,None)):
        output.append([route,comparison,metric,n,point,*ci])
    for t in PROPS:
        for group,s in c[t]["effects"].items():
            for family,metrics in s.items():
                for name,v in metrics.items():
                    add("A_response",f"{t}:{group}:{family}",name,v["n"],v["point"],v["ci95"])
        for width,x in z["intervals"][t]["by_width"].items():
            add("A_intervals",f"{t}:{width}","distinct_training_groups",1903,x["distinct_groups"])
    for m,row in b["result"].items():
        for key,ctr in row["contrasts"].items():
            add("B_teacher",m+":"+key,"partial_r2",ctr["n"],ctr["point"],ctr["ci95"])
        for s in SEEDS:
            for name,arm in row[str(s)].items():
                for key in ("val_r2","val_mae","val_auc","cv_train_r2","cv_train_mae"):
                    add("B_teacher",f"{m}:{s}:{name}",key,238 if key.startswith("val") else 1903,arm[key])
    for endpoint,v in h["metrics"].items():
        for method,roc in v["auc"].items():
            add("B_history",f"{endpoint}:{method}","AUC",v["n"],roc)
        e=v["contrast"]
        add("B_history",endpoint,"delta_AUC",v["n"],e["point"],e["ci95"])
    e=r["added_over_simple_observations"]
    add("B_history","addressable","delta_AUC_vs_simple",r["n"],e["point"],e["ci95"])
    with (DIR/"P21_experiment_summary.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(("route","comparison","metric","denominator","estimate","ci95_low","ci95_high"))
        w.writerows(output)
    print(f"PASS: reports and {len(output)} quantitative rows",flush=True)


if __name__=="__main__":
    c,b,h,r,z=(read(x) for x in ("condition_response","teacher_metrics","history_metrics",
                                  "history_addressable_sensitivity","encoding_and_intervals"))
    conditions(c,z)
    length_control(b,h,r)
    curriculum(read("curriculum_equal_exposure"))
    decision(c,b,h,r,z)
    table(c,b,h,r,z)
