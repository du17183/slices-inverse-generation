"""Generate every P22 result report from immutable CPU outcomes."""
import csv
from statistics import mean

from common import DESIGN,HERE,load,write

REPORT=HERE/"reports"
SEEDS=DESIGN["seeds"]
ARMS=("M0","M1","A0L","A1_MLP","A2_RBF")
LABEL={"M0":"P14 M0 原线性","M1":"P17 M1 原线性","A0L":"同预算仿射残差","A1_MLP":"A1 MLP","A2_RBF":"A2 RBF"}


def data(name):
    return load(HERE/"data"/f"{name}.json")


def report(name,lines):
    (REPORT/f"P22_{name}.md").open("x").write("\n".join(lines)+"\n")


def contrast(stat,ndigits=6):
    return f"{stat['delta']:+.{ndigits}f} [{stat['ci95'][0]:+.{ndigits}f}, {stat['ci95'][1]:+.{ndigits}f}]"


def point_ci(center,interval,precision=5):
    return f"{center:+.{precision}f} [{interval[0]:+.{precision}f}, {interval[1]:+.{precision}f}]"


def adapters(a):
    local=a["point"]["positive_near"]
    v=a["contrasts"]["positive_near"]
    rows=[
        "# CPU 冻结主干的参数匹配比较","",
        f"适配阶段 {a['status']}。九组 CPU 适配器完成。每个 seed 的三臂共用冻结 M1，"
        "一致的正带隙训练组、100 次更新、batch8 和有效 token。"
        "A1/A2 可训练参数约等于 4.1k，差 16。原 M0/M1 同网格参照。"
        "模型状态 SHA、零输入与当前 checkpoint 的等价均核查通过。"
        "该比较只对给定真实晶体判断相邻带隙条件，独立证据限于冻结主干和短程残差适配。","",
        "## 非零带隙主比较","",
        f"±0.175 eV 内共 {local['n']} 个结构组。表中边际是替代条件 NLL 减真实条件 NLL，越高越好。"
        "逐结构先对替代目标求均值，然后对三 seed 等权。95% 区间以 Group ID 配对重抽。"
        "预设门要求三对照的边际增量均 ≥0.001 nat/token、区间下界>0、"
        "真值对相邻条件的胜率高 ≥2 pp，且三 seed 增量均为正。","",
        "| 组 | 真值 NLL | 局部 NLL 边际 | 真值胜率 % | 真值平均排名 | TV | 中心化 logit RMS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        seq=list(local[arm].values())
        vals=[mean(r[p] for r in seq) for p in ("true_nll","margin","win_pp","rank","tv","logit_rms")]
        rows.append(f"| {LABEL[arm]} | "+" | ".join(f"{x:.6f}" for x in vals)+" |")
    rows.extend(["","| A2 减对照 | 局部边际 Δ [95% CI] | 胜率 Δ pp [95% CI] | 真值 NLL Δ [95% CI] | 三 seed 局部边际 Δ |",
                 "| --- | ---: | ---: | ---: | --- |"])
    for arm in ("M1","A0L","A1_MLP","M0"):
        b=v[arm]
        signs=" / ".join(f"{x:+.6f}" for x in b["margin"]["per_seed"].values())
        rows.append(f"| {LABEL[arm]} | {contrast(b['margin'])} | {contrast(b['win_pp'],3)} | "
                    f"{contrast(b['true_nll'])} | {signs} |")
    rows.extend([
        "", "RBF 的局部正增量达不到实用门槛，相对 MLP 和同预算线性对照的区间都跨零。"
        "最终真值 NLL 相对 M1 小幅增加，仍处于预设非劣界内。"
        "M0、M1 的历史训练状态不同，直接把 M0 或 M1 的差称为编码因果效应不成立。"
        "A0L 与 A1 都和 A2 按同样批次、训练步、初值规则、损失及冻结主干比较。","",
        "| 训练 seed | 各可训练臂步数 | 有效 token／臂 | 进入适配的非零训练 Group ID |",
        "| --- | ---: | ---: | ---: |",
    ])
    for s in SEEDS:
        x=[r for r in a["budget"] if r["seed"]==s]
        assert len({(d["steps"],d["tokens"],d["unique_training_groups"]) for d in x})==1
        rows.append(f"| {s} | {x[0]['steps']} | {x[0]['tokens']:,} | {x[0]['unique_training_groups']} |")
    rows.extend(["","[逐结构和种子分数](../data/adapter_group_scores.csv) · "
                 "[配对结果与预算](../data/adapter_comparison.json) · [训练、匹配及冻结](../src/adapters.py)"])
    report("rbf_parameter_matched_comparison",rows)


def response(a):
    out=[
        "# 非零带隙：局部响应和范围护栏","",
        "所有模型沿用 P21 相同原 CIF 组、目标候选值、真实标签条件与晶系输入。"
        "只使用训练支持内的近距、±0.35 及远距对照。记录真实条件 NLL、候选名次、真值排首（允许并列）、"
        "居中 logits 差、TV、JS 与最高概率 token 变化。零输入先核对逐位不变。"
        "带隙标签为任务自身单位 eV。形成能无本轮新增编码实验。","",
        "| 范围 | 结构组 | A2−M1 边际 | A2−MLP 边际 | A2−M1 胜率 pp | A2−MLP 胜率 pp | A2 的 Logit RMS / TV / JS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for group,x in a["point"].items():
        arm=a["contrasts"][group]
        v=[mean(p[k] for p in x["A2_RBF"].values()) for k in ("logit_rms","tv","js")]
        desc=" / ".join(f"{e:.6f}" for e in v)
        out.append(f"| {group} | {x['n']} | {contrast(arm['M1']['margin'])} | "
                   f"{contrast(arm['A1_MLP']['margin'])} | {contrast(arm['M1']['win_pp'],3)} | "
                   f"{contrast(arm['A1_MLP']['win_pp'],3)} | {desc} |")
    out.extend([
        "", "非零近距和中距都未出现可信的 RBF 特异改善。非零远距的区分相对 M1、A0L 和 MLP 明显下降。"
        "零带隙对某些正替代更容易区分，源于正输入响应改变，真值零输入 NLL 与 P21 完全一致。"
        "以上结果不提供结构生成或带隙代理的增益。按门禁不执行 C0/C2 生成。"
        "若有独立新候选，需预先固定解码温度/top-k/top-p/长度、目标、晶系和重构，"
        "分别比较合理结构、唯一、属性命中、代理 MAE、有效产出速度及多样性，含全请求分母与合理分母。"
        "代理属性勿写作 DFT 核验。","",
        "[M1 冻结参照](../../P21_condition_curriculum/reports/P21_condition_response.md) · "
        "[匹配比较](P22_rbf_parameter_matched_comparison.md) · [原输出与辅助结果](../data/adapter_comparison.json)",
    ])
    report("bandgap_local_response",out)


def eos_labels(b,o):
    labels=b["teacher_summary"]
    out=[
        "# 真实 EOS 难度与合法位置的区别","",
        "三份 joint M1 对同一真实 SLICES 做冻结教师强制。头部特征与输出不变。"
        "EOS NLL 是真实首个 EOS 所在位置上的 −log p(EOS)。"
        "EOS margin 为 z(EOS) 减其他词的最大 logit，错误为 EOS 未获 Top‑1。"
        "二元 Brier 用 (p(EOS)−1[真实 EOS])²。"
        "合法前缀若日志实际继续，源 EOS 金标签为 0。"
        "合法与应当结束这两件事分别计算。P22 验证了 P21 的同位置真 EOS NLL 差为 0。","",
        "| 划分 | 实际 EOS 标签 | C2 可结束位置 | 原生图可结束位置 |",
        "| --- | ---: | ---: | ---: |",
    ]
    counts={(x["split"],x["kind"]):x["count"] for x in data("eos_legal_position_counts")}
    for split in ("train","val"):
        out.append(f"| {split} | {counts[split,'true_eos']:,} | {counts[split,'c2_allowed']:,} | {counts[split,'native_allowed']:,} |")
    out.extend(["","## 固定 val 的逐组均值","",
        "| seed | 真 EOS NLL | 真 EOS 错误 % | margin | p(EOS) | 真 EOS Brier | C2 允许错误 % | 原生允许错误 % | 原生允许且真实继续的误报 % |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for s,row in labels.items():
        v={k:x["mean"] for k,x in row["val"].items()}
        out.append(f"| {s} | {v['eos_nll']:.4f} | {100*v['eos_wrong']:.2f} | {v['eos_margin']:.4f} | "
                   f"{v['eos_probability']:.4f} | {v['eos_brier']:.4f} | {100*v['c2_error']:.2f} | "
                   f"{100*v['native_error']:.2f} | {100*v['native_continue_error']:.2f} |")
    x=o["increment"]
    out.extend([
        "", "在线诊断取真实序列上首次出现原生允许终止的前缀，回放只读到该步。"
        "目标是 EOS/continue 对实际金标签的二元 NLL。P18 的这些 val 前缀实际都继续。"
        f"当前图状态相对可见计数的 partial R² 为 {point_ci(x['partial_r2'],x['partial_r2_ci'])}。"
        f"MAE 降幅为 {point_ci(x['delta_mae'],x['delta_mae_ci'])}。"
        "暂时无法为在线终止控制提供支持。完整序列的难度预测仅用于训练样本的离线排序。","",
        "[逐位置真值与合法状态定义](../src/eos_inference.py) · [节点数与 EOS 指标](../data/eos_difficulty.json) · "
        "[首个原生合法前缀](../data/first_native_prefix_online.json)",
    ])
    report("eos_difficulty_analysis",out)


def node_control(b):
    out=[
        "# 节点数控制与闭合信息增量","",
        "E0 使用节点数的样条。E1 增加正文长度、真实边数的样条。"
        "E2 再加元素种数和晶系 one-hot。E3 把闭合特征加入 E2。"
        "固定 25/50/75% 和 EOS 前的可见覆盖、未覆盖节点、分量、见过的部分边、可选端点数、轴与合法终止状态。"
        "整图度／周期分布及日志内的分段可见状态只作为训练样本课程评分资料。"
        "前缀覆盖长度等离线量未注入模型或当作生成可见信息。"
        "E3 图块移除了日志未来到合法 EOS 的距离、本轮总预算余量和重复的规模显式字段。"
        "完整特征名在数据文件。训练样条分位和正则仅用 train，五折 Group ID 内调参，"
        "P22 固定 238 个 val 晶体确认。P21 已使用同一划分，证据尚未外部复验。","",
        "| 种子 | E0/E1/E2/E3 MAE | E0/E1/E2/E3 R² | E0/E1/E2/E3 Spearman | E3 vs E2 partial R² |",
        "| --- | --- | --- | --- | ---: |",
    ]
    x=b["increment"]
    for s,y in b["point_metrics"].items():
        t=[" / ".join(f"{y[k][m]:.4f}" for k in ("E0","E1","E2","E3")) for m in ("mae","r2","spearman")]
        out.append(f"| {s} | "+" | ".join(t)+f" | {x['by_seed'][s]:.5f} |")
    rank=b["stratified_rank"]
    out.extend([
        "",
        f"合并 partial R² **{point_ci(x['partial_r2'],x['partial_r2_ci'])}**。"
        f"真 EOS NLL 的预测 MAE 改善 **{point_ci(x['delta_mae'],x['delta_mae_ci'])}**。"
        "partial R² 指相对 E2 剩余平方误差减少比例，非绝对 R²。"
        "绝对 R² 仍为负，适合检验相对排序与增量。"
        "点估计达到预注册 0.02，95% CI 下界大于零但低于 0.02。"
        f"同节点数下，E3−E2 的预测增量对 E2 误差排名的组内秩相关为 "
        f"{point_ci(rank['rho'],rank['ci95'])}，保留 {rank['n']} 个 val 组。"
        "每一组节点数先标准化秩，再按 Group ID bootstrap 固定秩乘积。"
        "各指标先把同组的三份 seed 误差平均，95% 区间不能推论新训练种子总体。",
        "",
        "| 节点范围 | val 组 | E3 vs E2 partial R² | MAE 改善 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for marker,s in b["by_node"].items():
        out.append(f"| {marker} | {s['n']} | {point_ci(s['partial_r2'],s['partial_r2_ci'])} | "
                   f"{point_ci(s['delta_mae'],s['delta_mae_ci'])} |")
    out.extend([
        "", "分层看正方向较一致，单层 CI 有跨零。11–14 节点组的 partial R² 区间下界大于零。"
        "1–6 节点组的 MAE 点估计略降质。各层区间用于描述，不作为四次独立确认。","",
        "[长表预测](../data/eos_predictors.csv) · [强控制、图字段与每节点分母](../data/eos_difficulty.json) · "
        "[P21 来源](../../P21_condition_curriculum/reports/P21_graph_difficulty_features.md)",
    ])
    report("node_count_control",out)


def stability(b,s):
    out=[
        "# 三种子的难度顺序与等预算日程","",
        "在同一批 238 个固定 val 晶体上比较三种子排序。"
        "Top 20% 按 48 个组计算，重合率为交集除以 48。额外保留 Jaccard。"
        "增量秩定义为 E3 预测减 E2 预测，可减少原节点/长度排序造成的高相关。","",
        "| 顺序 | 种子对 | Spearman | Kendall | Top 20% 重合 | Jaccard |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for tag,value in b["stability"].items():
        for x in value:
            pair="–".join(map(str,x["seed_pair"]))
            out.append(f"| {tag} | {pair} | {x['spearman']:.4f} | {x['kendall']:.4f} | "
                       f"{x['overlap_count']}/48（{100*x['overlap_over_top20']:.1f}%） | {x['jaccard']:.4f} |")
    out.extend([
        "", "EOS 排序离线门 PASS。考虑到图增量并非 EOS 误差绝对校准，本轮只设计固定样本难度课程。"
        "S0 随机批序，S1 按长度，S2 用 train 五折 OOF 的 E3−E2 在等节点数内取百分位。"
        "所有臂共用每轮批多重集。S2 逐位置只在同一粗节点/长度键内调整批序。"
        "第一轮在各键内由易到难。第二轮交错易中难。第三轮共同随机。"
        "各臂尾批同一位置与 15 个样本，其余 batch16。三轮各 357 步，"
        "同一优化器和步号学习率计划。AdamW 初始 5e−5、warmup 25 步、floor 1e−5 尚未实际执行。",
        "",
        "| Seed 42 第 1 轮 | 更新 | 组数 | 有效 token | 补齐后模型 token | 前四分之一批的平均 EOS 残差百分位 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm,series in s["by_seed"]["42"].items():
        x=series[0]
        out.append(f"| {arm} | {x['updates']} | {x['groups']} | {x['effective_tokens']:,} | {x['padded_tokens']:,} | "
                   f"{x['first_quarter_mean_eos_residual_percentile']:.4f} |")
    out.extend([
        "", "三个种子都核对了逐组曝光次数及每轮两个 token 口径。"
        "困难结构仍在每轮完整参与训练。"
        "若另行做训练，应使用相同起点／更新数，先对照 S0/S1 验证真正 EOS NLL 与提前终止率，"
        "再在共同 C0/C2 定量检查合理唯一结构产出、性质命中和多样性。"
        "当前数据还不能证明这种日程提高训练效率或生成质量。","",
        "[排序与区间](../data/eos_difficulty.json) · [三种子日程](../data/eos_curriculum_schedule.json) · "
        "[逐臂资源空跑](../data/eos_curriculum_dry_run.json)",
    ])
    report("seed_stability",out)


def decision(a,b,s):
    values={"RBF":"STOP","target_interval":"延后","EOS_difficulty":"GO",
            "EOS_curriculum":"CONDITIONAL GO"}
    assert a["status"]==values["RBF"] and b["status"]==values["EOS_difficulty"] and s["passed"]
    write("data/decision.json",dict(outcome=values,actual_generation=False,gpu_hours=0,
                                    frozen_adapter_updates=900,full_transformer_trained=False))
    report("decision",[
        "# P22 去留及下一步","",
        "| 研究方向 | 判定 | 依据 |","| --- | --- | --- |",
        "| 非零带隙 RBF Residual | **STOP** | 与原 M1 的局部增量微小，和同预算线性或 MLP 无可信差异，非零远距区分反有退化 |",
        "| 目标区间编码 | **延后** | P21 的形成能区间覆盖证据仍保留，本轮无训练区间收益。带隙需分离零点与连续段 |",
        "| EOS 难度排序 | **GO** | 控制节点、长度、边数、元素种数与晶系后的离线排序证据成立，三种子增量同向且稳定 |",
        "| EOS 课程学习 | **CONDITIONAL GO** | 独立离线门与等预算日程均通过，可进入有界的课程训练验证。尚无训练和生成收益证据 |",
        "",
        "RBF 不优于简单等预算对照，不能归因为非零带隙局部条件改善。本轮不进入生成评价，"
        "未出现可验证的带隙生成误差、性质命中或结构成功率变化。"
        "EOS 的新增特征适用于读取已知完整训练序列的难度打分。首次合法前缀的在线诊断没有可信改善。",
        "",
        "**真正具备下一阶段入口的只有 EOS 专项等曝光课程。** 训练实验应在共同批次集上先比较 S0/S1/S2，"
        "并以 C0/C2 等预算生成的提前 EOS 未覆盖率、合理唯一结构数和多样性作为独立终点。"
        "第二个可保留的方向是形成能区间宽度编码。先验证点路径等价、宽窗对照、宽度消融和独立留出收益，"
        "当前无依据把它直接送入完整模型训练。这两条分别改变样本顺序和条件输入，各自消融。",
        "",
        "现有固定权重与旧结果未改。本轮 CPU 完成真实 100 步小模块试验和 EOS 课程日程空跑。"
        "未使用 GPU、未重新训练 Transformer、未生成或评价材料。test 未用于任何选择。",
        "",
        "[条件比较](P22_rbf_parameter_matched_comparison.md) · [节点控制](P22_node_count_control.md) · "
        "[稳定性和课程](P22_seed_stability.md) · [机器裁决](../data/decision.json)",
    ])


def export(a,b,s,o):
    entries=[]
    def add(route,key,metric,n,value,ci=(None,None)):
        entries.append([route,key,metric,n,value,*ci])
    for name,grid in a["contrasts"].items():
        for arm,row in grid.items():
            for k,d in row.items():
                add("RBF",f"{name}:A2-{arm}",k,d["n"],d["delta"],d["ci95"])
    for name,group in a["point"].items():
        for arm in ARMS:
            for seed,v in group[arm].items():
                for key,x in v.items():
                    add("adapter",f"{name}:{arm}:{seed}",key,group["n"],x)
    for seed,rows in b["point_metrics"].items():
        for met,x in rows.items():
            for k,v in x.items():
                add("EOS_predictor",f"{seed}:{met}",k,b["n_val"],v)
    for group,v in {"all":b["increment"],"online":o["increment"],**b["by_node"]}.items():
        add("EOS_E3_E2",group,"partial_R2",v["n"],v["partial_r2"],v["partial_r2_ci"])
        add("EOS_E3_E2",group,"delta_MAE",v["n"],v["delta_mae"],v["delta_mae_ci"])
    for name,rows in b["stability"].items():
        for r in rows:
            row=":".join(map(str,r["seed_pair"]))
            for k in ("spearman","kendall","overlap_over_top20","jaccard"):
                add("EOS_stability",f"{name}:{row}",k,b["n_val"],r[k])
    for seed,arms in s["by_seed"].items():
        for arm,epoch in arms.items():
            for i,r in enumerate(epoch,1):
                for k,x in r.items():
                    add("curriculum",f"{seed}:{arm}:{i}",k,r["groups"],x)
    with (REPORT/"P22_experiment_summary.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("route","comparison","metric","denominator","estimate","ci95_low","ci95_high"))
        writer.writerows(entries)
    print(f"PASS: quantitative results and {len(entries)} metric rows",flush=True)


if __name__=="__main__":
    a,b,s,o=(data(k) for k in ("adapter_comparison","eos_difficulty","eos_curriculum_dry_run","first_native_prefix_online"))
    adapters(a)
    response(a)
    eos_labels(b,o)
    node_control(b)
    stability(b,s)
    decision(a,b,s)
    export(a,b,s,o)
