"""Render the evidence reports from archived P40 outputs."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]
REPORTS = HERE / "reports"


def load(name):
    return json.loads((HERE / "data" / f"{name}.json").read_text())


def records(name):
    with (HERE / "data" / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def emit(name, text):
    (REPORTS / f"P40_{name}.md").write_text(text.strip() + "\n")


def bracket(values):
    return "[" + ", ".join(f"{x:.4f}" for x in values) + "]"


def est(v):
    return "无法核查" if not v["n"] else f'{v["point"]:+.4f} {bracket(v["ci"])}，n={v["n"]}'


B, D, G, T, H, R = [load(k) for k in ("input_design", "condition_data_analysis", "generation_response",
                                        "teacher_summary", "gpu_held", "reconstruction_receipt")]
cases = {"T20": "-2.0", "T15": "-1.5", "T10": "-1.0", "T05": "-0.5", "mean": "训练均值", "zero": "原始数值 0"}
layers = records("teacher_layers")
metrics = records("teacher_metrics")
ll = records("teacher_likelihood")
model = "../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
frozen = load("frozen_inputs")
ckpt_rows = "\n".join(f'- {row["path"]} · {row["sha256"]}' for row in frozen["checkpoints"].values())
layerrows = []
for tag in ("prop0", "prop1", "prop2", "prop3", "prop4", "prop5", "prop6", "prop7", "prop8", "sym8", "fusion", "head_input"):
    rr = {x["metric"]: float(x["mean"]) for x in layers
          if (x["kind"], x["a"], x["b"], x["position"], x["layer"]) == ("raw","T05","T20","middle",tag)}
    layerrows.append("| " + tag + " | " + " | ".join(f"{rr[k]:.4f}" for k in ("L2", "RMSdiff", "cosine", "hidden_RMS", "relative_RMS")) + " |")
metricrows = []
for role in ("ALL","Node","U","V","periodic","EOS","Header"):
    rr = {x["metric"]: float(x["mean"]) for x in metrics
          if (x["kind"], x["a"], x["b"], x["event"]) == ("raw","T05","T20",role)}
    metricrows.append("| "+role+" | "+" | ".join(f"{rr[k]:.4f}" for k in ("logit_rms","kl_left_to_right","symmetric_kl","JSD","TV","top1_change","top5_jaccard"))+" |")

emit("condition_path_audit",f"""
# P40 MatterGPT 条件路径

【已直接核查】固定源码 SLICES v4.0.2 Git 94ef8e079b69c37138159805e3c701b8df87a5d7。词表 183，窗口 415，通道宽 512，每流 8 层、8 头，采用 Pre-LN 因果自注意力、带残差的 4 倍宽 GELU FFN。首部条件是内存中的向量，无独立词表 ID。 [Embedding 与网络]({model}/model.py#L186-L205) · [Attention 与 FFN]({model}/model.py#L135-L178) · [双流前向与交叉熵]({model}/model.py#L268-L328) · [原生采样]({model}/model.py#L330)

~~~mermaid
flowchart LR
  X[SLICES IDs] --> E[Token + 位置 + Type 1]
  P[形成能数值] --> LP[Linear 1→512 + Type 0]
  S[晶系 one-hot] --> LS[Linear 7→512 + Type 2]
  LP --> A[前插属性向量 · 8 层因果 Transformer]
  E --> A
  LS --> C[前插晶系向量 · 8 层因果 Transformer]
  E --> C
  A --> F[通道拼接 · Linear 1024→512]
  C --> F
  F --> H[LayerNorm · 183 类 LM Head]
  H --> O[去掉条件位置 · next-token CE / 固定解码]
~~~

属性输入为 p=W_E E+b_E+e₀，晶系输入为 s=W_S onehot(S)+b_S+e₂。普通 token 通过因果注意力读到前插向量。P40 用历史 P30 KV 续写，两个流均保留条件首位置。CPU 比较原生 logits 的最大绝对差为 3.815e−6，晶系流逐位不变。原作者重算式采样也保留条件。 [CPU 合同](../data/cpu_gate.json) · [诊断实现](../src/core40.py)

| 事项 | 原生 P14/P30 eform seed42 | P27 T0 seed42 辅助诊断 |
|---|---|---|
| 训练与推理值 | FP32 原 eV/atom | FP32 (E−μ)/σ，μ=−1.203726206、σ=1.047674895 |
| 训练记录 | 历史 1,903 行，均值 −1.219290501 | 去重隔离 1,847 组 |
| min–max 与截断 | 无 | z-score，无 min–max 截断 |
| 缺失与批对齐 | 原生没有学习过的缺条件哨兵。P40 拒绝非有限值，按 ID 绑定属性、晶系、Token | Train 拟合转换，推理沿用。两个权重严禁混用输入口径 |
| CE 截止 | 原生 CE 包含传入的 PAD。P40 教师统计截至首 EOS | 训练中首 EOS 后置 −100。P40 同口径读出 |
| 零的含义 | 原始数值 0，训练中 3 例，仍产生仿射条件向量 | z=0 为训练均值，条件向量仍在 |

【已直接核查】覆盖路径未发现归一化错误。若 z=(E−μ)/σ，则 W'=σW、b'=b+μW 与原仿射相同。真权重 CPU 最大 logit 差 3.815e−6。冻结的线性重参数化即数值对照，未训练新的编码器。 [Dataset]({model}/dataset.py) · [原始训练]({model}/train.py) · [P27 z-score 与 mask](../../P27_pretrain_transfer/src/model27.py#L62-L85)

## 相同真实前缀比较 −0.5 与 −2.0

中部普通 token 隐藏统计，按 64 个验证结构平均。全部位置（条件、BOS、各四分位、末位及事件）和重抽区间已保存。

| 层 | L2 | 差 RMS | cosine | 两目标平均 RMS | 相对 RMS 差 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(layerrows)}

| 事件 | logits 差 RMS | KL 高→低 | 对称 KL | JSD | 概率 TV | top-1 改变率 | top-5 Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(metricrows)}

【由数据推断】普通 Token 的直接输入相同。条件影响在第一层注意力后可见，属性流中部 RMS 差自第 1 层约 .085 增至第 8 层约 .593。晶系负对照对该干预不变。融合与归一化后度量尺度改变，但输出差异依旧可辨。本实验未观察到逐层遗忘。元素事件反应远强于端点与周期边。 [逐层与余弦](../data/teacher_layers.csv) · [概率](../data/teacher_metrics.csv) · [消融及生成](P40_counterfactual_condition_analysis.md)

## 固定权重身份

{ckpt_rows}
""")

quant = []
for tag in ("raw", "standardized"):
    row = B["support"][tag]
    quant.append("| " + tag + f' | {row["n"]} | {row["minimum"]:.4f}–{row["maximum"]:.4f} | ' +
                 " | ".join(f"{v:.4f}" for v in row["quantiles"]) + " |")
reg = []
for k, v in D["regression"].items():
    reg.append(f'| {k} | {v["mae"]:.4f} | {v["spearman"]:.4f} | {v["train_chemical_system_oof"]["mae"]:.4f} |')
windows = []
for tag in ("whole","T20","T15","T10","T05"):
    r = D["proxy"][tag]
    windows.append(f'| {cases.get(tag,"全验证集")} | {r["P0"]["n"]} | {r["mean"]["mae"]:.4f} | {r["P1"]["mae"]:.4f} | {r["P0"]["mae"]:.4f} | {r["P0"]["spearman"]:.3f} |')
band = ["| 区间 eV/atom | 组数 | 节点中位 | 长度中位 | 最多晶系及个数 |", "|---|---:|---:|---:|---|"]
for v in D["bands"]:
    s = max(v["systems"],key=v["systems"].get)
    band.append(f'| [{v["lower"]},{v["upper"]}) | {v["n"]} | {v["median_nodes"]:g} | {v["median_length"]:g} | {s} ({v["systems"][s]}) |')
hist = "\n".join(f'{v["lower"]:>4g} 至 {v["upper"]:<4g} {"█" * max(1, round(v["n"]/16))} {v["n"]}' for v in D["bands"])
same = load("same_family_plan_control")
plan = "\n".join(f'| {k} | {v["baseline"]["nll"]:.4f}→{v["conditional"]["nll"]:.4f} | {v["nll_delta"]:+.4f} {bracket(v["paired_ci"])} | {v["baseline"]["brier"]:.4f}→{v["conditional"]["brier"]:.4f} |'
                 for k,v in D["plan"].items())
emit("condition_data_audit",f"""
# P40 形成能数据与代理有效域

【已直接核查】P26 固定快照经 P27 的身份锁得到 Train 1,847／Validation 238。历史原生训练支持另从 1,903 行原 CSV 计算。四个目标 ±.175 eV/atom 的历史训练数 134/103/163/471，认证训练数 124/101/162/467，均过 35 支持门。细到晶系较稀疏，例如 −1.0 邻域认证 Train 无 triclinic。 [逐目标晶系](../data/condition_data_analysis.json) · [分位数](../data/input_design.json)

| 样本 | n | min–max | P1 | P5 | P10 | P25 | P50 | P75 | P90 | P95 | P99 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(quant)}

{chr(10).join(band)}

~~~text
每块约 16 组
{hist}
~~~

全量柱频、每区间化学系统、晶系、节点与长度见机器表。Train 1,714 个化学系统中 1,602 个单例。节点数与形成能 Spearman −.449，序列长度 −.028，边数 +.001。边数/长度的 kNN MI 约 .236/.256 nat、置换零分布 95 分位 .027/.020。高基数离散 MI 在稀疏下仅作描述。 [特征行](../data/data_features.csv) · [置换与组审计](../data/condition_data_analysis.json)

| 仅 Train 拟合 ExtraTrees 特征 | Validation MAE | Validation Spearman | Train 按化学系统五折 OOF MAE |
|---|---:|---:|---:|
{chr(10).join(reg)}

【由数据推断】加入拓扑后对组成、晶系与尺寸基线的 MAE 差 −.0039 eV/atom，按化学系统重抽 95% CI [−.0207,+.0132]。固定配方与晶系仅余 12 组、25 条，组内秩相关 .087 [−.565,+.697]。238 个 Validation 含 237 个化学系统，214 个未出现在 Train。本设计无力排除同配方结构效应。

| 代理验证窗 ±.35 | n | Train 均值 MAE | 冻结 P1 组成 MAE | 冻结 P0 MAE | P0 Spearman |
|---|---:|---:|---:|---:|---:|
{chr(10).join(windows)}

P0 为 P28 NequIP-OAM-L 形成能代理，全验证集均值偏差 +.179 eV/atom。两个负端窗口的 P0 MAE 为 .398/.308 eV/atom 且排序较弱，生成数据还存在域迁移风险。P1 是冻结的组成 ExtraTrees。 [P28](../../P28_fudge_mbr/reports/P28_decision.md#L3-L14) · [代理复算](../data/condition_data_analysis.json)

| 计划任务 | 仅晶系→条件+晶系 NLL | 配对差及 95% CI | Brier |
|---|---:|---:|---:|
{plan}

节点桶 ≤6/7–11/12–16/≥17，每节点边数阈值 3/4/5。预先指定的对照为仅晶系经验分布（拉普拉斯平滑），新头为连续条件+晶系逻辑回归。比较也含模型族差异，仍需等容量仅晶系头复核。边际分数不证明联合计划或终点收益。 [逐组计划预测](../data/heldout_coarse_plan_predictions.csv) · [预设准入](../config/analysis_thresholds.md)

【已直接核查】补做同模型族探索性对照。两个多项逻辑头用相同特征维数和正则，对照的能量列恒零。节点 NLL 差 {same["n_bin"]["delta"]:+.4f} {bracket(same["n_bin"]["ci"])}，边密度 {same["edge_bin"]["delta"]:+.4f} {bracket(same["edge_bin"]["ci"])}。两项 Brier 同向。预设联合门不变。 [同族对照](../data/same_family_plan_control.json) · [代码](../src/plan_control40.py)

【已直接核查】2,085 组有固定快照 SLICES、CIF 与数值对账，精确字符串标签冲突 0。原始计算任务级方法、版本和多个上游来源的一致性仍未核查。P26 旧 Alex 带隙 9,213 组冲突，源 CIF 与任务未闭合。P40 未用该数据。联合窗口为形成能 −1±.35 且带隙 2.0±.35，Train 18、Validation 6，零带隙 1,200/133。 [来源边界](../../P26_dataset_reconstruction/reports/P26_bandgap_conflict_analysis.md#L3-L21) · [联合窗口](../data/condition_data_analysis.json)
""")

rows=[]
with (REPORTS/"P40_experiment_summary.csv").open("w",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(("decoder","condition","request_n","syntax_n","reconstructed_n","reasonable_n","unique_n",
                     "p0_scored_n","p0_hit_n","p0_hit_all","p0_hit_scored","p0_mean","p0_mae","p1_mean","p1_mae","constant_mae",
                     "gpu_seconds","physical_batch_forwards","cpu_pipeline_wall_seconds","geom_mean","unique_per_minute"))
    for mode in ("C0","C2"):
        for tag,label in cases.items():
            x=G["summary"][f"{mode}:{tag}"]; t=G["throughput"][f"{mode}:{tag}"]
            writer.writerow((mode,tag,128,x["syntax"],x["reconstructed"],x["reasonable"],x["unique"],x["n_scored"],
                             x["p0_hit"],x["p0_hit"]/128,x["p0_hit"]/x["n_scored"],x["p0_mean"],x["p0_mae"],x["p1_mean"],
                             x["p1_mae"],x["mean_constant_mae"],t["gpu_s"],t["gpu_forwards"],t["cpu_wall_s"],x["geo"],t["unique_per_minute"]))
            rows.append(f'| {mode} | {label} | {x["syntax"]} | {x["reasonable"]} | {x["unique"]} | {x["p0_mean"]:.3f} | {x["p1_mean"]:.3f} | {x["p0_mae"]:.3f} | {x["p0_hit"]}/128 · {x["p0_hit"]}/{x["n_scored"]} |')
p_rows=[]
for k,v in G["pairs"].items():
    p_rows.append(f'| {k} | {v["string_same"]}/{v["both_readable"]} | {v["structure_same"]}/{v["both_reasonable"]} | {v["same_formula"]} | {v["composition_JS_distance"]:.3f} | {v["crystal_system_JS_distance"]:.3f} | {v["nearest_crosspool"]:.3f} | {est(v["p0"])} |')
a_rows=[]
for mode, arms in G["ablations"].items():
    for tag,v in arms.items():
        a_rows.append(f'| {mode} | {tag} | {v["reasonable"]}/128 | {v["p0_mae"]:.3f} | {v["hits"]}/128 · {v["hits"]}/{v["scored"]} |')
srows = []
for t in T:
    srows.append(f'| {t["which"]} | {t["n"]} | {t["near_minus_far"]["mean"]:+.4f} {bracket(t["near_minus_far"]["ci"])} | {t["true_minus_shuffled"]["mean"]:+.4f} {bracket(t["true_minus_shuffled"]["ci"])} | {t["property_loglikelihood_order_rho"]:.3f} |')
emit("counterfactual_condition_analysis",f"""
# P40 同前缀与同随机流条件干预

【已直接核查】教师强制使用相同真实 SLICES、晶系和首 EOS，每模型 64 个验证组，形成能秩分层抽取。这是每 Token 平均对数似然差，按组重抽，两个权重不合并。

| 权重 | 结构 | 近目标−远目标 | 真值−同批交换 | 极端目标偏好与真能量秩相关 |
|---|---:|---:|---:|---:|
{chr(10).join(srows)}

每个结构的总序列 log likelihood 和长度归一值均保存，含元素、两个端点、周期、EOS、头部。真条件、四个支持目标、同批无重复置换、模型空间零和实际训练均值均前向。 [总序列与事件](../data/teacher_likelihood.csv) · [每组配对](../data/teacher_per_row.csv) · [前向证据](../data/teacher_probe_receipt.json)

## 自由生成

固定原生 seed42 权重、晶系、BOS、温度 .9、Top-k 50、Top-p .9。每请求每位置均匀数在所有单元复用，保持各臂边际。语法/合理/唯一的分母均为 128，失败记录保留。MAE 仅可评估端点。代理命中为绝对误差≤.35 eV/atom。

| 解码 | 实际目标 eV/atom | 语法 | 合理 | 合理唯一 | P0 均值 | P1 均值 | P0 MAE | P0 命中全请求及可评估 |
|---|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

| 成对差（前者减后者） | 同串 / 双可读 | 三维等价 / 双合理 | 同约简配方 | 组成 JS 距离 | 后验晶系 JS 距离 | 双向最近邻 | P0 差及 95% CI |
|---|---|---|---:|---:|---:|---:|---|
{chr(10).join(p_rows)}

三维等价使用约简配方预过滤和双向 StructureMatcher（ltol=.2、stol=.3、角容差 5°）；几何距离沿用 P38，包含组成/晶格/周期距离等特征。配对极端双合理 C0 为 16/128，C2 为 70/128。高目标全请求合理率分别少 11.72 pp 与 23.44 pp。区间以 18 个完整随机块和固定剩余 2 条作 10,000 次成对重抽，以该单权重、该耦合为条件。

| 极端目标差（高−低） | C0 | C2 |
|---|---|---|
| P0 代理 | {est(G["pairs"]["C0_T05_minus_T20"]["p0"])} | {est(G["pairs"]["C2_T05_minus_T20"]["p0"])} |
| 冻结组成 P1 | {est(G["pairs"]["C0_T05_minus_T20"]["p1"])} | {est(G["pairs"]["C2_T05_minus_T20"]["p1"])} |
| P0−P1 | {est(G["pairs"]["C0_T05_minus_T20"]["residual"])} | {est(G["pairs"]["C2_T05_minus_T20"]["residual"])} |

四级斜率在 C2 为 P0 +.858、P1 +1.136、残差 −.279 [−.428,−.134]，至少二级可评估 122 条、四级全可评估 52 条。两极端无同配方配对。残差受代理误差与组成模型不完备影响，不能解释成几何的因果量。预设 P0 幅度门通过，P0−P1 同向门失败。

## 消融对照

四个名义目标均衡分给 128 个已执行请求。每请求从它实际生成过的完整条件矩阵取对应端点，保留名义目标作评分。训练均值、原始数值零、按块确定的无固定点目标置换均不新增模型调用。简单线性编码对照为原模型的仿射等价检验。

| 解码 | 实际输入 | 合理 | P0 MAE | 命中全请求及可评估 |
|---|---|---:|---:|---|
{chr(10).join(a_rows)}

【由数据推断】干预改变了模型偏好、序列、重构终点和代理分布。其中有明显组成迁移。当前未得到组成之外的结构级形成能控制证据。 [全请求](../data/all_request_outcomes.csv) · [全部配对、几何与四级响应](../data/generation_response.json) · [预设门](../config/design.md)
""")

long = []
for k in ("raw","standardized"):
    rs = sorted((r for r in ll if r["kind"]==k and r["case"]=="truth" and r["role"]=="ALL"),
                key=lambda r:int(r["positions"]))
    eos = {r["group"]: float(r["mean_logp"]) for r in ll if r["kind"]==k and r["case"]=="truth" and r["role"]=="EOS"}
    for q in range(4):
        qq = rs[q*16:(q+1)*16]
        ln = [int(r["positions"]) for r in qq]
        ev = [-eos[r["group"]] for r in qq if r["group"] in eos]
        long.append(f'| {k} | {q+1} | {min(ln)}–{max(ln)} | {-mean(float(r["mean_logp"]) for r in qq):.3f} | {mean(ev):.3f} |')
cost = []
for mode in ("C0","C2"):
    xs=[v for k,v in G["throughput"].items() if k.startswith(mode+":")]
    sr=[v for k,v in G["summary"].items() if k.startswith(mode+":")]
    unique=sum(x["unique"] for x in sr)
    gp=sum(x["gpu_s"] for x in xs); cpu=sum(x["cpu_wall_s"] for x in xs)
    geom=sum(x["matching_s"] for x in xs)
    cost.append(f'| {mode} | 768 | {sum(x["reasonable"] for x in sr)} | {unique} | {gp:.2f} | {cpu:.2f} | {sum(x["cpu_parser_s"] for x in xs):.2f} | {sum(x["ciftask_service_s"] for x in xs):.2f} | {geom:.2f} | {60*unique/(gp+cpu+geom):.2f} |')
emit("frozen_model_diagnostic",f"""
# P40 冻结前向、长序列及计算成本

【已直接核查】H20 GPU3 UUID {H["uuid"]}，持卡 {H["held_s"]:.3f} 秒，{H["gpu_h"]:.6f} GPU·h，退出码 0。两权重各 64 个结构的教师强制各八种条件，16 个结构批，共 128 次物理模型前向。另以原生权重完成 1,536 条生成，活跃段 201.864 秒，38,381 次物理批 next-token forward。CPU 24 workers 固定 P30 后端实际总墙 {R["stage_wall"]:.2f} 秒，含调度与批间开销。

| 解码 | 请求 | 合理 | 每条件去重后唯一之和 | 生成 GPU 秒 | 24-worker 批墙秒之和 | CPU 解析 service 秒 | CIF/代理 service 秒 | 匹配秒 | 唯一/比较口径分钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(cost)}

速率以生成活跃时间、CPU 单元批墙和匹配计时求和，未计冷启动、跨批调度部分、其余 CPU 分析。串行 service 不等于 CPU 并行墙钟，不能据本表追溯更改 P16/P30 吞吐门。 [GPU 账本](../data/gpu_held.json) · [生成批计数](../data/generation_gpu_receipt.json) · [CPU 计时](../data/reconstruction_receipt.json) · [资源释放](../logs/processes_after.csv)

## 长度与终止

每个模型 64 个验证结构，按真实被预测长度排序，每四分位 16 条。正文加首 EOS 报每 Token NLL，EOS 报单位置 NLL。组间长度与节点、边、元素同变，仅探索。

| 权重 | 长度四分位 | 预测位置范围 | NLL/token | EOS NLL |
|---|---:|---|---:|---:|
{chr(10).join(long)}

【由数据推断】长序列有更多端点和闭合负担。P22 的闭合特征在控制长度、节点后对 EOS 难度有有限增量，partial R² .0266，绝对 R² 仍为负。后续课程未放行。本轮不足以要求改长上下文、换 Tokenizer 或重训。 [EOS 难度](../../P30_constrained_curriculum/reports/P30_eos_difficulty_audit.md#L3-L9) · [序列似然](../data/teacher_likelihood.csv)

归档包含原始字符串、解析/重构错误和端点，隐藏状态与未截断 logits 有 NPZ 身份与位置定位。CPU 两次初始数据审计错误（字段和常量相关）有记录，修正阶段未重跑 GPU。 [全请求](../data/all_request_outcomes.csv) · [张量清单](../data/teacher_probe_receipt.json) · [日志](../logs/)
""")
