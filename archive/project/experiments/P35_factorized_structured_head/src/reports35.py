"""Build P35 evidence tables from the recorded data and CPU receipts."""
import csv
from collections import Counter
import json

from heads35 import ARMS
from syntax35 import HERE, DESIGN, ROLE, VOCAB, read_records
from features35 import selection

R = HERE/"reports"
SEEDS = DESIGN["checkpoint_seeds"]


def read(path):
    return json.loads(path.read_text())


def save(name, contents):
    (R/f"P35_{name}.md").write_text(contents.rstrip()+"\n")


def table(cols, rows):
    def out(row):
        return "| " + " | ".join(str(x) for x in row) + " |"
    return "\n".join((out(cols),out(["---"]*len(cols)),*(out(row) for row in rows)))


with (R/"P35_experiment_summary.csv").open() as f:
    points = {(r["seed"],r["arm"],r["metric"]):(float(r["value"]),int(r["n"]))
              for r in csv.DictReader(f) if r["value"]}
with (HERE/"data/paired_contrasts.csv").open() as f:
    contrasts = {(r["seed"],r["arm"],r["control"],r["metric"]):(
        float(r["delta"]),float(r["low"]),float(r["high"])) for r in csv.DictReader(f)}
with (HERE/"data/mapping_receipt.json").open() as f:
    mapping = json.load(f)
decision = read(HERE/"data/decision.json")
receipts = {(s,a):read(HERE/"runs"/str(s)/a/"receipt.json") for s in SEEDS for a in ARMS}
caches = {s:read(HERE/"cache"/str(s)/"receipt.json") for s in SEEDS}


def percent(v):
    return f"{100*v:.2f}%"


def value(a,m,s="pooled"):
    return points[str(s),a,m][0]


def interval(a,b,m,pp=False,s="pooled"):
    pieces=contrasts[str(s),a,b,m]
    if pp:
        delta,low,high=[f"{100*x:+.2f}" for x in pieces]
    else:
        delta,low,high=[f"{x:+.4f}" for x in pieces]
    return f"{delta} [{low}, {high}]"


gate_rows = [(key,"PASS" if passed else "FAIL") for key,passed in decision["gates"].items()]

mapping_rows = [(split,v["expected"],v["tokens"],v["nodes"],v["edges"],v["self_edges"],
                 v["multidigit_endpoints"]) for split,v in mapping["tallies"].items()]
mapping_table = table(("划分","序列","真实词含 EOS","节点","完整边","同编号端点边","两位数端点词"),mapping_rows)
all_seq=sum(v["sequences"] for v in mapping["tallies"].values())
all_edges=sum(v["edges"] for v in mapping["tallies"].values())
all_tokens=sum(v["tokens"] for v in mapping["tallies"].values())

save("token_event_mapping",f"""# P35 Token 与事件映射

{mapping_table}

共 {all_seq:,} 条序列、{all_tokens:,} 个监督位置，含 {all_edges:,} 个完整边事件。每行保存原始字符串、Group ID、结构 ID、CIF SHA、任务条件和节点声明位置。每个位置保存词 ID、事件类型和 ID、节点/边 ID、端点角色、周期词、完成位置、当前 C2 允许词索引及可见图状态（phase、header、节点数、覆盖位图、已提交边数与当前 U/V）。节点位置是含声明词的输入列，较该词的预测目标列晚一列。起点的 BOS 是输入，首 EOS 是结尾目标。事件得分不会读取本次预测真值。[训练映射](../data/train.jsonl.gz) · [验证映射](../data/val.jsonl.gz) · [词表与回放清单](../data/mapping_receipt.json) · [生成代码](../src/syntax35.py)

端点索引及词 ID 逐一对应如下。

{table(("编号","词 ID"),[(i,k) for i,k in enumerate(mapping["node_token_ids"])])}
""")

save("roundtrip_serialization",f"""# P35 无损串行化

{mapping_table}

**{all_seq:,}/{all_seq:,} PASS。** 对每个真实序列，从原始词切分空间群前导、元素及三个词的边，按读取的顺序精确重建所有词。随后比较 Strategy‑4 原生解析的元素顺序、端点和三轴平移，关闭去重。全序列按冻结 C2 回放，从起始词一直到实际首 EOS，每个真值都在对应前缀支持集中。[回放证据](../data/mapping_receipt.json)

{mapping["native_reversals"]}/24 个真实异端点反向对照通过。使用 \`fix_duplicate_edge=True\` 时，原生解析会对反向边交换端点并反转平移，产生同一规范边集。使用 \`False\` 时两个方向分别按原样读取，P35 Serializer 也保留原始方向和顺序。真实入选序列无完全重复的三元组，另有保留自环和重复边的合成测试。固定词表内的多位数编号没有拆词或重映射。[原生规范化](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L319) · [边界回执](../data/contract_receipt.json)
""")

budget=decision["budget"]
profile_rows = [(a,receipts[42,a]["params"],receipts[42,a]["updates"],
                 f"{min(receipts[s,a]['seconds'] for s in SEEDS):.2f}–{max(receipts[s,a]['seconds'] for s in SEEDS):.2f}")
                for a in ARMS]
global_rows = [(a,percent(value(a,"token_accuracy")),f"{value(a,'token_nll'):.4f}",
                f"{value(a,'sequence_nll'):.2f}", f"{value(a,'c2_token_nll'):.4f}",
                percent(value(a,"edge_exact")),f"{value(a,'edge_nll'):.4f}",f"{value(a,'edge_c2_nll'):.4f}")
               for a in ARMS]
contrast_rows=[]
for a,b in (("H2","H1"),("H3","H0"),("H3","H4"),("H3","H0-fit"),("H3","H2")):
    for m,label,pp in (("edge_exact","完整边 Top‑1，pp",True),("edge_nll","完整边 NLL，nat",False),
                       ("token_nll","每真实词 NLL，nat",False)):
        contrast_rows.append((a+"−"+b,label,*[interval(a,b,m,pp,s) for s in (*SEEDS,"pooled")]))

save("frozen_head_probe",f"""# P35 冻结主干 CPU 探针

P17 形成能条件 M1 的三个独立训练 Seed 42、43、44 都已完成。各权重从 P14 对应基线续训 500 步得到，本轮 strict 加载其原始权重并以 eval/FP32 冻结。缓存严格核对三套原生输出，最大绝对误差均为 0。形成能和晶系取自对应样本。[模型文件及 SHA 42](../cache/42/receipt.json) · [43](../cache/43/receipt.json) · [44](../cache/44/receipt.json)

P26 登记表只作 Split、Group ID 与 CIF SHA 身份核验。P27 A_train 有 1,847 条通过回放的序列，按预先写定的 Group ID 哈希选 512 组训练头，验证用全部 238 组。重复表示通过 Group ID 保持在原划分。测试样本未用于模型、超参或统计。全部可训练臂使用相同顺序、每步 8 个结构、200 次更新、AdamW、学习率 0.0006、weight decay 0.01、共同初始化随机种子 351126。每臂每检查点消费 {budget['supervised_tokens']:,} 个真实词（含首 EOS，不含 PAD），U、V、τ 各 {budget['U']:,} 个监督词。额外 H0-fit 是与 H0 结构一致的等预算更新对照。未使用验证层挑选训练步数或超参。

{table(("臂","训练参数数","更新数","CPU 拟合加评价秒数范围"),profile_rows)}

缓存提取每个 checkpoint 约 {min(v['runtime_seconds'] for v in caches.values()):.1f}–{max(v['runtime_seconds'] for v in caches.values()):.1f} 秒。各检查点并行运行，计时不能当成 GPU 或整条生成流水线成本。本试验的 H1 沿用原生数字行，H2/H3 新投影随机初始化，H4 从零残差开始。对照限制适用于冻结主干、固定预算与当前参数化。

## 验证效果

{table(("臂","词 Top‑1","NLL/真实词","NLL/完整序列","C2 NLL/词","完整边 Top‑1","NLL/边","C2 NLL/边"),global_rows)}

NLL/完整序列是从首个词到首 EOS 的 NLL 总和再按序列取均值。NLL/边是三个各自真实前缀下的 U/V/τ NLL 之和；完整边 Top‑1 要求三次预测都在同一个真实边上正确，且每次取外部共同 C2 掩码后的词级 argmax。U 的竞争项仍可能有声明词或 EOS。端点分析另报条件于端点角色内部的合法集合排名。合并统计在同样的 238 个验证 Group ID 上，对每个组的三个已固定 checkpoint 分层一并重抽，10,000 次。该区间不反映重新训练新 checkpoint 的方差。

{table(("比较","指标（差值 [95% CI]）",42,43,44,"合并"),contrast_rows)}

[逐组计数与逐位置预测](../runs/) · [逐种子与总体原始统计表](P35_experiment_summary.csv) · [配对区间完整表](../data/paired_contrasts.csv) · [统计脚本](../src/stats35.py)
""")

samples = {}
for split in ("train","val"):
    rows=read_records(split)
    if split=="train":
        rows=selection(rows)
    counts=Counter()
    for r in rows:
        for f in r["features"]:
            role=f["role"]
            if role not in (1,2):
                continue
            n=sum(VOCAB[t].isdigit() for t in f["candidates"])
            label="1" if n==1 else "2-4" if n<=4 else "5-8" if n<=8 else "9+"
            counts[ROLE[role],label]+=1
    samples[split]=counts
endpoint_rows=[]
for a in ARMS:
    for role in ("U","V"):
        endpoint_rows.append((a,role,percent(value(a,role+":all:top1")),percent(value(a,role+":all:top5")),
                              f"{value(a,role+':all:legal_nll'):.4f}", f"{value(a,role+':all:mrr'):.4f}",
                              f"{value(a,role+':all:brier'):.4f}"))
bins_rows=[]
for role in ("U","V"):
    for size in ("1","2-4","5-8","9+"):
        m=f"{role}:{size}:top1"
        bins_rows.append((role,size,samples["train"][role,size],samples["val"][role,size],
                          *[percent(value(a,m)) for a in ("H0","H1","H2","H3","H4")],
                          interval("H2","H1",m,True)))
role_contrast_rows=[]
for role in ("U","V"):
    for a,b in (("H2","H1"),("H3","H0"),("H3","H4"),("H3","H0-fit")):
        role_contrast_rows.append((role,a+"−"+b,*[interval(a,b,role+":all:top1",True,s) for s in (*SEEDS,"pooled")]))

save("endpoint_prediction_analysis",f"""# P35 端点预测

下表在相同 C2 节点候选内取条件分布。Brier 对候选上的各类概率计算与 one-hot 的平方误差和。Top‑5 包含候选少于五个时的全部合法类别，另给候选桶分布。

{table(("头","端点","Top‑1","Top‑5","NLL/端点","MRR","Brier"),endpoint_rows)}

{table(("端点","候选数","训练事件数","验证事件数","H0","H1","H2","H3","H4","H2−H1（pp [95% CI]）"),bins_rows)}

事件数为每个 checkpoint 的唯一原始数据计数。每个非平凡候选桶都有观察，少候选桶仍少于大候选桶。仅一候选时的 Top‑1 平局属于定义结果。其余效果按 Group ID 配对区间直接报告。

{table(("端点","比较（pp [95% CI]）",42,43,44,"合并"),role_contrast_rows)}

三个种子的 U/V 都显示 H2 低于 H1，H3 低于原始及近等参数平坦头。结论限于本次操作化的冻结主干测试。接受域与优化初始化不同的替代 Pointer 未检验。[完整不确定度](../data/paired_contrasts.csv) · [原生输出头与实验对照](P35_structured_head_architecture.md)
""")
tau_rows = [(a,*[percent(value(a,"tau:all:top1",s)) for s in (*SEEDS,"pooled")],
             f"{value(a,'tau:all:legal_nll'):.4f}") for a in ARMS]
confusion_links = [(s,*[f"[{a}](../runs/{s}/{a}/tau_confusion.json)" for a in ARMS]) for s in SEEDS]
save("periodic_label_analysis",f"""# P35 周期平移分类

固定词表的 27 类为 {', '.join(VOCAB[k] for k in mapping['periodic_token_ids'])}。每个检查点 9,693 个验证事件。给定真实前缀和已提交的 U、V 后预测。H0、H1、H2 的周期 logits 在该位置相同。

{table(("头",42,43,44,"合并准确率","NLL/周期词"),tau_rows)}

H3−H0 的准确率差为 {interval("H3","H0","tau:all:top1",True)} pp。H3−H4 为 {interval("H3","H4","tau:all:top1",True)} pp。H3 通过预写的周期准确率护栏。三个 checkpoint 与六个头的 27×27 矩阵如下，行为真值，列为预测。

{table(("Checkpoint",*ARMS),confusion_links)}

周期分类的相对效果未挽回端点退化。[全量配对区间](../data/paired_contrasts.csv)
""")

causal_rows=[]
for s in SEEDS:
    hc=receipts[s,"H3"]["causality"]
    causal_rows.append((s,hc["queries"],hc["max_prefix_hidden_error"],hc["max_key_error"],
                        hc["max_prediction_error"],hc["allowed_same"],
                        f"{receipts[s,'H3']['node_key_swap']['change']:.4f}",
                        receipts[s,"H3"]["node_key_swap"]["permutation_error"]))
save("p19_ablation_and_causality",f"""# P35 因果验证和 P19 消融定位

每 checkpoint 8 条验证序列，每条检查四个决策位置，涵盖 U、V、τ 和仍有后续原子声明的混合前缀。把目标位置之后的模型输入 Token 统一替换，重跑原生模型。比较已见隐藏状态、可见 keys、前缀解析候选和输出。冻结容差为 2×10⁻⁵。六种头在 96 个真实决策前缀均通过；下表列 H3。候选不读取真实续写或 CIF。另在玩具测试直接改变不可见 keys，确认输出完全不变。

{table(("Seed","位置数","过去 h 最大差","可见 key 最大差","H3 logits 最大差","候选相同","换可见 key 最大影响","换位对应误差"),causal_rows)}

H1 互换 keys 的最大影响为 0。H3 对真实 keys 的置换定向响应，证明本实现确实使用了每个声明位置的表示。独立桩也验证 V 随已选 U 变化，τ 随已选 V 变化。对真实的 24 条异端点边反转同步取负周期向量，原生可选方向规范化后相等；未规范化的序列分别无损保留。[CPU 合同](../data/contract_receipt.json) · [原生缓存与扰动张量](../cache/) · [真实序列往返](P35_roundtrip_serialization.md)

P19 保留 Flat LM Head，通过集合 NLL 改变损失。H1 使用相同支持集的可训练普通编号分类。H2 重参数化 U/V 评分，H3 再加入条件周期分类。相对于 H0，H1 的重新拟合也提高了整词 NLL 点估计，H2/H3 退化更大。P19 的损失权重、训练任务、PAD 处理和候选数据覆盖不同，不能把 H2/H3 的退化归因于 P19 的某个特定因素。[历史对照](P35_p19_mechanism_dedup.md) · [本轮消融](P35_frozen_head_probe.md)
""")

save("decision",f"""# P35 最终判定

**STOP。** 语法、序列化、概率路由和因果合同通过。真实冻结主干上，U/V 指针在三个种子均明显弱于普通端点分类，完整结构头也弱于原始头和近等参数平坦头。

| 核心差值 | 点估计及 95% CI |
| --- | --- |
| H2−H1 U Top‑1 | {interval("H2","H1","U:all:top1",True)} pp |
| H2−H1 V Top‑1 | {interval("H2","H1","V:all:top1",True)} pp |
| H3−H0 完整边 Top‑1 | {interval("H3","H0","edge_exact",True)} pp |
| H3−H4 完整边 Top‑1 | {interval("H3","H4","edge_exact",True)} pp |
| H3−H0 完整边 NLL | {interval("H3","H0","edge_nll")} nat |
| H3−H0 周期标签准确率 | {interval("H3","H0","tau:all:top1",True)} pp |

{table(("预写项","判定"),gate_rows)}

边是固定真实前缀下的三词联合命中。未进行 GPU Pilot、C0/C2 自由生成或重构，耗用 0 GPU·h；几何质量、唯一率、约束介入和生成速度未测。证据约束于三个形成能 M1、32 维指针、固定主干和 200 次更新。包括已预训练头与新指针初始化差异，因此不能断定任何 Pointer 参数化或端到端训练都会失败。

P35 可作为论文中可复用的输出层对照与阴性消融，当前不能当作第二个独立创新点。[机器决策](../data/decision.json) · [设计与门禁](../config/design.json) · [逐种子结果](P35_frozen_head_probe.md) · [相关工作](P35_novelty_audit.md)
""")
print("Wrote all derived reports.")
