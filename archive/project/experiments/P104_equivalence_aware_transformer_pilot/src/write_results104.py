"""Write the five required tables, seed-level analyses and twenty responses."""
from common104 import *
from statistics import mean,stdev
import numpy as np

s=load(D/"P104_summary.json")
g=s["generation"]
t=s["training"]
v=s["validation"]
ledger=s["lease_GPU_seconds"]
c=s["paired_generation"]
n=s["nll_delta"]
m=s["nll_means"]
ver=load(D/"view_split_identity.json")
name=s["decision"]

def put(filename,text):
    (R/f"P104_{filename}.md").write_text(text.strip()+"\n")

def table(cols,lines):
    return "| "+" | ".join(cols)+" |\n| "+" | ".join(["---"]*len(cols))+" |\n"+"\n".join("| "+" | ".join(map(str,x))+" |" for x in lines)

def d(x,k=2):
    return f"{x:+.{k}f}"

def interval(x,k=2):
    return "["+", ".join(d(a,k) for a in x)+"]"

def ms(model,key,k=2):
    a=s["per_arm_generation"][model][key]
    return f"{a['mean']:.{k}f} ± {a['sd']:.{k}f}"

def pct(a):
    return f"{a:.2f}%"

def train_row(x):
    return [x["seed"],x["arm"],x["card"],f'{x["train_tokens"]:,}',f'{x["structure_exposures"]:,}',x["updates"],x["alternative_views_seen"],
            x["selected_step"],f'{x["selected_dev_nll"]:.5f}',f'{x["update_cuda_s"]:.2f}',f'{x["training_wall_s"]:.2f}']

training_table=table(["Seed","方法","GPU","有效 Token","结构曝光","更新","替代曝光","独立开发选步","开发 NLL","更新 CUDA 秒","训练段墙钟秒"],map(train_row,t))
put("training_results",f"""# P104-G · 三 Seed 训练

【已直接核查】六个分支均达到 625 次更新。每个训练 Seed 的 MLE/REVA 同卡、同权重、同抽样带，固定 2,876,001 个有效目标 Token 和 20,000 个结构曝光。同权重但不同 RNG 的三个训练 Seed 只代表该初始化条件下的训练重复。

{training_table}

所有组一个 Epoch 恰好一次。REVA 在 1,844 个有替代视图的组中均匀抽原序或合格替代，其余组原序。三 Seed 频率差来自实际抽视图，优化器没有依视图数量再加权。每 arm 保存 0/250/500/625；由固定 Val 原序 CE 选步。正式测试在冻结选择后计算。

[逐行累积与权重 SHA](P104_training_by_seed.csv) · [正式权重冻结](../manifests/P104_selected_model_lock.sha256)
""")

ntab=table(["Seed","方法","原序 NLL/Token","重排序 NLL/Token","差","有限方差","最大绝对差","平均 ln 两视图质量"],
       [[x["seed"],x["arm"],*[f'{x[k]:.5f}' for k in ("original_nll_token","alt_nll_token","nll_gap_token","variance_token","max_gap_token","finite_log_mass")]]
        for x in v])
var=n["variance_token"]
change_pct=100*(m["REVA"]["variance_token"]["mean"]/m["MLE"]["variance_token"]["mean"]-1)
a=n["alt_nll_token"]
pu=n["finite_log_mass"]
put("equivalence_invariance_results",f"""# P104-H · 固定测试折的等价表示

【已直接核查】238 个独立测试组，每组一原序一等长整边乱序；全部经图证书和 C2。训练可用文本 {ver['train_unique_texts']:,}、验证文本 {ver['val_unique_texts']}、测试文本 {ver['test_unique_texts']}，精确视图跨折交叉为零。每臂一个整轮看到 20,000 个相互区分的视图，按结构的视图重复为零，单组这一轮最多看一条。REVA 的替代曝光数由训练日志给出。训练和测试采用同类受控变换，外推到节点置换或全轨道没有新证据。

{ntab}

组内方差 REVA−MLE 平均 {d(var['mean'],5)}，Seed 95% CI {interval(var['ci95'],5)}，相对改变 {d(change_pct)}%。测试重排 NLL 差 {d(a['mean'],5)} nats/token，Seed 95% CI {interval(a['ci95'],5)}。两视图 logsumexp 平均差 {d(pu['mean'],4)} nats，区间 {interval(pu['ci95'],4)}。REVA 在两视图上重新分配概率。重排分数提高，原序分数下降，有限两视图质量也下降；这组实证无法确立整个结构等价类质量的变化。模型主概率不含 C2 再归一化，极小概率用 log 空间保存。

[逐结构 NLL、Token 数和有限质量](P104_invariance_per_structure.csv) · [序列化数据 SHA](../manifests/P104_equivalence_admission.csv)
""")

metrics=(
 ("reasonable_unique_pct","合理唯一率（%）"),
 ("common_novel_pct","共同库外合理唯一率（%）"),
 ("cif_success_pct","P96 唯一可用 CIF（%）"),
 ("E2_coverage","E2 覆盖（个）"),
 ("E3_coverage","E3 覆盖（个）"),
 ("ALIGNN_joint_pct","ALIGNN 联合产出（%）"),
 ("P0_joint_pct","P0 联合产出（%）"),
 ("repeat_per_reasonable_pct","合理结构内重复率（%）"),
 ("pairwise_geometry_diversity","几何多样性"),
 ("unique_compositions","合理结构约化组成数"),
 ("eos_failure_pct","EOS 失败率（%）"))
gen_table=table(["指标","方法","10401","10402","10403","均值 ± Seed SD"],
              [[title,arm,*[f"{x:.2f}" for x in s["per_arm_generation"][arm][i]["values"]],ms(arm,i)] for i,title in metrics for arm in ("MLE","REVA")])
put("generation_results",f"""# P104-I · 正式自由生成

【已直接核查】形成能窗 −1.00±0.35 eV/atom。六臂各 300 条 C2 请求，共 1,800 个有独立 Sample ID 的结果，900 个配对 Request ID，45 个配对随机块。温度 0.9、top-k 50、top-p 0.9、窗口 415。P96、属性代理和共同参考库冻结。所有失败保留在分母。UNIQUE_CIF 代表单一、通过几何规则的端点；合理唯一率还要跨请求做 E3 去重，E2 与 E3 覆盖独立。联合产出同时要求合理、共同库外、在该代理下命中。只有 P96 UNIQUE_CIF 可入。

{gen_table}

节点、边、状态分布、原生图通过与实际各代理覆盖见逐 Seed CSV。几何多样性采用冻结 profile 间两两距离，描述已产出结构，受组成和重复分布影响，不能代表结构物理稳定性。

[逐 Seed 全指标](P104_generation_by_seed.csv) · [1,800 条逐请求结果](P104_generation_all_requests.csv) · [生成身份](../manifests/P104_generation_manifest.csv)
""")

stats=table(["指标","10401 差","10402 差","10403 差","均差","相对 MLE","Seed SD","Seed 95% CI","辅助采样块 95%"],
            [[title,*[d(y) for y in c[i]["paired"]],d(c[i]["mean"]),d(c[i]["relative_to_MLE_pct"])+"%" if c[i]["relative_to_MLE_pct"] is not None else "NA",
              f'{c[i]["sd"]:.2f}',interval(c[i]["ci95"]),interval(c[i]["block_bootstrap_aux_centered95"]) if "block_bootstrap_aux_centered95" in c[i] else "—"]
             for i,title in metrics])
put("three_seed_statistics",f"""# P104-J · 配对统计

百分比率的绝对差以百分点表示。尺度连续或覆盖为对应原单位。主区间为三个独立训练 Seed 配对差的 t(2) 95% CI；共享初始化固定，泛化边界写入权重审计。辅助区间在固定 Seed 内对 15 个采样块按相同索引配对重抽 4,000 次，并重建去重计数。重复抽到一个块不会生成额外不同结构，原始百分位区间可能有偏，辅助表做差后重新中心化。原始区间保留在机器结果。自由生成结论不能用辅助区间代替 Seed 区间。

{stats}

[机器结果，含原始及重新中心化的辅助区间](../data/P104_summary.json)
""")

resource_table=table(["Seed","方法","训练墙钟 s","推理墙钟 s","batch20 P50 s","batch20 P95 s","峰值训练 GiB","峰值生成 GiB","合理唯一/GPU·min","库外合理唯一/GPU·min"],
        [[x["seed"],x["arm"], f'{w["training_wall_s"]:.2f}',f'{x["generation_wall_s"]:.2f}',
          f'{x["batch20_p50_wall_s"]:.2f}',f'{x["batch20_p95_wall_s"]:.2f}',
          f'{w["training_peak_allocated_bytes"]/2**30:.2f}',f'{x["generation_peak_allocated_bytes"]/2**30:.2f}',
          f'{x["reasonable_unique_per_GPU_min"]:.2f}',f'{x["novel_reasonable_unique_per_GPU_min"]:.2f}'] for x,w in zip(g,t,strict=True)])
put("compute_efficiency",f"""# P104 · 算力和吞吐

compute-2 物理 GPU0、6 共享。保守账本按正式子进程从开始到确认 CUDA PID 释放的墙钟累计，含保存、冷启动和对应阶段等待。GPU 总 {s['gpu_h']:.5f} GPU·h，冒烟 {ledger['smoke']:.2f} s、训练 {ledger['train']:.2f} s、生成与测试面板 {ledger['sample']:.2f} s。五个租用回执均通过，上限 2.0 GPU·h。CPU 后处理不计 GPU。

{resource_table}

P50/P95 为 20 条配对请求批墙钟，未测单个样本独立延时。GPU 分钟吞吐的分母为臂实测生成段，含测试面板和生成装载；端到端另有 CPU 的 P96 重构、代理、查重收据。峰值为 allocated，reserved 记录在 CSV。无 Canonical/GPU ECML 账单。

[GPU 计划与实测](../manifests/P104_phase_resource_plan.json) · [正式训练与生成表](P104_generation_by_seed.csv)
""")

pk=c["reasonable_unique_pct"]
pn=c["common_novel_pct"]
pg=c["pairwise_geometry_diversity"]
pr=c["repeat_per_reasonable_pct"]
def eff(x):
    return d(x["mean"])+"，Seed 95% CI "+interval(x["ci95"])
if name=="STOP":
    advice="收口本次 REVA，并归档同结构重排序的似然收益与相应结构端点。P105 不放行，保留同等算力的冻结 C2、MLE、K2 和 P96 作为其它研究的对照。"
elif name=="CONDITIONAL GO":
    advice="按合同最多允许一次针对性独立复核。使用新训练和采样 Seed 固定两臂，不基于 P104 结果调采样或增加重复尝试。"
else:
    advice="可将 REVA 提交 P105 独立复核。使用新训练 Seed、固定评估和算法、完整分开两个候选的收益与现有 C2。"
put("next_stage_recommendation",f"""# P104 推荐

**{name}。** {advice}

本裁决严格限定为同冻结起点下的单轮、稀疏边乱序处理和形成能任务，替代实际进入约 4.5–4.7% 的训练曝光。不能由本轮外推全部等价变换、独立论文原版训练数据或其它材料目标。P103 的判断和全部历史阴性结果保留。
""")
admit=table(["指标","计数"],[("P103 历史有效训练组 / 替代","1,734 / 6,904"),("历史 Level 2 / Level 3","6,904 / 6,904"),("历史几何异常持续隔离","11 对，3 组"),("主训练边乱序组 / 替代","1,844 / 1,869"),("新增加 E3 证据","0；25 条已获历史 E3")])
nt2=table(["方法","原序 NLL","重排 NLL","差","组内方差"],[[q,*[f"{m[q][k]['mean']:.5f}" for k in ("original_nll_token","alt_nll_token","nll_gap_token","variance_token")]] for q in ("MLE","REVA")]+[["Canonical","—","—","—","—"]])
fair=table(["方法","每 Seed 有效 Token","结构曝光","更新","平均更新 CUDA s","平均生成段 s"],[[q,"2,876,001","20,000",625,
         f'{mean(x["update_cuda_s"] for x in t if x["arm"]==q):.2f}',f'{mean(x["generation_wall_s"] for x in g if x["arm"]==q):.2f}'] for q in ("MLE","REVA")]+[["Canonical","—","—","—","0","0"]])
judge=table(["方向","序列化敏感性","合理唯一率","Seed 稳定性","成本","裁决"],[
    ["REVA",f"方差相对 {d(change_pct)}%",eff(pk),f"正向 {pk['positive']}/3","与 MLE 等 Token、曝光、更新",name],
    ["Canonical","未训练","未测","未测","0 GPU·h","BLOCKED"],
    ["ECML","仅数学估计","未测","未测","0 GPU·h","理论保留"]])
q=[
"1,734 个训练组具有严格有效的历史替代。主实验按只改边顺序的规则，用 1,844 个结构组的 1,869 个替代。",
"历史 6,904/6,904 通过归档周期图证书，其中 25 条符合本轮的更窄变换。",
"6,904/6,904 有历史 P29 三维收据。实际用的 1,869 条替代中，25 条继承该证据；P62 乱序没有独立逐 CIF 重构。",
"对 D20000 与项目固定验证和测试的组成分桶完全比较已完成，未发现跨折 E2/E3。对更宽的几何合同和作者全部未知原始数据无法外推。",
"是。冻结 238 对均为同长度、同 Token 频次，平均 +2.6586，结构区间 [2.5441,2.7679]。",
"不以单一复杂度上升概括。平均度 ρ=+0.743，节点数 ρ=−0.456；每对内保持规模相等。",
f"REVA−MLE 方差改变 {d(var['mean'],5)}，Seed 区间 {interval(var['ci95'],5)}，相对 {d(change_pct)}%。",
f"未见过的测试重排序 Token NLL 差 {d(a['mean'],5)}，Seed 区间 {interval(a['ci95'],5)}。该处未见指整条重排文本。",
f"合理唯一率变化 {eff(pk)} pp，三个 Seed 为 {', '.join(d(x) for x in pk['paired'])} pp。",
f"共同库外合理唯一率变化 {eff(pn)} pp。",
f"几何多样性平均变动 {d(pg['mean'],6)}，Seed 区间 {interval(pg['ci95'],6)}。合理结构内重复率变化 {eff(pr)} pp。组成与拓扑计数并列报告。",
"没有额外训练量。每 Seed 的两臂实际更新、Token 和结构曝光完全相同。",
"不会按候选数改变抽样权重。每个结构一次等权，组内均匀抽一个视图；只有有视图组能接受扰动。",
"未测。可产生同图表规范输出的结构仅 91/238，缺全 E2 与 P96 结构身份覆盖。",
"未测。可用编码不等价于新生成分布上的几何或组分覆盖。",
"有限已知集合的 logsumexp 可计算。以已知 q 作重要性估计可对质量无偏，负 log 后有偏，全轨道仍未知。",
"逻辑上独立。REVA 改训练视图，C2 限推理合法 Token；本轮在固定 C2 的条件下估计了实际增量。",
"接口可以合用。K2 是多步预测头，REVA 改训练序列，组合的自由生成交互未做。",
f"{name}。{advice}",
("没有达到第二创新点的证据门槛。当前可作为实证诊断与受控阴性结果报告。"
 if name=="STOP" else "可以按限定范围进入下一步，论文核心结论仍需独立复核。")]
put("final_decision",f"""# P104 最终裁决 · {name}

**{s['reason']}。** {advice}

## 表一 · 等价数据准入

{admit}

## 表二 · 训练后序列化敏感性

238 个测试结构，每组两条等价视图，三 Seed 等权。NLL 单位 nats / Token。

{nt2}

## 表三 · 自由生成

{gen_table}

## 表四 · 公平计算预算

{fair}

## 表五 · 研究裁决

{judge}

实际持卡合计 **{s['gpu_h']:.5f} GPU·h**。代理产出依赖冻结评价器，对 DFT 不作推断。

次要信号分开报告。P0 联合产出均差 {eff(c['P0_joint_pct'])} pp，Seed 方向 {c['P0_joint_pct']['positive']}/3。ALIGNN 联合产出均差 {eff(c['ALIGNN_joint_pct'])} pp。两代理没有一致的三 Seed 正向结果。几何多样性描述性均差 {d(pg['mean'],6)}，区间 {interval(pg['ci95'],6)}；该指标不提供 DFT 稳定性证据。

## 二十问

"""+"\n".join(f"{i}. {r}" for i,r in enumerate(q,1))+
"\n\n[统计和区间](P104_three_seed_statistics.md) · [资源](P104_compute_efficiency.md) · [生成逐请求](P104_generation_all_requests.csv) · [SHA256](../SHA256SUMS)")
