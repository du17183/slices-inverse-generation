"""Recover the scientific reports verbatim from complete P77 artifacts."""
from collections import Counter
from pathlib import Path
from statistics import median
import csv
import json
import math

from common77 import ARMS,EXP,OLD,OUT,dump,read

R=OUT/"reports"
NAMES={"A0":"Frozen+C2","AT":"Frozen+C2, T1.08","A1":"MLE","A2":"K=2 Parallel MTP","A3":"BSP","A4":"BSP-Shuffled"}
M=read(OUT/"analysis/checkpoint_metrics.json")
C=read(OUT/"analysis/comparisons.json")
D=read(OUT/"analysis/decomposition.json")
STEPS=sorted({int(k[3:]) for k in M if k.startswith("A3")})
ORDER=["A0s0000","ATs0000",*(f"{a}s{s:04}" for s in STEPS for a in ARMS)]
HEAD="| "


def save(name,lines):
    (R/f"P77_{name}.md").write_text("\n".join(lines)+"\n")


def table(head,rows):
    return ["",HEAD+" | ".join(head)+" |","|"+"---|"*len(head),*[HEAD+" | ".join(map(str,r))+" |" for r in rows],""]


def fmt(val,precision=3):
    if val is None:
        return "—"
    return f"{val:.{precision}f}"


def ci(q):
    a,b=q["centered95"]
    return f"{q['delta_pp']:+.2f} [{a:+.2f}, {b:+.2f}]"


def interval(raw):
    return f"[{raw[0]:+.2f}, {raw[1]:+.2f}]"


def gen():
    lines=["# 早期 checkpoint 配对生成",
           "",
           "单训练 Seed 45042，目标 −1.00 ±0.35 eV/atom。每臂 300 条、15 个原条件/种子请求组，失败留在分母。冻结原 C2 和 P14 CPU 端点重构。严格和扩展新颖性分别用旧 1,903 和跨谱系 23,583 的参考库。主报告中的区间为中心化请求配对 95% CI，原始区间并列保留。",
           "",
           "Step 0 四臂主干和 buffers 与冻结权重完全一致。跨主机首次冻结 20 条全 Token 重放一致。Step 2000 全部引用 P76-X。同组 Step 250、500、1000 合计 3,600 条新请求。compute-2 记账和源权重哈希另存。",
           ""]
    row=[]
    for case in ORDER:
        r=M[case]
        a=r["metrics"]["ALIGNN"]; b=r["metrics"]["P0"]; g=r["diag"]
        row.append([NAMES[case[:2]],int(case[3:]),r["reasonable"],300-r["reasonable"],fmt(a["unique"],2),fmt(a["novel"],2),
            fmt(a["expanded_novel"],2),fmt(a["joint"],2),fmt(b["joint"],2),fmt(a["mae"],4),fmt(b["mae"],4),f'{a["valid"]}/{b["valid"]}'])
    lines+=table(["模型","步","合理/300","失败","唯一 %","严格库外 %","扩展库外 %","ALIGNN 联合 %","P0 联合 %","ALIGNN MAE","P0 MAE","覆盖数 A/P0"],row)
    lines+=["## BSP 相对预定对照", " ",
             "记号为 BSP 减对照，单位为百分点。严格库外和联合一律使用请求级分母。比较各保存时点属于探索，同组多个时点的区间未作确认性多重校正。"]
    rows=[]
    for step in STEPS:
        a=f"A3s{step:04}"
        for b in dict.fromkeys(("A0s0000","ATs0000",f"A1s{step:04}",f"A2s{step:04}",f"A4s{step:04}","A2s1000","A2s2000")):
            q=C.get(f"{a}_minus_{b}")
            if q is None:
                continue
            r=q["ALIGNN"]["joint"]
            rows.append([step,f"{NAMES[b[:2]]} / {int(b[3:])}",ci(q["ALIGNN"]["novel"]),ci(r),
                          interval(r["raw95"]),f'{r["relative_pct"]:+.1f}%',ci(q["P0"]["joint"])])
    lines+=table(["BSP 步","对照","严格库外差","ALIGNN 联合差","ALIGNN 原始区间","ALIGNN 相对","P0 联合差"],rows)
    lines+=["## 端点覆盖与自由生成响应","",
      "P77 新生成只运行主目标的 300 条。没有把单目标平均误差当作自由生成的条件响应。P76-X 的冻结和 Step 2000 三目标结果、以及 P77 同前缀条件响应在分布报告中列出。"]
    rows=[]
    for case in ORDER:
        r=M[case];g=r["diag"]
        rows.append([NAMES[case[:2]],int(case[3:]),fmt(r["duplicate_pp"],2),
             g["e2_parseable"],g["e2_unique"],g["e3_unique"],g["e2_unresolved"],fmt(g["geometry_mean"],4),fmt(r["mean_tokens"],1)])
    lines+=table(["模型","步","重复/全请求 %","E2 可认证候选","不同 E2","不同 E3","E2 未决请求","几何均距","生成 Token 均值"],rows)
    lines+=["[主要轨迹](../figures/P77_primary_trajectories.pdf) · [覆盖轨迹](../figures/P77_coverage_trajectories.pdf) · [计算原始与中心化成对重抽](../analysis/comparisons.json) · [逐请求](../analysis/)"]
    save("checkpoint_generation_results",lines)


def decomposition():
    from analyze77 import shapley
    ls=["# 库外产出及参考库匹配分解","",
       "沿历史 P65 双向 StructureMatcher 和贪心序。每个 E3 类保留一个代表，按代表库外状态及类中任一可用成员的代理窗口命中计为联合产出。该嵌套计数逐臂验证 r×u×n×h=联合产出。四项贡献在所有 24 个因子顺序上取均值，逐项之和验证复原百分点差。解释仅为算术分解。"]
    for measure in ("ALIGNN","P0"):
        ls += [f"## {measure} 漏斗", ""]
        rows=[]
        for case in ORDER:
            r=M[case];m=r["metrics"][measure];f=m["funnel"]
            rows.append([NAMES[case[:2]],int(case[3:]),r["reasonable"],r["unique"],r["novel"],round(3*m["joint"]),
                         *[fmt(100*f[k],2) for k in ("r","u","n","h")]])
        ls+=table(["模型","步","合理数","唯一数","严格库外数","联合数","r %","u %","n %","h %"],rows)
        rows=[]
        for case in ORDER:
            k=f"{case}_minus_A0s0000"
            if k in D:
                v=D[k][measure]
                rows.append([NAMES[case[:2]],int(case[3:]),*[f"{v[s]:+.2f}" for s in ("r","u","n","h")],f"{sum(v.values()):+.2f}"])
        ls+=table(["相对冻结","步","合理贡献 pp","重复变化贡献 pp","库外变化贡献 pp","属性命中贡献 pp","联合 Δ pp"],rows)
    changes={}
    rows=[]
    for key in ORDER:
        if key in ("A0s0000","ATs0000"):
            continue
        current=M[key]["metrics"]["ALIGNN"]["funnel"]
        end=f"{key[:2]}s2000"
        for prior in dict.fromkeys(x for x in ("A0s0000",end) if x!=key):
            prev=M[prior]["metrics"]["ALIGNN"]["funnel"]
            v=shapley({u:prev[u] for u in ("r","u","n")},{u:current[u] for u in ("r","u","n")})
            actual=M[key]["metrics"]["ALIGNN"]["novel"]-M[prior]["metrics"]["ALIGNN"]["novel"]
            assert abs(actual-sum(v.values()))<1e-8
            changes[f"{key}_minus_{prior}"]=v
            rows.append([key,prior,*[f"{v[k]:+.2f}" for k in ("r","u","n")],f"{actual:+.2f}"])
    dump(OUT/"analysis/decomposition_novel.json",changes)
    ls+=["## 严格库外产出三因子分解"]
    ls+=table(["模型","对照","合理贡献 pp","重复变化贡献 pp","库外变化贡献 pp","严格库外 Δ pp"],rows)
    ls+=["## 训练记忆与暴露","",
         "匹配率为成功合理请求中有双向站点匹配的数量 / 300，所以重复请求也计入匹配率。当前 1,847/238/238 的训练、验证、测试按 P27 冻结 split 回查（各集合的实际数量见下方登记）。已知 P14/P17 训练暴露和严格旧库在本谱系同指旧监督 1,903 结构。扩展库含其他历史谱系的外部结构。"]
    rows=[]
    for key in ORDER:
        r=M[key];d=r["diag"];e=r["exposure"]
        rows.append([NAMES[key[:2]],int(key[3:]),*[fmt(e[k],2) for k in ("train","val","test","pretrain_known","old1903","union23583")],
                     d["train_exact_token_rows"],d["local_match_unresolved"],d["train_match_witness_graphs"].get("EQUAL",0)])
    ls+=table(["模型","步","本训练 %","本验证 %","本测试 %","已知训练暴露 %","旧库 %","扩展库 %","训练序列逐 Token 相同请求数","局部匹配未决","训练匹配 E2 证书数"],rows)
    split=EXP/"P27_pretrain_transfer/data_manifest"
    sizes={k:sum(1 for _ in csv.DictReader((split/f"A_{k}.csv").open())) for k in ("train","val","test")}
    # Expose the exact cohorts used for split comparison.
    ls=[s.replace("当前 1,847/238/238",f"当前 {sizes['train']:,}/{sizes['val']:,}/{sizes['test']:,}") for s in ls]
    ls+=["E2 只认证同一固定商胞定义下的周期电压图等价，E3 来自重构 CIF。一个生成请求可以匹配多个训练见证，证书数与请求数分开。见证还保留原始训练标签、逐 Token 相似度、序列相同标志和实际训练索引带中的出现次数。当组成相同但 E2 不同，结构匹配仍可能给出 E3 见证，需分别解释。",
       "",
       "[每请求见证与图诊断](../analysis/) · [精确 Shapley 分解](../analysis/decomposition.json)"]
    save("degradation_decomposition",ls)


def load_probes():
    return {k:read(OUT/"mechanism"/f"{k}.json") for k in ORDER if (OUT/"mechanism"/f"{k}.json").exists()}


def distribution(probes):
    ls=["# 固定前缀分布及层级变化","",
       "160 条冻结探针，训练、当前验证、独立 WBM、冻结生成、Step 250 生成各 32 条。相同输入和属性、晶系及 Token 位置对比。强制单候选和空合法集在 C2 KL / C2 熵的分母中移除并单独统计。NLL 从各实际监督 Token 取均值，生成探针的教师强制 NLL 只用于分布保持诊断。EOS 后的诊断位置不参加 NLL。",
       "",
       "KL 为从冻结教师到微调模型的正向 KL，单位 nat。合法集合为冻结 C2 当前前缀的候选，测量在 top-k/top-p 截断前进行。"]
    rows=[]
    for k,q in probes.items():
        d=q["stats"]["global_"]
        rows.append([NAMES[k[:2]],int(k[3:]),q["valid_predictors"],q["empty"],q["singleton"],
                     *[fmt(d[m],4) for m in ("kl_raw","kl_c2","entropy_raw","entropy_c2","top1","top5_mass","eos_prob","legal_mass","target_prob")]])
    ls+=table(["模型","步","位置","空","单候选","raw KL","C2 KL","raw 熵","C2 熵","Top-1","Top-5","EOS","C2 合法质量","目标 Token 概率"],rows)
    rows=[]
    old_response=read(OLD/"statistics/responses.json")
    panels=("train","validation","external_wbm","frozen_output","tuned_output")
    for k,q in probes.items():
        s=int(k[3:])
        panel=q["stats"]["panels"]
        signals=[r["high_minus_low"]*(1 if r["own_energy"]<-1 else -1) for r in q["conditional_response"]
                 if r["panel"] in ("train","validation","external_wbm") and r["own_energy"]!=-1]
        v=old_response[k[:2]] if s in (0,2000) else None
        rows.append([NAMES[k[:2]],s,*[fmt(panel[x]["nll"],4) for x in panels],
                     fmt(sum(signals)/len(signals),5),
                     fmt(v["ALIGNN"]["slope"],4) if v else "NOT RUN",
                     fmt(v["P0"]["slope"],4) if v else "NOT RUN"])
    ls+=table(["模型","步","训练 NLL","本验证 NLL","WBM NLL","冻结生成 NLL","早期生成 NLL",
              "低高交换正确方向 NLL 差","历史自由生成 ALIGNN 斜率","历史自由生成 P0 斜率"],rows)
    ls+=["固定前缀的低/高条件为 −1.35、−0.65。NLL 差按实际属性更近的条件方向定号。新生成只用 −1.00。前缀内 per-Token 数据、事件类型、每 50 位置区间、U/V 引用和周期平移标签分布全部保存在 mechanism。"]
    names=("tok_emb","pos_emb","prop_nn","sym_nn","attention.query","attention.key","attention.value","attention.proj","FFN","LayerNorm","ln_f","head")
    rows=[]
    for k,q in probes.items():
        d=q["parameter_drift"]
        if d:
            s=q["layer_similarity"]
            rows.append([NAMES[k[:2]],int(k[3:]),*[fmt(d.get(n,{}).get("relative"),4) for n in names],
                         fmt(median(q["cka"] for q in s.values()),4)])
    ls+=table(["模型","步","Token","位置","属性","晶系","Q","K","V","O","FFN","块 LN","末 LN","LM Head","层 CKA 中位数"],rows)
    rows=[]
    base=read(OLD/"mechanism/linear_A0.json")["summary"]
    rows.append(["Frozen+C2",0,fmt(base["energy_mae"],4),fmt(base["same_composition_ranking"],4),base["fit_n"],base["test_n"]])
    for a in ARMS:
        for t,path in ((250,OUT/"mechanism"/f"linear_{a}s0250.json"),(2000,OLD/"mechanism"/f"linear_{a}.json")):
            q=read(path)["summary"]
            rows.append([NAMES[a],t,fmt(q["energy_mae"],4),fmt(q["same_composition_ranking"],4),q["fit_n"],q["test_n"]])
    ls+=["## 属性线性探针与梯度"]
    ls+=table(["模型","步","形成能 MAE","同组成排序","Probe 训练","测试"],rows)
    rows=[]
    for a in ("A3","A4"):
        for f in sorted((OLD/"training"/a).glob("gradient_*.json"),key=lambda p:int(p.stem.split("_")[-1])):
            q=read(f);g=q["all"]
            local=[v["cosine"] for k,v in q.items() if k.startswith("blocks_") and v["cosine"] is not None]
            rows.append([NAMES[a],f.stem.split("_")[-1],fmt(g["cosine"],4),fmt(g["weighted_ratio"],4),f"{sum(v<0 for v in local)}/{len(local)}"])
    ls+=table(["模型","步","全局梯度余弦","λ‖反向‖/‖正向‖","负余弦 Transformer 块"],rows)
    ls+=["分层参数相对变化和同输入 Hidden State 的余弦、线性 CKA、范数比逐层保存。BSP 预测 Head 与 K2 新 Head 单独保存相对有权名初值的变化。原始观察梯度来自同一批、几个保存步，无法用于因果识别。衡量最早属性收益用两个可比较的测点 250 和 2000。500、1000 的额外线性探针未执行。",
        "",
        "[逐位置诊断和逐层值](../mechanism/) · [锁定前缀](../manifests/prefix_probes.json)"]
    save("distribution_and_layer_analysis",ls)


def recovery():
    q=read(OUT/"analysis/intervention_gate.json")
    ls=["# 局部权重恢复","",f"**{q['status']}。** BSP Step 2000 的 16 层 CKA 中位 {q['median_cka']:.4f}，最低 {q['min_cka']:.4f}。相对主干参数漂移中位 {q['median_relative_parameter_shift']:.4f}，最高 {q['max_relative_parameter_shift']:.4f}。无完整层同时满足预设 CKA 差和参数漂移集中条件。", "",
        "没有恢复复制、局部条件探针、随机恢复生成和新全局插值。局部因果归因、属性收益保留和局部优于全局的结论均为未测。历史 P64 已实际比较属性恢复、整组序列恢复和全局 WiSE-FT。旧结果保留为边界证据。","",
        "[事先门槛](../configs/intervention_gate.json) · [定位结果](../analysis/intervention_gate.json) · [历史模块恢复](../../P64_distribution_preserving_finetuning/reports/P64_module_restoration_analysis.md)"]
    save("weight_recovery_intervention",ls)


def mattersim():
    p=EXP/"P76R_bsp_evaluation_and_training/evaluators"
    records=[read(OUT/"evaluation_aux"/f"{x}_receipt.json") for x in ("1M","5M")]
    methods=list(map(str,("ALIGNN","P0","MatterSim 1M","MatterSim 5M")))
    inherited=[]
    for k in ("ALIGNN","P0"):
        q=read(p/f"D1D3_{k}_receipt.json")
        inherited.append(q)
    c=["# MatterSim CPU 单点辅助评价","",
       "使用 P76-R D1 的 320 个同协议 WBM 最终结构。MatterSim 1M/5M 均使用 P13 已审计权重与加载器，对同一结构输出单点能量、原子力和 ASE 应力。不移动结构。D1 的 320 个约分式互异，同组成材料对为 0。","",
       "读取 WBM 单任务的元素参考能、MP2020 修正、总能量和来源追溯。MatterSim 总能量的元素参考和同口径修正未认证。没有用 D1 拟合修正，也没有把 MatterSim 每原子总能量作为形成能。D1 同组成样本不足，因此绝对形成能 MAE、命中/召回及同组成排序不具备可比较定义。两个势完整上游训练暴露仍未知。"]
    c+=table(["方法","D1 有效数","形成能 MAE","同组排序","差值 MAE","精确率","召回率","CPU 代价"],
       [["ALIGNN",320,"0.0909","D1 无对","D1 无对","79.78%","83.53%","历史 D1+D3 运行见收据"],
        ["P0",320,"0.0703","D1 无对","D1 无对","86.21%","88.24%","历史 D1+D3 运行见收据"],
        *[[methods[i+2],q["valid"],"未定义","D1 无对","D1 无对","未定义","未定义",
           f'{q["wall_s"]:.2f} s 墙钟，单样本中位 {q["median_cpu_sample_s"]:.4f} s'] for i,q in enumerate(records)]])
    c+=["两个 MatterSim 实现证明了单点工程路径与速度。它们当前没有形成可独立使用的形成能评价器。保持 ALIGNN 主评价与 P0 异质代理不变。","",
        "[单点逐结构和收据](../evaluation_aux/) · [历史主/次代理验证](../../P76R_bsp_evaluation_and_training/reports/P76R_evaluator_validation.md)"]
    save("mattersim_auxiliary_evaluation",c)


def budget():
    jobs=read(OUT/"logs/gpu_budget.json")
    assert all(q["status"] is not None for q in jobs)
    assert sum(q["wall_s"] for q in jobs)<=7200
    with (OUT/"logs/resource_ledger.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("type","host","card","uuid","wall_s","gpu_h","phase","status"))
        for b in jobs:
            w.writerow(("GPU",b["host"],b["card"],b["uuid"],b["wall_s"],b["wall_s"]/3600," ".join(b["work"]),b["status"]))
        for s in (250,500,1000):
            for typ,name in (("reconstruction",f"reconstruction/receipt_{s}.json"),("ALIGNN",f"evaluators/receipt_{s}.json")):
                q=read(OUT/name)
                w.writerow(("CPU","compute-2","","",q["wall_s"],0,f"{typ} {s}",0))
        for s in ("1M","5M"):
            q=read(OUT/f"evaluation_aux/{s}_receipt.json")
            w.writerow(("CPU","compute-2","","",q["wall_s"],0,f"MatterSim {s}",0))
    return sum(q["wall_s"] for q in jobs)/3600


def choice(probes,gpu_h):
    bs=lambda t,met="ALIGNN":M[f"A3s{t:04}"]["metrics"][met]
    a=C["A3s0500_minus_A0s0000"]
    b=C["A3s0500_minus_A2s0500"]
    k=C["A3s0500_minus_A2s1000"]
    s=C["A3s0500_minus_A4s0500"]
    p=probes["A3s2000"]["stats"]["global_"]
    early=probes["A3s0250"]["stats"]["global_"]
    final=M["A3s2000"]
    e2=M["A2s2000"]
    diff=D["A3s2000_minus_A0s0000"]["ALIGNN"]
    fall={}
    for arm in ARMS:
        fall[arm]=next((i for i in STEPS if C[f"{arm}s{i:04}_minus_A0s0000"]["ALIGNN"]["novel"]["centered95"][1]<0),None)
    x=["# 下一算法选择","",
       "**唯一推荐普通早停的独立复核。** 目标是验证已有前、中期权重是否在未用于选点的请求、训练 Seed 和两套评价中保持联合产出与严格库外产出。P77 提供一个具体的时间段供检验。",
       "",
       f"BSP Step 500 对冻结的 ALIGNN 和 P0 联合差分别为 {ci(a['ALIGNN']['joint'])} 与 {ci(a['P0']['joint'])} pp。它相对同为 500 步的 K=2 MTP 的差为 {ci(b['ALIGNN']['joint'])} 与 {ci(b['P0']['joint'])} pp。对 K=2 Step 1000，两差为 {ci(k['ALIGNN']['joint'])} 与 {ci(k['P0']['joint'])} pp。发现来自同一训练 Seed 的完整时间点回溯。单点不能无偏地估计早停策略。",
       ""]
    x+=table(["方向","实际证据","主要边界","排序"],[
      ["普通早停","BSP 在 500 步有实际联合信号，K=2 在 1000 步双代理相近且库外更多","P64 已有早停强对照，需冻结验证选步并用独立面板","唯一保留"],
      ["KL 保持","最终 raw/C2 KL 同时上升，熵与外部分布 NLL 退化","KL 与端点的关联无干预验证，也可能保留无用分布","待早停复核"],
      ["选择性参数更新","多个区块共同移动","单块准入未过，无局部恢复端点","暂不做"],
      ["LoRA / Adapter","当前参数变化广，减少更新幅度在理论上可控","本轮缺少低秩反事实与等算力端点","暂不做"],
      ["Replay","后期训练集 E3 回现增多","训练集记忆与 replay 的作用方向还没有适配数据证据","暂不做"],
      ["数据选择/增强","训练集局部重复，高频回现","P27 与 P29 已有有限负面端点，未发现特异的数据干预","暂不做"],
      ["多任务梯度改良","BSP 固定批 5 个探针 3 个全局负余弦","MLE 也退化，作用可能重叠，未因果验证","暂不做"],
    ])
    x+=["最小复验先冻结一个普通验证集早停规则，保留 Step 0、默认末步、强 K=2 和温度对照。在相同验证请求的联合产出及严格库外并行护栏下选步，独立测试时每个训练 Seed 至少 300 条配对请求，先复用身份一致的历史权重。严格库外下降超过 -2 pp 或主/辅助评价方向相反时，停止把当前信号扩为新算法。固定 Step 500 只作为回溯推导出的候选点，与独立选点的正式结果分开。执行本轮无需新模型训练，后续新训练须另立预算。"]
    x+=["若普通早停已能在独立样本上获得可复现收益，保留训练预算节省与端点权衡的结果。新增模型机制需证明在同计算下能进一步提高严格库外与联合产出，当前无此证据。"]
    save("next_algorithm_selection",x)

    y=["# P77 最终裁决","",
       f"**CONDITIONAL GO，仅复核普通早停。** 完成 Step 250、500、1000 四臂各 300 条新配对生成，复用已锁定的 Step 0 和 2000。两张 compute-2 H20 实际持卡合计 {gpu_h:.4f} GPU·h，低于 2 上限。全流程无 MatterGPT 梯度更新。",
       "",
       f"首个严格库外下降且中心化 95% 区间上界低于零的已测步号，MLE {fall['A1']}、K=2 {fall['A2']}、BSP {fall['A3']}、Shuffled {fall['A4']}。这给出可见时间区间，更早的真实起点未知。",
       "",
       f"BSP 的严格库外率和 ALIGNN 联合率从 Step 250 的 {bs(250)['novel']:.2f}% / {bs(250)['joint']:.2f}% 到 Step 500 的 {bs(500)['novel']:.2f}% / {bs(500)['joint']:.2f}%，至 Step 2000 为 {bs(2000)['novel']:.2f}% / {bs(2000)['joint']:.2f}%。与同目标冻结对照相比，Step 500 的双代理联合产出有正向信号。两个有竞争力的早期时点对比仍不确定。"]
    items=[
        ("最早见到什么",f"第 250 步已在三个臂看到严格库外下降，K=2 首个同期区间排零在第 {fall['A2']} 步。整体下降在 1000–2000 加重。"),
        ("Step 250 BSP vs 2000 BSP",f"ALIGNN 联合 {ci(C['A3s0250_minus_A3s2000']['ALIGNN']['joint'])} pp，P0 {ci(C['A3s0250_minus_A3s2000']['P0']['joint'])} pp，严格库外 +26.33 pp。"),
        ("早期属性与库外能否兼得","Step 250 有独立属性探针收益，且库外远高于末步，仍低于冻结 5.00 pp。Step 500 的双代理产出获益伴随同样冻结差，保留能力有折中。"),
        ("K=2 保持更多库外",f"末步 K=2 的训练集匹配 {e2['exposure']['train']:.2f}%，低于 MLE 的 {M['A1s2000']['exposure']['train']:.2f}%。其固定前缀熵 {probes['A2s2000']['stats']['global_']['entropy_raw']:.4f} 高于 MLE {probes['A1s2000']['stats']['global_']['entropy_raw']:.4f}。机制关联尚未操纵。"),
        ("训练集记忆",f"BSP 训练集匹配 1.67%→4.33%→9.00%→{final['exposure']['train']:.2f}%。末步 {final['diag']['train_exact_token_rows']} 个请求逐 Token 对应训练见证。其他 E3 见证可有异表示或不同 E2。"),
        ("直接退化成分",f"末步 BSP 相对冻结，ALIGNN 联合变化的 r/u/n/h 贡献依次 {diff['r']:+.2f}/{diff['u']:+.2f}/{diff['n']:+.2f}/{diff['h']:+.2f} pp。库外减少最主要，随后是重复，合理率在本对照中略升。"),
        ("概率集中",f"BSP raw 熵从冻结 {probes['A0s0000']['stats']['global_']['entropy_raw']:.4f} 降至末步 {p['entropy_raw']:.4f}，Top-1 为 {p['top1']:.4f}。K=2 在最早点原始熵短期升高。"),
        ("raw 与合法 KL",f"BSP 第 250 步 {early['kl_raw']:.4f}/{early['kl_c2']:.4f}，末步 {p['kl_raw']:.4f}/{p['kl_c2']:.4f}，均按同输入聚合。合法集合重归一化仍表现出漂移。"),
        ("属性表征发生时间","最早测得第 250 步 BSP 独立线性探针 MAE 0.2596 eV/atom，冻结 0.4773，末步 0.2534。"),
        ("与生成退化的同步性","属性探针在 250 步已大幅改善。库外最剧烈下降在 1000–2000，条件控制与表征水平未完全同步。"),
        ("参数和层级","BSP 16 层共同位移。块 CKA 0.8821–0.9472，监督梯度前部较强，位移和表征见完整层报告。"),
        ("是否具有因果证据","暂无参数归因实验。梯度余弦、训练集匹配和 Shapley 是独立观察。"),
        ("局部权重恢复", "NOT RUN。单块定位门未找到候选，保持旧历史整组恢复对照。"),
        ("恢复后属性收益", "NOT RUN，当前量不出保留比例。"),
        ("早停是否足够","早停能少损失一部分库外产出。可复现策略能否超过固定温度、强 K=2 与冻结仍需独立对照。"),
        ("LoRA/选择性更新","暂无局部参数因果证据，暂不安排。"),
        ("KL 训练","分布漂移令其有理论依据，当前先测试更简单的早停。"),
        ("与 WiSE-FT 不同","本轮发现的是训练中期时间点和分布变化。未实施不同的保持算法，历史融合的正式效果保留。"),
        ("MatterSim 辅助","640 次 CPU 单点有限。缺可比元素参考口径，并且 D1 无同组成材料对。独立形成能排序或精确率暂无补充。"),
        ("下一步只做一个","普通验证集早停的独立对照，复用已存中早期权重优先。"),
        ("改进空间","先判断已有简单方法能否保留严格库外产出，再讨论是否有额外优化空间。"),
        ("第二创新点","目前证据支持一个可复核机会，尚未证明新的计算机算法贡献。"),
    ]
    y+=table(["问题","证据与局限"],[[i+1,a+ "。 "+ b] for i,(a,b) in enumerate(items)])
    y+=["一组训练权重和多个配对请求组，同一实验面板上多个检查点属于探索性回溯。CI 为请求组中心化 Bootstrap。没有把代理联合当成真实 DFT，也没有把训练匹配上升归因于灾难性遗忘。",
       "",
       "[完整配对结果](P77_checkpoint_generation_results.md) · [漏斗](P77_degradation_decomposition.md) · [下一步](P77_next_algorithm_selection.md) · [GPU/CPU 收据](../logs/resource_ledger.csv)"]
    save("final_decision",y)
    dump(OUT/"analysis/decision.json",dict(result="CONDITIONAL GO",recommended="ordinary early stopping with independent frozen evaluation",
       earliest_detectable_strict_decline_step=fall,gpu_hours=gpu_h,new_requests=3600,training_seeds=1,
       weight_recovery="NOT RUN",mattersim="CPU fixed structure only",old_training_and_generation_read_only=True))


def export(probes):
    with (R/"P77_experiment_summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("arm","step","request_n","reasonable_pct","unique_pct","strict_novel_pct","expanded_novel_pct",
          "alignn_joint_pct","p0_joint_pct","alignn_mae","p0_mae","match_train_pct","E2_classes","E3_classes","geometry_mean","tokens_mean",
          "raw_kl","legal_kl","entropy","old_distribution_nll"))
        for q in ORDER:
            t=M[q];a=t["metrics"]["ALIGNN"];p=t["metrics"]["P0"];g=t["diag"];z=probes.get(q,{}).get("stats",{})
            ss=z.get("global_",{})
            w.writerow((q[:2],int(q[3:]),t["n"],a["reasonable"],a["unique"],a["novel"],a["expanded_novel"],a["joint"],p["joint"],
                 a["mae"],p["mae"],t["exposure"]["train"],g["e2_unique"],g["e3_unique"],g["geometry_mean"],t["mean_tokens"],
                 ss.get("kl_raw"),ss.get("kl_c2"),ss.get("entropy_raw"),z.get("panels",{}).get("frozen_output",{}).get("nll")))


def main():
    assert len(M)==18 and STEPS==[250,500,1000,2000]
    gen()
    decomposition()
    p=load_probes()
    assert len(p)==17
    distribution(p)
    recovery()
    mattersim()
    gpu_h=budget()
    choice(p,gpu_h)
    export(p)


if __name__=="__main__":
    main()
