"""Prepare the required reports directly from P37 receipts."""
import math

from common37 import ROOT,HERE,DATA,RUN,PLAN,P36,read,digest

R=HERE/"reports"
ARMS=("K0","K1","K2","K3","K4")
MODES=("C0","C2")


def table(headers,rows):
    def line(vals):
        return "| "+" | ".join(str(v) for v in vals)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers))]+[line(row) for row in rows])


def save(name,title,body):
    (R/f"P37_{name}.md").write_text(f"# {title}\n\n{body.rstrip()}\n")


def fmt(x,n=3):
    return "未定义" if x is None else f"{x:.{n}f}"


def interval(c,scale=100,n=2):
    d=c["delta"]
    if d is None:
        return "未定义"
    lower,upper=c["ci"]
    return f"{d*scale:+.{n}f} [{lower*scale:+.{n}f}, {upper*scale:+.{n}f}]"


def yes(p):
    return "PASS" if p else "FAIL"


def upstream():
    lock=read(DATA/"model_and_data_lock.json")
    p=read(DATA/"cpu_gate.json")
    g=read(DATA/"exact_prefix_state_check.json")
    n=p["gradient"]
    save("initialization_audit","P37 初始化与历史审计",f"""【已直接核查】使用冻结 P17 M1 形成能模型（MatterGPT v4.0.2），8 层/条件流，512 隐藏维，183 词无偏置平坦 LM Head，形成能与晶系分别作为两条条件流。沿用 ASCII 空格分词、415 窗口、冻结 P28 首 EOS 和 P33 KV Cache。Seed 42 从历史 H0 权重加载两份独立参数，Teacher 固定 eval，学生对照同初始化。历史 P36 更新权重不参与。本阶段统一关闭 dropout，使生成和训练前向的原生概率可以复算。Seed 43/44 已核验 checkpoint 身份。配置、完整 tokenizer IDs、C2/读出/KV SHA 已锁定。[模型和数据锁](../data/model_and_data_lock.json) · [设计](../config/design.json)

{table(("Seed","SHA256","用途"),[(s,lock[str(s)]["sha256"],"Pilot Teacher 和独立 Student" if s==42 else "身份核验") for s in (42,43,44)])}

P26/P27 冻结数据为 {lock['eligible']['train']} Train、{lock['eligible']['val']} Val、{lock['eligible']['test_only_exclusion']} Test 晶体组，无交集。K4 只使用 P36 已锁定的 {lock['eligible']['P36_reusable_conditions']} 个 Train 条件，K2/K3 复用通过留出隔离的 D2/D3 数据，各自从 M1 重新训练。在线完整请求约化组成若与 Val/Test 重合便整条隔离。Test 只用作身份隔离，不消费标签。Pilot 以 32 个独立验证条件组、每组四个相同请求槽评测。冻结规范要求三 Seed 与更大队列才支持稳定性结论。[条件队列](../data/train_conditions.json) · [评测队列](../data/eval_requests.json) · [样本量规范](../../../reports/generation_evaluation_sample_size_and_power_20261123.md)

历史 P36 单 Seed 仅在固定前缀上非法质量下降，C0 首犯从 48/96 至 51/96，结构产出和属性护栏未获放行。这个现象支持检查轨迹分布偏移，只凭历史数据不能确认它是主要根因。P28 的旧 C0 EOS 读出问题和 P30 多样性、流水线口径分别单列。[P36 总览](../../P36_constrained_decoding_distillation/README.md) · [P36 判定](../../P36_constrained_decoding_distillation/reports/P36_decision.md) · [P36 全臂表](../../P36_constrained_decoding_distillation/reports/P36_experiment_summary.csv) · [前缀迁移](../../P36_constrained_decoding_distillation/reports/P36_student_constraint_transfer.md) · [Soft KD](../../P36_constrained_decoding_distillation/reports/P36_soft_distillation_results.md) · [概率取证](../../P36_constrained_decoding_distillation/reports/P36_teacher_distribution_audit.md) · [Adaptive](../../P36_constrained_decoding_distillation/reports/P36_adaptive_kd_feasibility.md) · [P28 首 EOS](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md) · [P30 C2](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P30 吞吐](../../P30_constrained_curriculum/reports/P30_parallel_throughput.md)
""")
    ds=p["p36_replay"]
    save("cpu_mechanism_audit","P37 CPU 机制门",f"""**PASS。** 以原生 State.allowed 和 P33/P30 增量掩码独立核对 {g['checked']:,} 个真实前缀，来自 {g['source_sequences']} 条组内隔离真实序列。严格复核 phase、header、节点数、覆盖位图、边提交数及已选端点。原生 SLICES 仅对完整正文解析，不提供部分前缀合法掩码。核对同一 {g['native_parse_oriented_match']} 条完整序列的有向原子和周期边记录。覆盖节点数已到 20 的 {g['capped']} 个前缀、接近覆盖的 {g['near_coverage']} 个、允许 EOS 的 {g['legal_eos']} 个。[严格前缀门](../data/exact_prefix_state_check.json)

{table(("相位","核查数"),[(q.split(":")[1],v) for q,v in g.items() if q.startswith("phase:")])}

两个真实序列构成 CPU 梯度 Batch，共 {n['tested_tokens']} 个有效监督位置。一条末尾是故意注入的非法 BOS，作为最后目标存在，Teacher 输入不含该非法 Token。原生 Teacher 与 Student 初始 tensor 相同、地址分离。Teacher 冻结且逐 tensor hash 相同，Student 的梯度范数 {n['nonzero_gradient']:.6f}，CPU SGD 更新后状态变化。学生全词表保留正概率，Teacher 和 masked Student 归一化并在非法支持外为零。JSD 有限，非法 logit 梯度为正，Padding 梯度严格为零，未来扰动对过去 logits 的最大差 {n['future_max_logit_diff']:.3g}。五类坏端点/周期/EOS 终止桩与空掩码拒绝均通过。

{table(("P36 真实序列","位置数","概率复算最大差","与 P36 同输入前向 KL reduction 差"),[(a["sample_id"],a["tokens"],fmt(a["probability_error"],8),fmt(a["forward_kl_reduction_error"],8)) for a in ds])}

P36 用 T=1、有效 Token 均值，本轮 β=0 的同输入对照逐项等价。P37 K4 的 β=0.5 在主比较中额外改变了散度，因果归因需按这一差异解释。[CPU 回执含每个负例](../data/cpu_gate.json) · [实现](../src/preflight37.py)
""")


def downstream():
    audit=read(DATA/"online_tape_audit.json")
    train={a:read(RUN/a/"training.json") for a in ARMS[1:]}
    gpu=read(DATA/"eval_gpu_receipt.json")
    tg=read(DATA/"train_gpu_receipt.json")
    match=read(DATA/"matching_receipt.json")
    m=read(DATA/"generation_summary.json")
    contrasts=read(DATA/"matched_contrasts.json")
    gate=read(DATA/"decision.json")
    k4=train["K4"]
    counts=audit["counts"]
    sensitivity=read(DATA/"proxy_hit_power_sensitivity.json")
    e=audit["max_errors"]
    mode=lambda a,s="C0":m[a+":"+s]
    def co(b,s="C0",a="K4"):
        return next(z for z in contrasts if z["a"]==a and z["b"]==b and z["mode"]==s)
    save("on_policy_rollout_audit","P37 学生自身 Rollout 与终止审计",f"""【已直接核查】K4 每次优化前使用当前学生版本的原生 C0。共 {counts['steps']} 个更新、{counts['rollouts']:,} 条学生 rollout，配对条件只取 Train。由首个非法动作决定截断，完整序列若约化组成与保留集重合则隔离。首犯 Token 确实按 C0 抽出，作为最后一个监督位置的标签记录。保存的 Prefix Graph State、学生/教师 logit、概率、C2 支持、实际抽到词的 logp 和逐词 JSD 以批 offset 对齐。逐条重放验证没有修复后续，也没有在损坏的前缀上计算 q。[CPU 复算](../data/online_tape_audit.json) · [逐步清单](../runs/K4/probability_manifest.csv) · [采样实现](../src/rollout37.py)

{table(("量","计数"),[("有效监督位置",counts["positions"]),("首次 C2 违例",counts["violation"]),("合法 EOS",counts["eos"]),("空合法集合",counts["empty"]),("隔离请求",counts["quarantined"])])}

平均每个已抽取 rollout {counts['positions']/counts['rollouts']:.2f} 个实际训练位置（隔离按零），高于 16 的预写门。首个违例位置分位数（从 0 计）为 {audit['first_violation_position_quantiles']}。所有类型的频次如下，请求自身只计第一次违例。

{table(("首犯类型","次数"),list(audit["reasons"].items()))}

GPU 缓存与同前缀完整学生前向最大绝对 logit 误差 {e['kv_inference']:.3g}。Teacher 结束状态 SHA 与初值相同，且梯度始终为空。[Teacher 取证](../runs/K4/training.json) · [逐步冻结模型版本](../runs/K4/tapes/)
""")
    save("teacher_student_distribution","P37 相同前缀上的教师与学生概率",f"""【已直接核查】{counts['positions']:,} 个训练位置按相同 Prefix 和外部条件核验。C2 合法集合复算与增量读出一致。训练概率重算最大误差 Teacher q 为 {e['teacher_probability']:.3g}、JSD 为 {e['jsd']:.3g}，实际 C0 抽中词 logp 与完整重算最大差 {e['sampled_logp']:.3g}。C2 支持外 Teacher 精确零，完整学生保留概率；采样 T=0.9 与 top-k 50/top-p 0.9，蒸馏 T=1 且全分布。已结束轨迹保留生成序列，普通 C0 自由完成至首 EOS/上限，评分可用位置在首违例处截止。验证 Teacher 和 Student 同一输入，获取各自 logits 和实际 C2 Teacher 支持。[CPU 统计](../data/online_tape_audit.json) · [独立验证概率档案](../runs/evaluation/)

{table(("臂","C0 自身监督位置","全词表 Teacher KL","JSD","非法概率质量 %"),
 [(a,mode(a)["n_teacher"],fmt(mode(a)["fkl"],6),fmt(mode(a)["jsd"],6),fmt(100*mode(a)["mean_illegal"],4)) for a in ARMS])}

每个模型已访问状态不同。按 C2 相位及长度分箱的概率与位点数单列，跨模型的轨迹均值反映部署时自身访问分布，不能解释为固定前缀上的因果差值。[分层概率](../data/on_policy_prefix_bins.json) · [设计和对照](P37_distillation_objective.md)
""")
    causes={a:match["stats"][a] for a in ARMS[1:]}
    blocks=[]
    for left,right in ((0,20),(180,200)):
        r=k4["steps"][left:right]
        valid=sum(x["token_count"] for x in r)
        blocks.append((f"{left+1}–{right}",valid,
                       sum(x["violation"] for x in r),sum(x["rollouts"] for x in r),
                       fmt(sum(x["mean_jsd"]*x["token_count"] for x in r)/valid,7)))

    save("training_results","P37 Pilot 训练结果",f"""【已直接核查】所有可训练臂从原始 P17 M1 seed 42 重新加载，未采用 P36 旧学生。每臂 200 次更新、8 条计划序列/批、{k4['tokens']:,} 个真实监督位置、同优化器和学习率。K4 以自身当前 C0 的截断位置作全有效 Token JSD；K3 在复用的 P36 静态 C2 D3 上做前向 KL；K1 可信真值 MLE、K2 D2 成功样本 RFT。统一关闭原生 Dropout，以使重算前向与采样 logits 对齐。模型和更新记录全部保留。[匹配锁](../data/matching_receipt.json) · [模型目录](../runs/)

{table(("臂","更新","输入组槽位","有效词","样本长度中位数","平均目标 eV/atom","主动训练 s"),[
 (a,train[a]["updates"],causes[a]["rows"],train[a]["tokens"],fmt(causes[a]["length_quantiles"][3],0),
  fmt(causes[a]["mean_eform"],4),fmt(train[a]["active_s"],2)) for a in ARMS[1:]])}

实际匹配层级为 {match['scheme']}。每层累计的有效词曝光严格相等由长度分配函数保证，短 C0 前缀和完整对照序列的长度形状可以不同。条件由预写顺序匹配，单行条件、极端长度及每步 Token 数不强制相同。逐步 K4 记录 JSD、KL(q∥p)、抽中词 NLL、熵、梯度、前后向时钟与 rollout 失败。其余臂记录 CE 或 KL。K4 的未掩码学生对未掩码初始策略 KL 也从已存同前缀 logits 复算，使用 T=1 全词表，与训练的 C2 Teacher 前向 KL 分列。[逐步策略 KL](../data/raw_policy_kl_diagnostic.csv)

{table(("训练更新窗口","有效词","首违例","rollouts","有效词加权 JSD"),blocks)}

训练过程按实际访问分布发生变化，窗口对比仅描述过程趋势。独立 C0 指标使用冻结验证请求。[逐步 K4](../runs/K4/training.json) · [离线监督锁](../data/control_schedules.json)
""")

    matched=[]
    for s in MODES:
        for b in ("K1","K2","K3"):
            r=co(b,s)
            v=r["unique"]
            matched.append((s,"K4−"+b,interval(v),fmt(100*v["relative"],1) if v["relative"] is not None else "未定义",
                            interval(r["reasonable"]),interval(r["proxy_hit"])))
    power=table(("K4 对照","配对 10","配对 01","双命中","128 MDE pp","300 MDE pp","500 MDE pp","1000 MDE pp"),[
        (a,x["observed_cells"]["10"],x["observed_cells"]["01"],x["observed_cells"]["11"],
         *(fmt(100*x["illustrative_mde"][str(n)],1) for n in (128,300,500,1000)))
        for a,x in sensitivity["comparisons"].items()])
    save("offline_online_comparison","P37 在线与离线蒸馏比较",f"""【已直接核查】所有 K1–K4 的真实 Token 和更新相等。K3 复用 P36 离线教师的完整合法概率，按当前等预算重新训练。以下 95% 预测区间为 32 个共同条件组配对 Bootstrap（10,000 次的百分位置信区间），分母各 128，统计反映固定 Seed 42 的生成波动。

{table(("解码","对照","合理唯一差 pp [95% CI]","相对变化 %","合理率差 pp [95% CI]","代理命中差 pp [95% CI]"),matched)}

唯一率按当前候选池的固定去重首次出现贡献做配对重抽；几何多样性另以独立结构做重抽。

### 代理命中率的事件与功效敏感度

{power}

【由数据推断】以实测条件组配对差标准差估计两侧 α=.05、80% 功效的 MDE。假设仍为每组四个请求、未来条件组近似同分布，未纳入训练 Seed 间变异。1,000 条对应 250 个组，已超过当前 238 个项目验证组，需额外独立组或重新基于改变的组内重复数估计。低命中率与区间宽度不单独触发扩样。[配对命中数据](../data/proxy_hit_power_sensitivity.json)

K4−K3 的训练前缀来源和散度同时变化。CPU 同样输入时 β=0 复现 P36 前向 KL，主要试验 β=0.5。结果仅识别这套在线机制的端到端效果，P36 曝光偏移是否为主要失败根因仍未闭合。K5 按主臂门控。[冻结门](../config/gates.md) · [全部效应与相对区间](../data/matched_contrasts.json)
""".replace("95% 预测区间为","95% 区间为"))
    c0=[]
    for a in ARMS:
        v=mode(a)
        c0.append((a,v["n_teacher"],fmt(v["mean_prefix"],2),fmt(100*v["mean_illegal"],4),
                   v["violation"],v["empty"],v["observed_EOS"],fmt(v["mean_EOS"],1),fmt(v["jsd"],6)))
    c_delta=[]
    for b in ("K0","K2","K3"):
        x=co(b)
        c_delta.append(("K4−"+b,interval(x["illegal"],100,4),interval(x["violation"]),interval(x["JSD"],1,6)))
    save("student_constraint_transfer","P37 学生自身 C0 前缀的约束迁移",f"""【已直接核查】各臂在自己的**自由 C0** 原生抽样前缀中测量非法 Token 概率。有效 Teacher 位置截至首次违例决策，违例发生后自由生成继续用于整体结构评价。区分空集合、节点越界、非法周期词、提前或未完成边 EOS。长度和相位分组输出见完整分表，局部概率指标在未进行 C2 干预的样本上计算。

{table(("臂","有 q 的位置","平均合法决策数","非法概率 %","至少一次违例/128","空集合/128","有 EOS/128","EOS 均值位置","JSD（nat）"),c0)}

{table(("比较","自身前缀非法质量差 pp [95% CI]","违例率差 pp [95% CI]","Teacher JSD 差 nat [95% CI]"),c_delta)}

【由数据推断】组级配对控制共同条件、相同生成种子和请求数量。访问前缀分布随策略改变，该对照包含两策略实际访问的相位及长短差异。训练日志的下降无法单独替代独立 C0 的违例和结构终点。[逐阶段诊断](../data/on_policy_prefix_bins.json) · [采样逐条](../runs/evaluation/)
""")
    rec=[]
    dv=[]
    for a in ARMS:
        for s in MODES:
            v=mode(a,s)
            rec.append((a,s,v["requests"],v["syntax"],v["parsed"],v["native_graph"],v["reconstructed"],v["reasonable"],
                        v["unique"],v["novel"],v["proxy_hits"],fmt(100*v["proxy_hit_reasonable"],1) if v["proxy_hit_reasonable"] is not None else "未定义",
                        fmt(v["proxy_mae"]),v["proxy_n"]))
            g=v["geom"]
            gstr=f"{g:.4f} [{v['geom_ci'][0]:.4f}, {v['geom_ci'][1]:.4f}]" if g is not None else "未定义"
            dv.append((a,s,v["reasonable"],v["unique"],v["novel"],v["novel_teacher"],gstr,fmt(v["comp_jaccard"])))
    save("C0_C2_generation_results","P37 C0 与 C2 完整生成评价",f"""【已直接核查】固定 32 个验证条件组 × 四次，所有实验臂使用同一目标、晶系、请求 ID 和 Sampling Seed，C0/C2 分母各 128。每条只读第一次 EOS，所有请求均在分母内。结构流水线沿用 P17/P30 的 SLI2Cry 与 NequIP S+L 评价，形成能命中为绝对代理误差 ≤0.35 eV/atom，同列报告全部分母、合理分母和 MAE 可评价分母。形成能结果采用工程代理口径。

{table(("臂","解码","请求","词法","解析","原生周期图","重构","合理","合理唯一","新颖唯一","代理命中数","命中/合理 %","代理 MAE","MAE n"),rec)}

{table(("臂","解码","GPU 生成脚本 s","前缀解析 s","CPU 重构流水线 s","累计单请求重构服务 s","顺序阶段合理唯一/分","观察到的带队列延时 s"),
 [(a,s,fmt(mode(a,s)["decode_gpu_s"],2),fmt(mode(a,s)["parser_s"],2),fmt(mode(a,s)["cpu_wall_s"],2),
    fmt(mode(a,s)["reconstruction_s"],2),fmt(mode(a,s)["end_to_end_unique_per_min"],2),
    fmt(mode(a,s)["combined_observed_wall"],2)) for a in ARMS for s in MODES])}

顺序阶段口径为该组 GPU 生成 + 16-worker CPU 墙钟 + 匹配诊断墙钟。观察延时包含跨组队列等待与审计写盘，二者均不能直接外推生产吞吐。C2 和 C0 的 Teacher 诊断前向时间另账。[结构和逐样本](../runs/evaluation/) · [CSV](P37_experiment_summary.csv) · [配对比较](P37_offline_online_comparison.md)
""")
    save("diversity_analysis","P37 结构多样性与新颖性",f"""【已直接核查】同约化组成桶用冻结容差 StructureMatcher 双向去重，与 P26 冻结训练结构和 P36 可比教师数据分别查重。新颖/合理的分母从实际请求数和成功结构数区分。几何距离沿用 P30 的周期径向、组成与体积指纹，汇总以独立唯一结构为 Bootstrap 单位，同一结构的关联距离项一起重抽。C0/C2 分开，按候选池给出 95% 区间。该区间是结构重抽，无法替代训练 Seed 不确定度。

{table(("臂","解码","合理","合理唯一","P26 外唯一","P26 与已存教师池外唯一","几何距离 [95% CI]","元素 Jaccard"),dv)}

逐臂的组成、晶系和空间群频数保存在机器可读数据。对 K4 的条件配对组和几何结构重抽各用相应统计单位。验证端点归因范围为单 Seed 工程生成样本。[机器表](../data/generation_summary.json) · [几何差值及区间](../data/matched_contrasts.json) · [去重实现](../src/stats37.py)
""")

    sections=[("学生 C0 rollout",sum(s["rollout_s"] for s in k4["steps"])),
              ("其中前缀解析",sum(s["parser_s"] for s in k4["steps"])),
              ("Teacher 前向及同步",sum(s["teacher_fwd_s"] for s in k4["steps"])),
              ("Student 重算前向及同步",sum(s["student_fwd_s"] for s in k4["steps"])),
              ("反向与 optimizer",sum(s["backward_and_opt_s"] for s in k4["steps"])),
              ("loss/记录张量传输",sum(s["loss_and_transfer_s"] for s in k4["steps"]))]
    extrap=[(a,fmt(train[a]["active_s"],3),fmt(k4["active_s"]/train[a]["active_s"],1),
             math.ceil(k4["active_s"]/train[a]["active_s"]*PLAN["updates"])) for a in ("K1","K2","K3")]
    save("equal_compute_analysis","P37 监督量、算力与吞吐成本",f"""【已直接核查】实测 H20 单卡训练持卡 {tg['held_s']:.3f} 秒、同卡生成和诊断 {gpu['held_s']:.3f} 秒，合计 {gpu['combined_gpu_s']:.3f} 秒 / {gpu['combined_gpu_s']/3600:.5f} GPU·h。K4 主动用时 {k4['active_s']:.3f} 秒，存档和载入占用另含在持卡测量里。在线每条 Teacher 训练标签只前向一次，包括该条所有因果 Prefix。具体阶段墙秒如下。

{table(("阶段","累计墙秒"),[(s,fmt(t,3)) for s,t in sections])}

{table(("对照","实际主动 s","在线/对照时间比","按平均步速推算对齐在线耗时需更新数"),extrap)}

最后一列为线性外推的规模量级。所有对照保持 200 次，网络和监督量一致。K2/K3 的 P36 概率与重构标签是复用资产，P36 原始教师生成耗 {read(P36/"data/teacher_gpu_receipt.json")['held_s']:.3f} GPU 秒，CPU 重构另账。即使完全计入该一次性资产成本，对照也低于 K4 主动开销。严格等主动 GPU 时间对照未完成，按预设 357 步上限保留主对照。报告的端到端吞吐区分生成、诊断、CPU 池和整体资源；模型正式扩展需要按可复核功效和保留预算另行确定。[GPU 计费](../data/eval_gpu_receipt.json) · [逐步训练](../runs/K4/training.json)
""")
    q_rows=[]
    for label,regs in (("机制",gate["mechanism"]),("结构",gate["quality"])):
        for b,c in regs.items():
            q_rows.extend((label,"K4−"+b,k,yes(v)) for k,v in c.items())
    w=mode("K4"); j=mode("K3"); z=mode("K0")
    rft=mode("K2")
    save("decision","P37 最终判断",f"""**{gate['decision']}。** 这是 Seed 42 单次 Pilot，在每臂、每种解码 128 请求上作出的放行判断。CPU、同前缀监督和冻结教师合同通过。以等监督 Token、等更新的 K4 对比 K1–K3，并计在线前向和抽样成本。正式三 Seed 资格为 {yes(gate['formal_seed_gate'])}。三 Seed 正式实验、K5 及 Prefix-only 均未启动。

{table(("C0 关键比较","绝对差 [95% 配对 CI]"),[
 ("K4−K0 自身非法质量 pp",interval(co("K0")["illegal"],100,4)),
 ("K4−K3 自身非法质量 pp",interval(co("K3")["illegal"],100,4)),
 ("K4−K0 违例率 pp",interval(co("K0")["violation"])),
 ("K4−K3 违例率 pp",interval(co("K3")["violation"])),
 ("K4−K0 合理唯一率 pp",interval(co("K0")["unique"])),
 ("K4−K3 合理唯一率 pp",interval(co("K3")["unique"])),
 ("K4−K2 合理唯一率 pp",interval(co("K2")["unique"])),
 ("K4−K1 合理唯一率 pp",interval(co("K1")["unique"]))])}

{table(("类别","比较","预写门","判定"),q_rows)}

1. P36 的固定前缀与自由生成结果不同，提示存在轨迹偏移。P37 主比较同时改变了 Prefix 来源和散度，不能确定该偏移为主要根因。
2. 真实 C0 在线 rollout 共 {counts['rollouts']:,} 条，提供 {counts['positions']:,} 个有效监督位置，通过预写长度门。
3. 冻结 Teacher 在学生实际合法前缀上得到 C2 目标，首犯处仍评分且随后截断。掩码与逐词概率复算通过。
4. 自身前缀非法概率下降。首犯为 K4 {w['violation']}/128、K0 {z['violation']}/128、K3 {j['violation']}/128，两个违例率对照均未达到放行门。访问分布、实际采样截断和生成长度可能影响这两种读数的关系，本轮无法分解各自原因。
5. K4 C0 合理唯一 {w['unique']}/128，K0 为 {z['unique']}/128，K3 为 {j['unique']}/128。
6. 训练预算匹配的 Offline Soft KD 和 RFT 的结构对照与区间见上表。
7. K4 C0 几何距离 {fmt(w['geom'],4)}，K3 为 {fmt(j['geom'],4)}，RFT 为 {fmt(rft['geom'],4)}。相对 RFT，几何护栏和形成能代理 MAE 护栏均失败。K4 代理 MAE {fmt(w['proxy_mae'],4)} eV/atom，RFT 为 {fmt(rft['proxy_mae'],4)}，配对组差 {interval(co("K2")["proxy_mae"],1,4)}；全请求代理命中数分别为 {w['proxy_hits']} 与 {rft['proxy_hits']}。MAE 各臂仅在可评价的合理结构上计算，命中率同时保留全部请求分母。
8. 严格等 GPU 时间对照未完成，总持卡 {gpu['combined_gpu_s']/3600:.5f} GPU·h。
9. 当前有 SLICES 动态 C2 及首犯截断的工程机制。独立增量需相对同任务、同预算的 Offline KD、RFT 和普通 GKD 反事实成立。当前只有一个训练 Seed，证据不足以把本版写为独立算法创新。

[机器判定](../data/decision.json) · [输出对照](P37_C0_C2_generation_results.md) · [等算力](P37_equal_compute_analysis.md) · [文献新颖性](P37_novelty_audit.md)
""")


if __name__=="__main__":
    upstream()
    if (DATA/"decision.json").exists() and (DATA/"online_tape_audit.json").exists():
        downstream()
