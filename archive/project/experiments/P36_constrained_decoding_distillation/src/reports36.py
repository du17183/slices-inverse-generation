"""Publish auditable P36 pilot outcomes without promoting validation to a Test result."""
import math
from pathlib import Path

from common36 import HERE,DATA,RUN,PLAN,ROOT,SEED,read,digest

R=HERE/"reports"
ARMS=("K0","K1","K2","K3","K4")


def table(cols,rows):
    def f(r):
        return "| "+" | ".join(str(i) for i in r)+" |"
    return "\n".join((f(cols),f(["---"]*len(cols)),*(f(r) for r in rows)))


def w(name,s):
    (R/f"P36_{name}.md").write_text(f"# {s.rstrip()}\n")


def number(x,n=3):
    return "未定义" if x is None else f"{x:.{n}f}"


def ci(x,scale=1,n=3):
    return f"{scale*x['delta']:+.{n}f} [{scale*x['ci'][0]:+.{n}f}, {scale*x['ci'][1]:+.{n}f}]"


def checkmarks(dictionary):
    return table(("门禁","结果"),[(k,"PASS" if x else "FAIL") for k,x in dictionary.items()])


def upstream():
    idents=read(DATA/"identities.json")
    contract=read(DATA/"cpu_contract.json")
    for i in idents.values():
        assert digest(ROOT/i["checkpoint"])==i["sha256"]
    w("initialization_and_data_audit",f"""P36 初始化与隔离审计

【已直接核查】严格冻结 MatterGPT v4.0.2 的 Backbone、183 词 ASCII 空格分词和 415 宽度。P17 对应 M1 均是各自 P14 初始化后追加 500 步的工程检查点。Seed 42 strict CPU 加载并逐 tensor 比较。K0/Teacher 只做推理，K1–K4 每次从同一 seed 42 SHA 独立 strict 加载后更新。43 和 44 仅核验身份与复用保存状态做校准分析。[初始化代码](../src/model24_note.md) · [配置词表和 SHA](../data/identities.json)

{table(("Seed","SHA256","角色"),[(s,v["sha256"],"Teacher、K0 与独立学生初始化" if int(s)==SEED else "预备身份核验与已有前缀校准") for s,v in idents.items()])}

【已直接核查】P26 的入选 P27 形成能快照共 {contract['train_groups']} 个工程训练组、{contract['validation_groups']} 个验证组、{contract['reserved_test_groups']} 个保留测试组。固定按训练形成能分位数与晶系分层抽 {PLAN['teacher_conditions']} 组、每组 {PLAN['samples_per_condition']} 条构造候选请求。独立验证用固定 {PLAN['eval_conditions']} 个验证条件，每个四次配对抽样，及全部真实验证序列的教师前缀。Test 仅提供排除审计所需的结构与字符串身份。无 Test 生成、训练样本或终点评测。形成能值使用现有 MP-20 快照做工程条件，P26 没有逐标签计算方法闭合。代理值只用于结构的条件评价。[P26 数据决策](../../P26_dataset_reconstruction/reports/P26_decision.md) · [教师请求](../data/teacher_requests.json) · [验证请求](../data/validation_requests.json)

| 历史证据 | 本轮继承的边界 |
| --- | --- |
| P16 独立确认 C2 结构产出提升；单位服务产出门未过 | 共用冻结 C2，并独立比较学生 C0 和直接 C2 |
| P17 Cross-Attention STOP | 使用原生 M1，同初始化比较 |
| P27 等算力 STOP；P28 对其首 EOS 重新读取 | 固定训练池与新 C0 首 EOS 读出 |
| P30 在 9 个 checkpoint 上结构产出提升，几何多样性降低 | 单独报告结构多样性与分母 |
| P33 缓存采样分布一致 | 使用同一缓存实现，重新做本模型数值检查 |
| P35 Pointer 冻结头 STOP | 使用原生 LM Head |

[P16 判定](../../P16_constraint_validation/reports/P16_decision.md) · [P16 独立验证](../../P16_constraint_validation/reports/P16_independent_validation.md) · [P17](../../P17_cross_attention/reports/P17_decision.md) · [P27](../../P27_pretrain_transfer/reports/P27_decision.md) · [P28](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md) · [P30 生成](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P30 多样性](../../P30_constrained_curriculum/reports/P30_diversity_analysis.md) · [P33](../../P33_exact_speculative_decoding/reports/P33_distribution_equivalence.md) · [P35](../../P35_factorized_structured_head/reports/P35_decision.md)
""".replace("../src/model24_note.md","../../P24_nlp_training_algorithms/src/model24.py"))

    t=read(DATA/"teacher_data_receipt.json")
    ass=read(DATA/"teacher_candidate_manifest.json")
    counts=t["datasets"]
    failed=[(x["sample_id"],x["assignment"],x["heldout_groups"]) for x in ass if not x["D1"]]
    w("teacher_data_audit",f"""P36 教师样本审计

【已直接核查】{t['N']} 条原始请求来自 {t['groups']} 个训练条件。对首 EOS 读出、C2 受理、SLICES 解析、原生周期图和冻结 SLI2Cry/NequIP S+L 端点分别记录。结构身份由约化组成分桶、StructureMatcher 双向匹配（ltol=.2，stol=.3，angle_tol=5）及首 EOS 文本复核。留出参考只执行身份排除（Val {t['references']['val']}、Test {t['references']['test']}），条件标签未进入教师训练池。结构匹配对照的训练参照含 P26 冻结 {t['references']['train']} 组。无终点的合法序列仅在约化组成与全部留出、其他 D1 均不相交且非基础设施失败时保留，因此在冻结保组成合同下可以排除结构重复。它们仍按 D4 记录为重构失败。[候选与身份](../data/teacher_candidate_manifest.json) · [失败及结构端点](../runs/teacher/outcomes.json) · [审计实现](../src/labels36.py)

{table(("级别","隔离前","可入训练/留档"),[(k,counts.get(k+"_raw","—"),counts[k]) for k in ("D1","D2","D3","D4","D5")])}

D1 中 {t['D1_not_D2']} 条无法作为 Positive-only RFT 的成功样本。原始 D1、D2 的率按全部 {t['N']} 请求计分别为 {100*counts['D1_raw']/t['N']:.2f}% 和 {100*counts['D2_raw']/t['N']:.2f}%。失败从未用生成补位。留出命中与去重明细全部保留。

{table(("排除候选","处理","留出组"),failed)}

教师样本足够验证当前单种子范围，涵盖的是已抽训练条件。C2 受理可以与三维重构失败同时出现。[计数回执](../data/teacher_data_receipt.json) · [概率带](../runs/teacher/probability_manifest.csv)
""")

    d=read(DATA/"teacher_distribution_receipt.json")
    g=read(DATA/"gpu_parity.json")
    c=d["counts"]
    w("teacher_distribution_audit",f"""P36 教师分布审计

【已直接核查】CPU 检查 {contract['real_mask_positions']} 个真实前缀，冻结原始 C2 与快掩码、P35 候选逐项一致。真实 GPU 上 {g['positions']} 个前缀由原生全前向和增量缓存独立计算，最大 logits 差 {g['max_abs_logit']:.3g}，最大 TV {g['max_tv']:.3g}，采样正支持集变化 {g['support_changes']}。采样时逐位置再次核对快掩码与原始 State。异常、空候选和出支持集的词不能进入训练。[CPU 回执](../data/cpu_contract.json) · [GPU 回执](../data/gpu_parity.json)

保存 {c['requests']} 条请求的 {c['active_tokens']:,} 个有效前缀。每条带原始 IDs、首 EOS、原生 logits、合法位图、当前图状态、无截断的概率、实际抽样概率及所选词 logp。复算最大绝对误差为 KD {d['max_errors']['kd_prob_abs']:.3g}、抽样 {d['max_errors']['sample_prob_abs']:.3g}。{c['distinct_positions']:,} 个位置的两分布最大坐标差超过 {d['tol']:.0e}，{c['support_changed_positions']:,} 个位置的支持集不同。训练只使用合法完整分布。没有以截断后的尾零概率替代 C2 非法词零概率。[复算与批 SHA](../data/teacher_distribution_receipt.json) · [概率索引](../runs/teacher/probability_manifest.csv)
""")

    r=read(DATA/"adaptive_reliability.json")
    lines=[]
    for seed,t in r.items():
        for x in t["reliability"]:
            lines.append((seed,x["role"],x["n"],number(x["auc"]["confidence"]),number(x["auc"]["margin"]),
                number(x["auc"]["entropy"]),number(x["ece"]),number(x["cal_ece"]),number(x["avg_calibrated_weight"])))
    w("adaptive_kd_feasibility",f"""P36 置信度自适应可行性

【已直接核查】利用三套固定形成能 M1 在 P35 缓存中的同组验证隐藏和原生 LM 矩阵，重新按 C2 目标计算 Top‑1、margin、负熵。按 Group ID 固定二分，115 组拟合十箱校准，123 组报告；排除 852 个合法集只能选一个词的位置。判定标签是 Top‑1 等于真实 serialization 的词。逐箱 n、平均置信、准确率及校准输出可用于重画可靠性图。

{table(("Seed","位置","n","Top‑1 置信 AUC","margin AUC","−熵 AUC","原 ECE","校准 ECE","平均校准权重"),lines)}

【由数据推断】置信度对同类词内的真实续写匹配有信息。校准正确率作直接权重时，V 的平均权重约 0.44–0.46，U 约 0.89，最困难的结构引用更容易被下调。EOS 和 τ 的校准误差、跨前缀偏移以及“精确还原参考词”与“可重构替代续写”的区别尚未关闭。独立改善固定 Soft KD 的条件未满足，本轮未训练 Adaptive KD。[分箱可靠性数据](../data/adaptive_reliability.json) · [逐词校准数据](../data/adaptive_calibration_tokens.csv)
""")


def downstream():
    data=read(DATA/"generation_summary.json")
    comparisons=read(DATA/"generation_contrasts.json")
    prefixes=read(DATA/"prefix_summary.json")
    pc=read(DATA/"prefix_contrasts.json")
    dec=read(DATA/"decision.json")
    locks=read(DATA/"training_schedule_lock.json")
    eq=read(DATA/"equal_hours_receipt.json")
    teach=read(DATA/"teacher_gpu_receipt.json")
    gpu=read(DATA/"student_gpu_receipt.json")
    teacher_cpu=read(RUN/"teacher/cpu_timing.json")
    cpu_t=read(DATA/"eval_cpu_receipt.json")

    def f(a,m="C0"):
        return data[f"{a}:fixed:{m}"]

    def c(a,b,mode="C0",baseline_mode=None):
        return next(x for x in comparisons if not x.get("equal_gpu") and x["left"]==f"{a}:fixed:{mode}"
                    and x["right"]==f"{b}:fixed:{baseline_mode or mode}")

    def pd(a,b,kind):
        return next(x for x in pc if x["left"]==f"{a}:fixed:{kind}" and x["right"]==f"{b}:fixed:{kind}")

    def gencontrast(arms):
        return table(("比较","解码","合理百分点差 [95% CI]","合理唯一百分点差 [95% CI]","代理命中百分点差 [95% CI]"),
            [(a+"−"+b,m,ci(c(a,b,m)["reasonable"],100,2),ci(c(a,b,m)["unique"],100,2),
                        ci(c(a,b,m)["hit"],100,2)) for a,b in arms for m in ("C0","C2")])

    def marker(flag):
        return "PASS" if flag else "FAIL"

    hard_mark,soft_mark=marker(dec["P36_Hard_GO"]),marker(dec["P36_Soft_GO"])
    sharp=locks["arm_stats"]
    w("hard_distillation_results",f"""P36 Hard Sequence KD

**单 seed 门 {hard_mark}。** K3 对全部 328 条合格 D1 首 EOS 序列做常规下一词 CE；K2 对 314 条 D2 重构合理序列做相同 CE。K3 保留 14 条没有成功重构但身份可隔离的合法序列，实际 {sharp['K3']['non_positive']} 次序列曝光。K1 采样来自 1,847 个审计过的 P27 Train 组。三者均从冻结 K0 初始化，每臂 {sharp['K3']['steps']} 次更新、{sharp['K3']['tokens']:,} 词，完整首 EOS 位置在损失分母内。[训练表及 SHA](../data/training_schedule_lock.json) · [K2 训练回执](../runs/pilot/K2/training.json) · [K3 训练回执](../runs/pilot/K3/training.json)

{gencontrast((("K3","K0"),("K3","K1"),("K3","K2")))}

C0 双主比较需同时超过同预算 MLE 和 Positive-only RFT。配对 CI 在 24 个相同验证条件组上重抽，保留所有失败与固定唯一性首次出现。判定见机器门禁。K3 是已知序列蒸馏方法迁移；即使有生成改善，独立算法贡献还需有 K4 或其他机制的对照收益。[门禁](P36_decision.md) · [数据与区间](../data/generation_contrasts.json)
""")

    w("soft_distillation_results",f"""P36 Soft KD

**单 seed 门 {soft_mark}。** K4 与 K3 使用完全相同的 {sharp['K3']['tokens']:,} 监督位置和顺序。K4 训练目标为 C2 合法全集对未掩码学生的前向 KL。[概率带和检查](P36_teacher_distribution_audit.md) · [K4 训练记录](../runs/pilot/K4/training.json)

{gencontrast((("K4","K0"),("K4","K1"),("K4","K2"),("K4","K3")))}

{table(("固定前缀来源","K4−K0 非法质量，百分点","K4−K3 非法质量，百分点","K4−K3 全词表 Teacher KL，nat"),
    [(k,ci(pd("K4","K0",k)["p_illegal"],100,3),ci(pd("K4","K3",k)["p_illegal"],100,3),ci(pd("K4","K3",k)["kl"],1,4)) 
     for k in ("real","teacher")])}

全词表 KL、集中在合法区域的 KL 与 C0 的结构产出分别判定。与直接 K0+C2 的比较见决策。K5 和额外的按位置子集训练只在主臂放行后执行，本轮只计算了角色分层的固定前缀诊断。[机制对照](P36_student_constraint_transfer.md) · [完整生成报告](P36_C0_C2_generation_results.md) · [预写门](../config/gates.md)
""")

    prefix_rows=[]
    for a in ARMS:
        for kind in ("real","teacher"):
            r=prefixes[f"{a}:fixed:{kind}"]
            prefix_rows.append((a,kind,r["sequences"],r["tokens"],number(100*r["illegal"],3),
                number(100*r["wrong_top1"],3),number(r["kl"],5),number(r["kl_legal"],5),
                number(r["nll"],4),number(r["ppl"],3),number(r["eos_nll"],4),number(100*r["accuracy"],2)))
    w("student_constraint_transfer",f"""P36 学生约束迁移

【已直接核查】真实验证序列与首 EOS 有效的 held-out C2 教师生成前缀使用同一冻结 teacher 分别评分，逐前缀保存 q、学生完整词表概率、学生应用相同 C2 后的概率。Teacher KL 测量真实约束目标与完整学生分布的差异，合法 KL 去掉非法质量贡献。EOS NLL 给首 EOS 目标单列。所有统计均使用原生未截断 FP32 logits。每类 238 个或 24 个固定条件组，样本之间不按 Token 独立抽样。

{table(("臂","前缀","序列","词","非法质量 %","非法 top1 %","全词表 KL","合法集内 KL","NLL","PPL","EOS NLL","正确词 %"),prefix_rows)}

形成能真实验证序列的 NLL 还按长度分箱，C2 受限位置、U/V/τ/EOS 分角色记录。验证教师轨迹的分数有助于衡量从 K0/C2 的转移，压力测试不覆盖学生进入首个非法状态后的所有轨迹。原始 C0 真实抽样的第一个 C2 违例、节点编号错、提前 EOS 与半条边终止见生成统计。即使非法质量下降，C0 的全序列三维产出仍需真实评测。[前缀指标及各分箱](../data/prefix_summary.json) · [组级配对 CI](../data/prefix_contrasts.json) · [取证实现](../src/student36.py)
""".replace("每类 238 个或 24 个固定条件组","两类分别使用 238 个真实组及冻结验证教师生成组"))

    rows=[]
    div_rows=[]
    for k,r in data.items():
        rows.append((r["arm"],r["endpoint"],r["decoder"],r["requests"],r["syntax"],r["parsed"],r["native_graph"],
            r["full"],r["reasonable"],r["unique"],r["novel_unique"],r["hit_n"],number(r["mae"]),
            r["mae_denominator"],number(100*r["hit_reasonable_rate"],2),number(r["generation_s"],2)))
        div_rows.append((r["arm"],r["endpoint"],r["decoder"],r["reasonable"],r["unique"],
                        r["novel_unique"],r["novel_to_both"],number(r["geometric_distance"]),
                        number(r["composition_distance"]),number(r["unique_per_pipeline_min"],2)))
    errors=[]
    for a in ARMS:
        rr,cc=f(a),f(a,"C2")
        errors.append((a,rr["illegal_first"],rr["node_index_failure"],rr["eos_failure"],rr["pending_edge_eos"],
                        f"{cc['c2_mask_changes']}/{cc['c2_masked_steps']}"))
    w("C0_C2_generation_results",f"""P36 C0/C2 生成对照

【已直接核查】每臂每种解码 24 个固定验证条件组、每组 4 条，全部 96 请求保留，包括 EOS 和重构失败。K0 是冻结 M1，同一权重的 C2 是直接教师。标准 C0/C2 使用相同温度 0.9、top-k 50、top-p 0.9 和首 EOS 读出。C0 未施加结构 mask。C2 使用原生约束，采样时核对缓存掩码。SLI2Cry + NequIP S/L 沿用冻结工程合理性与形成能代理。主目标指标为合理唯一/全部，代理命中用绝对差 ≤{PLAN['hit_abs_eV_atom']} eV/atom。命中数需按请求和合理两种分母解读，MAE 仅用可评价合理终点，表中单列分母。无 DFT 确认。

{table(("臂","预算读出","解码","请求","词法","解析","原生图","重构","合理","合理唯一","训练外唯一","代理命中数","代理 MAE","MAE n","命中/合理 %","推理墙秒"),rows)}

{table(("臂","C0 首违例请求","端点越界为首错","非法 EOS 为首错","半条边 EOS 为首错","C2 拦截 top-1 / 掩码位置"),errors)}

【由数据推断】相同采样随机流用于配对臂，相同请求处的下一词可以不同。区间按晶体条件组配对；唯一性使用固定序列首次出现贡献。几何、归因与计算成本单列。[逐样本输出](../runs/pilot/) · [全部端点和吞吐 CSV](P36_experiment_summary.csv) · [配对结果](../data/generation_contrasts.json)
""")

    w("diversity_analysis",f"""P36 多样性与新颖性

【已直接核查】合理后按约化组成分桶做双向 StructureMatcher。对产生在同一臂和解码内的重复只计固定请求顺序中首次出现。新颖性以 P26 的 1,903 个冻结训练组为参照，同时报加入 D1 教师训练池后仍未匹配的数量。训练池内无终点的 D4 没有三维结构真值，加入池后以已有完整结构和精确文本筛查。独立三维参考指标来自周期径向、组成和体积联合指纹的全部唯一结构对，元素 Jaccard 使用合理端点。单位 pipeline 分钟的顺序预算来自生成墙秒 + 固定 16 CPU worker 重构墙秒 + 匹配墙秒，排除池冷启动。

{table(("臂","预算读出","解码","合理","唯一","新颖/训练外唯一","P26 与可比教师池外","几何距离","元素距离","合理唯一/顺序分钟"),div_rows)}

多样性护栏是点估计比值 ≥{PLAN['diversity_min_ratio']:.2f}，单 seed 下不解释为部署总体非劣效。C2 常生成比 C0 更多可评价结构，计算时间和候选构成也随之变化。[生成数据](../data/generation_summary.json) · [重复审计](../src/stats36.py)
""")

    cost=[]
    for a in ARMS[1:]:
        z=read(RUN/"pilot"/a/"training.json")
        l=sharp[a]
        k=eq["chosen"].get(a)
        cost.append((a,l["steps"],l["rows"],l["tokens"],l["unique"],l["non_positive"],
                    f"{l['length_quantiles'][3]:.0f}",f"{l['energy_mean']:.4f}",z["allocated_input_slots"],
                    f"{z['active_train_s']:.3f}",k["step"] if k else "无",
                    f"{100*k['gap_fraction']:.2f}%" if k else "未定义"))
    fwd=read(RUN/"teacher/generation.json")["batches"]
    w("equal_compute_analysis",f"""P36 监督量和 GPU 计费

【已直接核查】相同初始化、固定 AdamW（学习率 {PLAN['lr']}、betas .9/.95、weight decay {PLAN['weight_decay']}）、batch {PLAN['batch_size']}、相同 200 次和首 EOS 目标数。按完整序列匹配。晶系 × 1 eV 目标桶未找到严格等词数分配，按预写方案退到晶系匹配，实际的能量均值和分位数留档，条件能量分布存在余差。K3/K4 完全共用序列内容和顺序，真实词数与补齐后的输入槽都对齐。K1/K2 输入补齐开销与其它臂存在差异。[训练锁和分位数](../data/training_schedule_lock.json)

{table(("臂","更新","序列曝光","真实词","不同序列","D1 非 D2 曝光","长度中位","平均条件 eV/atom","输入槽","主动训练 s","等时候选步","时间缺口"),cost)}

【已直接核查】等 GPU 时间在冻结的训练快照中选择主动训练墙钟不超过 {eq['active_limit_s']:.3f} 秒、缺口 ≤{100*eq['tolerance']:.0f}% 的共同对照。全臂匹配门 {marker(eq['passed'])}。{'按匹配步重新完成结构评价。' if eq['passed'] else '没有将近似同时间或认可门外的步数称为等算力结果。'} 核心等 Token 比较同时报告实测主动训练秒数。单阶段端到端作业还包含装载模型、检查、保存、生成及同步，因而持卡时间高于单纯优化。没有填充空转时间。

| 实测阶段 | 成本 |
| --- | ---: |
| 教师采样与 GPU 检查 | {teach['held_s']:.3f} s / {teach['held_s']/3600:.5f} GPU·h |
| 教师候选缓存 forward（含每批预填充） | {sum(b['physical_forwards'] for b in fwd):,} |
| 教师结构 CPU 流水线（含启动） | {teacher_cpu['wall_s']:.2f} s |
| 教师 CPU worker 合计计时 | {teacher_cpu['worker_cpu_s']:.2f} s |
| 学生训练、写盘、C0/C2 和诊断持卡 | {gpu['held_s']:.3f} s / {gpu['held_s']/3600:.5f} GPU·h |
| 教师 + 学生持卡合计 | {gpu['total_with_teacher_s']:.3f} s / {gpu['total_with_teacher_s']/3600:.5f} GPU·h |
| 学生进程峰值 CUDA allocated | {gpu['peak_cuda_bytes']/2**30:.3f} GiB |
| 验证结构 CPU worker 冷启动 | {cpu_t['warm_s']:.3f} s |

教师离线产物在 K2/K3/K4 共用，耗时明列。换教师 seed 不能直接摊用同一数据。比较直接 C2 的吞吐采用同一验证 harness。C2 的额外原生掩码审计计入计时，结果不外推到省略诊断的部署 C2。部署盈亏还需用实际请求量摊销教师和学生训练成本。[GPU 作业](../data/student_gpu_receipt.json) · [等时匹配](../data/equal_hours_receipt.json) · [逐解码时延](P36_experiment_summary.csv)
""")

    b=c("K4","K0",baseline_mode="C2")
    a=c("K3","K2")
    d=c("K4","K3")
    p_real=pd("K4","K0","real")["p_illegal"]
    p_teacher=pd("K4","K0","teacher")["p_illegal"]
    w("decision",f"""P36 最终判断

**{dec['decision']}。** 形成能单训练 seed 42，完整 K0–K4 对照。以 96 请求和 24 验证条件组的配对结果判定。Hard KD {hard_mark}，Soft KD {soft_mark}，替代直接 C2 {marker(dec['can_replace_C2'])}。

| 主要比较 | 变化 [组配对 95% CI] |
| --- | ---: |
| K3−K2，C0 合理唯一 | {ci(a['unique'],100,2)} pp |
| K4−K3，C0 合理唯一 | {ci(d['unique'],100,2)} pp |
| K4 C0−K0 C2，合理唯一 | {ci(b['unique'],100,2)} pp |
| K4−K0，真实验证前缀非法质量 | {ci(p_real,100,3)} pp |
| K4−K0，教师验证轨迹非法质量 | {ci(p_teacher,100,3)} pp |

Hard gate，以 MLE K1 为对照。

{checkmarks(dec["hard_gates"]["K1"])}

Hard gate，以 Positive-only RFT K2 为对照。

{checkmarks(dec["hard_gates"]["K2"])}

Soft gate，以 Hard K3 为结构和成本对照，非法词质量以起点为对照。

{checkmarks(dec["soft_gates"])}

直接替代 C2 的门。

{checkmarks(dec["replace_C2_gates"])}

## 研究问题

1. 教师样本足够。336 请求得到 328 D1、314 D2 和 14 个可隔离的 D4。两个留出结构等价候选排除。
2. Hard 比 RFT 的合理唯一差为 {ci(a['unique'],100,2)} pp；对 MLE 和 RFT 的合取门 {hard_mark}。
3. Soft 比 Hard 的合理唯一差为 {ci(d['unique'],100,2)} pp；门 {soft_mark}。
4. 固定前缀上的概率行为以非法质量和合法内 KL 判断。真实前缀与教师轨迹分开，序列级结构结果独立。
5. K4 非法质量相对 K0 的配对变化见上表。该结果不构成对每条学生生成前缀的零违例保证。
6. K4/C0 合理结构 {f('K4')['reasonable']}/96，K0/C2 {f('K0','C2')['reasonable']}/96。替代门 {marker(dec['can_replace_C2'])}。
7. K4/C0 的几何距离为 {number(f('K4')['geometric_distance'])}，K3/C0 为 {number(f('K3')['geometric_distance'])}，K0/C2 为 {number(f('K0','C2')['geometric_distance'])}。同一结构比较口径见多样性报告。
8. 联合臂仅在 Hard 和 Soft 都通过后才解锁，未训练。没有额外收益实测。
9. 置信度对精确参考词正确性有信号，按可靠度加权会压低困难 V 的平均权重，独立 C0 收益未验证。未训练 Adaptive KD。
10. 总持卡 {gpu['total_with_teacher_s']/3600:.5f} GPU·h。严格等训练 GPU 时间对照 {marker(eq['passed'])}。科学判定依据等 Token 与等更新的 pilot。
11. 采用无 mask 学生替代直接 C2 的合取门 {marker(dec['can_replace_C2'])}，吞吐仅针对本轮带审核的相同 harness。
12. 当前证据为单 seed 的约束自蒸馏实验，基线实现、候选隔离和负向或局部迁移结果可归档。独立创新需要持续提高 C0 合理唯一产出并以三 seed 验证。

未启动 43/44 的教师生成或学生训练。数据及评价仅使用工程快照、NequIP 代理和几何规则。当前判定范围限于固定 \(T=1\)、离线 C2 教师前缀、200 次更新和这一验证条件分布。[机器结论](../data/decision.json) · [文献对照](P36_novelty_audit.md) · [冻结门](../config/gates.md)
""")


if __name__=="__main__":
    upstream()
    if (DATA/"decision.json").exists():
        downstream()
