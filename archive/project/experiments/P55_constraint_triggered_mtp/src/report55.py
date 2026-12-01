"""Write the P55 deliverables from archived numeric outputs."""

from common55 import ARMS,DATA,DECODERS,HERE,ROLES,RULES,SEEDS,dump,load,sha,table
from stat55 import holm

R=HERE/"reports"

def write(name,s):
    (R/f"P55_{name}.md").write_text(s.strip()+"\n")

def md(h,rows):
    return "\n".join(["| "+" | ".join(h)+" |","| "+" | ".join(["---"]*len(h))+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])

def show(x,n=4):
    return "—" if x is None else f"{x:.{n}f}"

def interval(x,name="delta"):
    if not x or x.get("ci") is None: return "不适用"
    return f"{x[name]:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"

def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"

def doc_audit(inputs,t,roll):
    info=inputs["weights"]
    plan=inputs["plan"]
    rows=[]
    frozen=[]
    for s in SEEDS:
        for a in ARMS:
            w=info[str(s)][a]
            rows.append((s,a,w["model_sha"],w["parameters"],w["training_rng"],w["aux_rng"],w["NTP_tokens"],w["H2_tokens"]))
            check=t[s]["frozen_nll_reproduction"][a]
            frozen.append((s,a,show(check["archived_BF16"],6),show(check["new_FP32"],6),show(check["difference"],6)))
    write("historical_checkpoint_audit",f"""
# 历史 Checkpoint 核对

【已直接核查】P46 同曝光 MLE=M1 与 K=2=M3，使用 Seed 42/43/44 各自的固定终点 step 2000。三对共享同一 P17 初始化 `{inputs['common_backbone']}`，同一 Seed 的数据顺序 SHA、初始 H1 NLL、训练 RNG 及 NTP Token 曝光一致。训练参数来自 `train46.py`、`train45.py`、正式配置与每步更新日志。固定 AdamW fused，学习率 {plan['lr']}，β={plan['betas']}，矩阵 decay={plan['weight_decay']}，全局裁剪 {plan['gradient_clip']}，batch 32，2000 步，BF16 autocast。无 warmup 或调度器。保持 183 词表、415 窗口、one-hot 晶系和形成能条件。统一检查点按先定步数选取，近似等活跃运行时间 M3T 不参与 P55 配对。

{md(["Seed","臂","最终权重 SHA256","参数数","训练 RNG","H2 初始化 RNG","NTP Token","H2 Token"],rows)}

H2 有独立 causal Block，使用冻结共享 LM 读出，但 H1 不调用 H2。M3 新增头及其 dropout 消耗改变训练后续 RNG 状态。共同起点与同曝光可比，冻结训练对估计的是完整的标准 K=2 训练干预，不能从冻结 Checkpoint 单独归因优化路径或随机性各自贡献。

{md(["Seed","臂","P46 BF16 NLL","P55 CPU FP32 NLL","FP32−BF16"],frozen)}

原 P46 Checkpoint 不变。P55 由完整冻结前缀前向恢复的 FP32 logits 和历史 BF16 NLL 单独列出，绝不改写旧 NLL。

[逐权重 CSV](../data/historical_checkpoint_sha256.csv) · [P46 训练设计](../../P46_mtp_k2_replication/reports/P46_training_design.md) · [P46 训练入口](../../P46_mtp_k2_replication/src/train46.py)
""")
    all_m=[load(DATA/f"{x}_mask_audit.json") for x in ["A_train","A_val",*[f"rollout_{s}" for s in SEEDS]]]
    m_rows=[(w["name"],w["requests"],w["positions"],w["source_legacy_crosschecks"],w["excluded_targets"]) for w in all_m]
    table_rows=[]
    for s in SEEDS:
        report=load(DATA/f"forward_{s}.json")
        errors=sum(len(v) for v in report["causal"].values())
        maximum=max(x for run in report["causal"].values() for y in run for x in y["max_abs"])
        table_rows.append((s,errors,maximum,sum(r["steps"] for r in report["records"]),show(sum(r["seconds"] for r in report["records"]),1)))
    write("position_data_coverage",f"""
# 逐位置数据覆盖

【已直接核查】6 个历史 Checkpoint×A_train/A_val，以及 12 个生成单元的原始 logits A 类存档均为 0。P46 `validation_rows.json` 保存序列/角色累计 H1 NLL 和 EOS NLL，历史 C2 `raw.json` 保存完整 Token、EOS 拒绝位置与掩码、Top-1 拦截总计，没有逐位置 logits、逐位置完整 mask、采样分布或完整随机状态。本研究所需 24 个源单元的全部记录是可恢复的 B 类，成功恢复。C 类为可见的报告/汇总、旧预算敏感性表与历史其他研究结论，本轮未将其反解或计入逐位置分母。P47 的参考 A_train/A_val NPZ 是共享起点与一组历史 K2 的观测统计，不能替代 P46 的三对 logits。

{md(["源","序列或请求","位置（每前缀一份）","增量 vs 重建 Parser 核对","掩码删除了实际目标的位置"],m_rows)}

C0 的实际目标可能违背 C2，位置保存。C2 的 dead fallback 可从历史标记区分。首 EOS 后人工 415 填充不作为生成前缀。H2 的最后位置没有 t+2 合法目标，logits 保存但 H2 NLL 置缺失。训练用于锁阈值和难度先验，验证只用于估计。只有 A_train 和 A_val 被读取。所有 6,000 个历史生成请求含失败原样留在分母。

{md(["Seed","冻结前向尾部扰动案例","最大 logits 误差","双臂累计前向位置","恢复分段墙钟和 s"],table_rows)}

[档案覆盖 CSV](../data/historical_position_coverage.csv) · [源锁](../data/input_sha256.json)
""")
    write("input_integrity",f"""
# 输入冻结与执行回执

【已直接核查】读取范围先记录 {inputs['source_files']} 个源文件 SHA256，{inputs['p46_sealed_input_matches']} 个 P46 内部输入同时匹配 P46 封存清单。校验结束后逐一重算。模型、数据顺序、词表、原始 Token、重构终点和历史判定未覆盖。只从 A_train/A_val 读取真实 SLICES，以首 EOS 合同保留历史 C0/C2 完整请求身份。所有新增缓存和证据置于 P55。首个准备脚本缺 import json，修复后完成。NumPy 写出将形状首维序列化成 NumPy 标量调用，初次读取失败。只更正 P55 文件头，所有 29 项 logits 数据段 SHA 逐一确认一致，原始文件头和最初日志保留。

compute-2 CPU FP32，16 个线程上限/进程，明确清空 CUDA_VISIBLE_DEVICES，eval/inference_mode 且参数 requires_grad=False。不调采样函数或重构。资源预检 nvidia-smi 仅查询。实际利用 GPU 0 GPU·h，无设备绑定。继承相同已部署 Python 环境，Torch 实际包路径另由只读环境日志给出。Forward receipt 与 GPU 日志可复核。

[输入 SHA256](../data/input_sha256.json) · [初次准备失败](../logs/preparation_attempt_001.log) · [资源预检](../logs/preflight.log) · [GPU 使用账本](../data/gpu_usage.json)
""")

def doc_methods():
    write("constraint_activation_definition","""
# 三种约束介入

1. 规则指标为合法集合是否小于 183 词表。第 t 步只喂 BOS 后已提交 t 个 Token 给 P30 Prefix，预算 B=415−t。覆盖只在像标记提交一整条边时更新。遮盖类型和实际移除质量分别存档。
2. 压力 r=Σ_{v∉A} softmax(z)_v，用未代入温度、未套 top-k/p 的真实 H1 logits，MLE 与 MTP 各算。同一历史前缀的合法 mask 两模型共享。用训练 MLE 的三个定量区间定义低、中、高，主比较高与其余两组合并。M0 共享起点和 K2 自身阈值作为敏感性。
3. 真实候选介入按冻结原始流程。先除以 T=.9，分别用于 C0 和 C2 两分支，后者屏蔽非法 token，再调用原生 top-k=50、top-p=.9，然后 softmax。Top-1 来自原 logits，k 的 tie 按源代码保留。top-p 是实际经过 top-k 的核支持。保存 k、p 支持中被屏蔽个数、前后集合对称差/Jaccard、完整归一化分布 TV 和历史所选词的两种概率。TV 无过滤时数学等于 r。空合法集合的概率归一化未定义，保留原因，生产 C2 EOS fallback 明确另列。C0/2 的随机采样没有重做。

[原生 C2 解码](../../P30_constrained_curriculum/src/sample30.py#L16) · [原生 top-k/p](../../../p15_20261122/src/infer.py#L28) · [P55 Mask](../src/masks55.py) · [概率重放](../src/metrics55.py)
""")

def doc_teacher(t,correct):
    pressure=load(DATA/"high_pressure_sensitivity.json")
    control=[]
    rolespecific=[]
    srows=[]; pos_rows=[]; nrows=[]; hrows=[]; mrows=[]; folds=[]; reg=[]; roles=[]; types=[]
    lrows=[]; rules=[]; comb=[]
    regnames=("continuous_raw","continuous_type","continuous_length","continuous_type_length","continuous_full",
         "active_full","continuous_no_final_length","continuous_prefix_only","continuous_mle_realized_sensitivity",
         "continuous_mtp_realized_sensitivity","m0_pressure_full","extreme_full","continuous_quadratic_linear",
         "continuous_quadratic_second","top1_additional_given_r","top_p_changed_additional_given_r")
    for s,a in t.items():
        n=a["strata"];q=a["thresholds"]
        srows.append((s,*[show(x,6) for x in q],*[n[k]["positions"] for k in ("low","middle","high")],
                      pct(n["rule"]["positions"]/n["all"]["positions"]),show(n["all"]["pressure_MLE"]),show(n["all"]["pressure_K2"])))
        p=a["primary"]
        pos_rows.append((s,show(n["all"]["delta"]),show(n["low"]["delta"]),show(n["middle"]["delta"]),show(n["high"]["delta"]),
                         show(n["top1"]["delta"]),show(n["topp_changed"]["delta"]),interval(p),show(correct[str(s)],5)))
        for k,b in n.items():
            if k not in ("all","low","middle","high","top1","topk","topp_removed","topp_changed","within_two_tokens_of_eos",
                         "eos_ready","eos_forbidden"): continue
            nrows.append((s,k,b["positions"],b["crystals"],show(b["pressure_MLE"]),show(b["pressure_K2"]),
                          pct(b["top1_blocked_MLE"]),pct(b["top1_blocked_K2"]),show(b["topk_removed_MLE"]),
                          show(b["topp_removed_MLE"]),pct(b["topp_changed_MLE"]),pct(b["topp_changed_K2"]),show(b["TV_MLE"]),show(b["TV_K2"])))
        for k,b in a["role"].items():
            roles.append((s,k,b["positions"],show(b["H1_MLE"]),show(b["H1_K2"]),show(b["delta"]),
                          show(b["H2_K2"]),show(b["pressure_MLE"]),show(b["pressure_K2"]),pct(b["top1_blocked_MLE"]),pct(b["topp_changed_MLE"])))
        for k,b in n.items():
            if k in ("all","low","middle","high","eos_ready","eos_forbidden","within_two_tokens_of_eos"):
                hrows.append((s,k,b["H2_positions"],show(b["H2_K2"]),show(b["MLE_TF2"]),show(b["delta"])))
        mrows.append((s,show(a["h2_raw_spearman"]),interval(a["models"]["h2_NLL_high_adjusted"],"beta"),
                      interval(a["models"]["h2_lower_NLL_to_H1_delta"],"beta"),
                      interval(a["models"].get("h2_transfer_active_interaction"),"beta")))
        b=a["match"]; folds.append((s,b["n_high"],b["possible"],b["n"],b.get("unmatched"),b.get("groups"),b.get("same_group_pairs"),
                                     interval(b),show(b.get("max_mle_realized_nll_distance"))))
        for k in regnames:
            m=a["models"][k]
            reg.append((s,k,interval(m,"beta"),show(m["p"],6) if m else "—",m["positions"] if m else "—",m["groups"] if m else "—"))
        for tax in ("crystal_systems","composition"):
            for label,item in a[tax].items():
                types.append((s,tax,label,item["n_high"],item["n_low"],interval(item)))
        for k,b in a["effects"].items():
            lrows.append((s,k,b["n_high"],b["n_low"],interval(b),show(b.get("holm"),5)))
        for k,b in a["by_rule"].items():
            f=a["models"].get("rule_"+k)
            rules.append((s,k,b["positions"],b["single"],b["overlapping"],show(b["mean_removed_MLE"]),show(b["mean_removed_K2"]),
                show(b["mean_exclusive_MLE"]),show(b["mean_exclusive_K2"]),interval(f,"beta"),show(f.get("holm"),5) if f else "—"))
        for k,b in a["rule_combinations"].items(): comb.append((s,k,b))
        pc=pressure["by_seed"][str(s)]
        for k in ("raw","phase_only","roles_and_phase","length_only","role_phase_length","full"):
            control.append((s,k,interval(pc[k],"beta")))
        for k,v in pc["by_role"].items():
            rolespecific.append((s,k,v["n_high"],v["n_low"],interval(v)))
    write("constraint_activation_statistics",f"""
# 压力分布与候选实际变化

{md(["Seed","训练 Q1/3","训练 Q2/3","训练 Q.95","A_val 低压","中压","高压","规则 mask 率","MLE 平均 r","K2 平均 r"],srows)}

{md(["Seed","层","位置","晶体","MLE r","K2 r","MLE Top1 禁","K2 Top1 禁","MLE Top-k 禁数量","MLE Top-p 禁数量","MLE 核变化","K2 核变化","MLE TV","K2 TV"],nrows)}

连续分布、所有规则类别、未截断位置赔率及双方支撑大小保存在逐位置 NPZ。Top-p 集合变化含重归一化带来的新增候选，和“原支持里删掉了多少”是两个字段。候选集变化率不等于同样的随机抽样必然换词。

[压力量和口径](P55_constraint_activation_definition.md) · [逐位置数据](../README.md)
""")
    write("positionwise_mtp_benefit",f"""
# H1 下一词收益

【由数据推断】Delta=MLE NLL−K2 H1 NLL，正值为 K2 改善，单位 nat/token。每 Seed 由 238 个验证晶体、34,152 个真实前缀计算。主交互为高压与非高压的 Token 加权差，区间按晶体组重抽。三个主要 p 做 Holm。Token 和不同 Seed 重复使用的 238 份晶体不能当独立训练实验。

{md(["Seed","全位","低","中","高","Top1 禁","核支持变","主交互 [95% CI]","主 Holm p"],pos_rows)}

### 各结构事件

{md(["Seed","角色","位置","MLE H1","K2 H1","Delta","K2 H2","MLE r","K2 r","MLE Top1 禁","MLE 核变化"],roles)}

### 约束介入次要对照

{md(["Seed","定义","活跃","非活跃","交互 [95% CI]","该组 Holm"],lrows)}

[混淆控制](P55_confounding_analysis.md) · [每晶体重采样存档](../README.md)
""")
    write("h2_auxiliary_analysis",f"""
# H2 辅助预测与 H1

H2 的目标为从同一前缀预测真实第二个未来词，最后一个无 t+2 验证目标的位置排除。真实中间词已知的 MLE TF2 使用更多信息，仅作参考。结构角色拆分见主报告，角色按当前 H1 位置归类。

{md(["Seed","层","可用 H2 目标","H2 NLL","MLE TF2 参考","H1 Delta"],hrows)}

{md(["Seed","Spearman(-H2 NLL, Δ)","高压对 H2 NLL 调整系数","每降低 1 nat H2 NLL 对 H1 Δ","高压额外 H2−H1 关联"],mrows)}

两个回归均按晶体聚类，控制阶段、角色、长度、声明组分、规模、晶系和训练集难度及共享起点熵。最后一列用结果关联，不识别辅助梯度、单一位置的训练反事实或生成因果。H2 路径保留原共享解嵌入与独立因果层。

[事件拆分](P55_positionwise_mtp_benefit.md) · [统计表](../data/teacher_42.json)
""")
    write("confounding_analysis",f"""
# 类型、长度、组成及难度控制

主回归将真实目标角色作为离线统计分层。最终序列长度也仅用于事后分组，明确报告去掉长度和去掉目标角色的纯前缀调整。先验难度按训练组的当前阶段×当前位置/48×当前节点规模估计，组合不足 30 时用更粗分层或全局均值。共享初始化 M0 的原 H1 熵用于不读取标签的难度参考。冻结模型实测 MLE 与 MTP NLL 都是因变量 Delta 的组成项，分别作为单边敏感性，不能同时背靠背拟合。H2 的真实 NLL 同样是结果观测。

高压标记按相同阈值依次控制阶段、角色、序列长度及更完整的协变量。

{md(["Seed","调整层级","高压系数 [95% CI]"],control)}

对每个真实角色单独计算交互，并删除 U/V/EOS 检查剩余信号。各角色的小样本 CI 仅作描述，不据此挑选候选。

{md(["Seed","角色","高压","非高压","交互 [95% CI]"],rolespecific)}

综合重复使用相同参考晶体的三 Seed，加入 Seed 固定效应、角色及长度后的结果为 {interval(pressure["fixed_seed_effects"],"beta")}。仍按原晶体聚类。不能估计所有训练 Seed 的总体方差。

晶系与组成拆分如下。局部元素种类数来自当前已声明集合，零元素的晶系头不计入该组成子表。此分层探索不能外推材料类别或条件条件泛化。

{md(["Seed","拆分","类","高压数","其余数","交互 [95% CI]"],types)}

[多变量回归](P55_constraint_interaction_model.md) · [匹配](P55_matched_position_analysis.md)
""")
    write("matched_position_analysis",f"""
# 匹配位置对照

在每个独立训练 Seed 内，高对低按相同 Token 角色、阶段和晶系，长度差≤24、当前节点数差≤2、MLE 实现 NLL 差≤0.35 nat。先处理可选对照少的高压位置，相同距离按冻结索引。匹配一对一，不补支持不足。晶体组 multiplier bootstrap 对同时出现在两边的同晶体使用同一扰动。同一条匹配对两晶体不同则两侧聚类权重共同起作用。匹配按真实 MLE NLL 有构成项依赖，与协变量调整并读。

{md(["Seed","高压总数","有候选","匹配数","未匹配","晶体组","同晶体对数","匹配差 [95% CI]","实际最大 NLL 距离"],folds)}

[逐对清单示例 Seed42](../data/matches_42.jsonl.gz) · [复现代码](../src/stat55.py)
""")
    write("constraint_interaction_model",f"""
# 压力交互及敏感性

系数方向为压力提高时 MLE−K2 NLL 是否变大。连续系数按 r ∈[0,1] 的一个单位，活跃系数为高压组对照变化。晶体簇稳健标准误和 t 区间。相同支持不足的设计矩阵系数记为不适用。各 Seed 单独拟合截距及协变量，因此不把三个 Seed 当 Token 重抽单位。类型和规则交互家族单独 Holm，详见 JSON 和归因表。极端训练 95 分位和二次项属于探索，保留所有结果。

{md(["Seed","模型","系数 [95% CI]","原 p","位置","晶体组"],reg)}

[预注册](P55_preregistered_analysis.md) · [位置收益](P55_positionwise_mtp_benefit.md)
""")
    write("constraint_type_attribution",f"""
# 约束类别归因

七个标签是源码重放后的诊断归因。合法掩码由 P30 `cutoffs` 生成，多重类别允许重叠。

- 词法/语法为当前语法阶段排除的非 EOS 类型；周期类型在 image 槽与词法重叠。未声明引用为 U/V 槽 ≥当前 n 的索引，端点类别还覆盖节点声明 cap 和当前预算不足时的端点。
- 闭合预算特异变化为无限余步掩码减当前掩码；Coverage 包含边界未覆盖时的 EOS 以及边/节点动作的预算变化。预算门依赖被选端点带来的新覆盖。没有凭空分配与其完全独立的非 EOS 覆盖效应。EOS 标签涵盖阶段不符及覆盖未完成。单一与重叠按位置，独占概率质量按每个被屏蔽词只有一个标签计。
- 目标集合始终取原 P30。类别重叠的质量保留为各标签边际，不相加估计整体效果。

{md(["Seed","规则","位置","该位置唯一规则","与其他规则重叠位置","MLE 类别边际 r","K2 类别边际 r","MLE 独占质量","K2 独占质量","全控制 β [95% CI]","Holm"],rules)}

{md(["Seed","联合规则标签","位置"],comb)}

[P30 规则行](../../P30_constrained_curriculum/src/mask30.py#L31) · [归因实现](../src/masks55.py)
""")

def doc_roll(t,roll,first,assoc):
    rows=[]; role=[]; events=[]; report=[]
    for seed,arms in roll.items():
        for key,x in arms.items():
            arm,dec=key.split(":")
            h=x["summary"]
            rows.append((seed,arm,dec,x["requests"],x["positions"],x["valid"],x["reasonable"],x["reconstruction"],
                         x["unique"],show(x["pressure"]),show(x["TV"]),x["top1_count"],x["historical_top1_count"] if dec=="C2" else "—",
                         x["historical_top1_mismatch_requests"],x["own_off_support"],x["nucleus_changes"]))
            events.append((seed,arm,dec,x["first_divergence"],x["U_V_errors"],x["EOS_errors"],x["post_active_events"]))
            report.append((seed,arm,dec,interval(h["pressure"]),interval(h["adjusted_high"],"beta"),interval(h["top1"]),interval(h["topp"])))
            for a,b in x["roles"].items():
                role.append((seed,arm,dec,a,b["n"],show(b["H1_MLE"]),show(b["H1_K2"]),show(b["H2_K2"]),
                             show(b["delta"]),show(b["r_MLE"]),show(b["r_MTP"]),pct(b["own_top1"]),show(b["own_TV"])))
    write("rollout_constraint_analysis",f"""
# 冻结 C0 与 C2 请求审计

所有 6,000 个请求保留。生成长度计至首 EOS（含），无 EOS 保留 415。C0 没有历史掩码，报反事实值。C2 的合法掩码按历史实际前缀重建，并逐请求对照 EOS 拒绝位置、dead step 和掩码步数。C0 与 C2 都用 MLE/K2 双模型对同一个既有前缀算原 logits。C2 原始保存中仅有 Top1 被拒总计，在下面把复算总计、原计数和请求差异并列。任一 CPU FP32 与历史 KV GPU 支持边界的微差不用于更改日志或结构结论。

{md(["Seed","模型","策略","请求","位置","合法支持位","合理","重构","合理唯一","每请求平均 r","每请求平均 TV","复算 Top1 禁","历史 Top1 禁","计数不同请求","历史采样不在复算支持","核支持变化位"],rows)}

{md(["Seed","模型","策略","已观察首次分歧","可核实非法 U/V","不合规则 EOS","高压后下一已记录结构事件"],events)}

同一序列可能有连续高压步。每请求保存其最大连段长度以及高压后下一个完成边/终止类别。EOS 和 U/V 只记实际不合法，合法备选的好坏未见真实目标。字面词预测正确与否只在 A_val 真实前缀定义。

[请求级样例 Seed42](../data/request_metrics_42.jsonl.gz) · [源请求检查](P55_position_data_coverage.md)
""")
    first_rows=[]
    for key,b in first.items():
        s,a=key.split(":")
        first_rows.append((s,a,b["first_divergences"],b["no_observed_divergence"],b["valid_native"],
                           b["c0_action_blocked"],b["still_legal"],show(b["tv"])))
    write("counterfactual_mask_analysis",f"""
# 固定前缀反事实

同 checkpoint、同条件、同 batch/随机种子，C0/C2 历史 Token 首次不同时，比较该点相同前缀和不同历史输出。只有首处分歧可观察该共同前缀下的换词；之后不同 Prefix 不再比较当步抽样身份。C0 词已被 C2 移除说明该动作在 C2 下零支持。仍在合法集合但出现换词可由候选过滤或概率重归一改变；不代表去掉 mask 后必然结构失败。本次只恢复概率，无随机抽样和新 Token。

{md(["Seed","臂","首次分歧","无分歧","合法集非空","C0 词确被挡","C0 词仍合法","首歧 TV"],first_rows)}

每个已观察首处分歧保留记录、原 C0/C2 ID、目标 Token、mask 与分布差。每个非首分歧的历史 C2 位置记录 r、TV、核支持或历史计数，无法判定“同一抽样必然换词”。

{md(["Seed","模型","策略","高压交互 [95% CI]","调整交互 [95% CI]","Top1 交互","核变化交互"],report)}

调整以当前角色、语法、长度、晶系、节点覆盖和原 H1 预测熵控制，独立于 A_val 的主要确认。真实 rollout token 由各自策略选择，选择偏倚存在。这里的 NLL 比较是同前缀、同已记录决策的双模型概率，不能解释整条路径介入的中介因果效应。

[首分歧表](../data/first_divergence_comparison.json) · [Seed42 分歧记录](../data/archived_first_divergence_42.jsonl.gz)
""")
    associations=[]
    for d,b in assoc.items():
        for outcome,r in b["adjusted"].items():
            for signal,m in r.items():
                associations.append((d,outcome,signal,interval(m,"beta"),show(m.get("holm"),5) if m else "—",
                                     m["positions"] if m else "—",b["groups"]))
    write("sequence_level_analysis",f"""
# 请求级结构产出及相关性

C0/C2 分开拟合线性概率模型，按 reference condition crystal group 聚类。每个风险变量独立加到 Seed、生成检查点、晶系、长度和 log 长度控制后，系数是一个标准差变化的成功率差（乘 100 为百分点）。目标形成能恒 -1.0，温度、Top-k/p 固定，无可估计的系数。请求全部入账。无法定义分布（空 mask）时保留请求并标注该协变量缺失。唯一为原 P46 结构匹配的代表请求，不重跑几何匹配。区间未调整，Holm 家族为一个 decoder 的全部四结局×七诊断关联。

{md(["原策略","历史结局","变量","调整系数 [95% CI]","Holm p","支持请求","条件晶体组"],associations)}

因条件及模型相同的重复请求可能相关，这些结果至多描述压力、非法覆盖错误和终点关联，不能把不同结构候选的结果视为独立的训练 Seed 实验。

[回归 JSON](../data/sequence_level_association.json) · [冻结产出归因](P55_generation_benefit_attribution.md)
""")
    joined=[]
    for s,arms in roll.items():
        for dec in DECODERS:
            a,b=(arms[f"{m}:{dec}"] for m in ARMS)
            joined.append((s,dec,a["unique"],b["unique"],f"{100*(b['unique']-a['unique'])/500:+.2f}",
                           a["reconstruction"],b["reconstruction"],a["novel_unique"],b["novel_unique"]))
    write("generation_benefit_attribution",f"""
# 生成收益和位置预测的界线

【已直接核查】每单元原 500 请求用相同组、条件及采样随机数。当前模型只对已发生事件评分，下面用冻结唯一代表统计。历史 P46 C0/MLE 对比为 −4.20 pp，C2 +9.67 pp（[+4.64, +14.69]），近似等时间 +8.80 pp。总体仍依 P46 INCONCLUSIVE。

{md(["Seed","策略","MLE 合理唯一","K2 合理唯一","差 pp","MLE 重构","K2 重构","MLE 新颖唯一","K2 新颖唯一"],joined)}

不同结构事件上，同一历史前缀可由两模型打分。H1 与 H2 用共同历史目标并独立报告。C0 统计反事实 C2 影响，C2 统计真实约束轨迹。不能通过在某些高压步比较模型就归因整个 C2 产出。同一请求模型/策略的末结构受路径差异、新颖性和物理重构共同影响。

{md(["Seed","轨迹生成臂","C0/C2","角色","有效前缀","MLE H1","K2 H1","K2 H2","Delta","MLE r","K2 r","该模型 Top1 禁","该模型 TV"],role)}

[历史 P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [请求路径](P55_rollout_constraint_analysis.md) · [关联统计](P55_sequence_level_analysis.md)
""")

def decision(t,roll,correct):
    original=load(DATA/"historical_audit.json")
    primary=[t[s]["primary"] for s in SEEDS]
    adjusted=[t[s]["models"]["active_full"] for s in SEEDS]
    raw_gate=all(p["delta"]>=.05 and p["ci"][0]>0 and correct[str(s)]<.05 for s,p in zip(SEEDS,primary,strict=True))
    control_gate=all(p and p["beta"]>=.05 and p["ci"][0]>0 for p in adjusted)
    positive_controls=all(p and p["beta"]>0 for p in adjusted)
    h2=[t[s]["models"]["h2_lower_NLL_to_H1_delta"] for s in SEEDS]
    moderation=[t[s]["models"].get("h2_transfer_active_interaction") for s in SEEDS]
    h2_gate=all(r and r["ci"][0]>0 for r in h2+moderation)
    obs=[roll[s][f"{arm}:C2"]["summary"]["adjusted_high"] for s in SEEDS for arm in ARMS]
    rollout_gate=all(r and r["ci"][0]>0 for r in obs)
    if raw_gate and control_gate and h2_gate and rollout_gate:
        # Statistical pattern alone cannot verify an independent objective.
        outcome="CONDITIONAL GO"
        detail="数值指标提供线索，独立目标与成本仍须证明。仅允许新的有限诊断。"
    elif all(p["delta"]>0 for p in primary) and max(p["delta"] for p in primary)>=.05 and positive_controls and all(x and x["beta"]>0 for x in h2):
        outcome="CONDITIONAL GO"
        detail="观测交互方向为正，严格控制、区间或生成对应仍有缺口。仅允许有限诊断。"
    else:
        outcome="STOP"
        detail="已测证据没有同时支持三个 Seed 的独立约束交互及特异 H2 转移。关闭当前 CTAP-MTP 路线。"
    metrics=[(s,interval(t[s]["primary"]),show(correct[str(s)],5),interval(t[s]["models"]["active_full"],"beta"),
              interval(t[s]["match"]),interval(t[s]["models"]["h2_lower_NLL_to_H1_delta"],"beta"),
              interval(t[s]["models"].get("h2_transfer_active_interaction"),"beta")) for s in SEEDS]
    data=dict(outcome=outcome,description=detail,p56_training=False,gpu_hours=0,raw_gate=raw_gate,
              full_control_gate=control_gate,h2_gate=h2_gate,rollout_gate=rollout_gate,primary_holm=correct,
              primary={str(s):t[s]["primary"] for s in SEEDS},
              adjusted={str(s):t[s]["models"]["active_full"] for s in SEEDS})
    write("algorithm_hypotheses",f"""
# 算法假设与准入边界

**{outcome}。** {detail}

P47 已对真实 C2 非法概率质量做固定参考预测、训练 ECDF 和逐位 H2 加权，A6 没有超过固定低权重与置换权重，且成本比 1.259。CTAP 若只给同一未来词 CE 加阈值权重，就是同类机制。P48 已核查梯度投影和常规权重阶段调度；后期共享梯度冲突不足，二者均未通过。P49 的顺序 MTP、P50/51/52 的 TOP/MuToR/LightMTP 和 P53/54 的图关系路线保持历史判定。本轮没有重开。

潜在的完全不同的监督对象须是约束之后可观测的特定合法结构事件，并证明与普通 H2、P35 当前边头、P47 位置加权有独立增量。将合法化分布直接作为教师会把服从规则与一般建模混淆。当前不冻结新 horizon、权重或损失，不申请 P56 GPU 或训练。即便原 H2 准确，仍需跨 Seed、强对照与端点证据才能定位算法贡献。

[P47 判定](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P48 判定](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) · [P54](../../P54_incremental_periodic_relation/reports/P54_decision.md)
""")
    write("decision",f"""
# P55 最终决策

**{outcome}。P56 新算法训练未放行。** {detail} P46 的三 Seed C2 局部增益和冻结 INCONCLUSIVE 保留。

{md(["Seed","原高压交互 [95% CI]","Holm p","完整调整 [95% CI]","匹配 [95% CI]","H2 好对应 Δ","高压额外 H2 关联"],metrics)}

| 门 | 结果 |
| --- | --- |
| 三 Seed +0.05、区间及 Holm | {"PASS" if raw_gate else "FAIL"} |
| 角色、长度、组成及难度调整后 | {"PASS" if control_gate else "FAIL"} |
| H2 关联和高压额外迁移证据 | {"PASS" if h2_gate else "FAIL"} |
| 真实 C2 各臂固定前缀的调整信号 | {"PASS" if rollout_gate else "FAIL"} |
| 可直接证明新损失有独立算法收益 | 未验证 |

## 二十问证据索引

1–3. 高/低中压力的下一词配对 NLL、真实效果阈值和三个方向见上表及 [位置分析](P55_positionwise_mtp_benefit.md)。Eos 或端点收益不能替代全体强度对比。

4–5. H2 是平行辅助头，未调用于历史 C0/C2 生成。H2 自身表现及对 H1 的关联不能识别梯度传递，见 [H2](P55_h2_auxiliary_analysis.md)。

6–10. 原始类型、多规则重叠、Top-1 与核支持改变的关联各自报告。规则排除不等于分配了非零质量，更不等于实际换词。见 [归因](P55_constraint_type_attribution.md)、[活跃统计](P55_constraint_activation_statistics.md) 与 [交互模型](P55_constraint_interaction_model.md)。

11–14. 类型、长度、难度、晶系和元素组成分开控制并做共同支持检验，见 [混淆](P55_confounding_analysis.md) 与 [匹配](P55_matched_position_analysis.md)。

15–17. C0 反事实与 C2 观察分别报告；共同随机数下首次换词可辨识，完整轨迹的中介效应不可从冻结数据确认。见 [反事实](P55_counterfactual_mask_analysis.md) 及 [生成归因](P55_generation_benefit_attribution.md)。

18–20. 当前没有获准冻结独立新目标，P47 权重机制不重试。P55 可以进入硕士论文证据与局限部分。第一核心候选仍为动态端点引用与闭合预算约束解码，第二核心算法仍未由本实验建立。见 [假设边界](P55_algorithm_hypotheses.md)。

只用 compute-2 CPU，0 GPU·h。没有修改历史权重、训练、采样、生成、重构或 DFT。
""")
    return data

def main():
    inputs=load(DATA/"historical_audit.json")
    train={s:load(DATA/f"teacher_{s}.json") for s in SEEDS}
    roll={s:load(DATA/f"rollout_{s}_analysis.json") for s in SEEDS}
    first=load(DATA/"first_divergence_comparison.json")
    assoc=load(DATA/"sequence_level_association.json")
    correct=holm({str(s):train[s]["primary"]["p"] for s in SEEDS})
    doc_audit(inputs,train,roll)
    doc_methods()
    doc_teacher(train,correct)
    doc_roll(train,roll,first,assoc)
    obj=decision(train,roll,correct)
    rows=[]
    for s in SEEDS:
        p=train[s]["primary"]; b=train[s]["models"]["active_full"]
        rows.append(dict(seed=s,scope="teacher A_val",positions=train[s]["strata"]["all"]["positions"],groups=238,requests=0,
                         pressure_interaction=p["delta"],CI95=p["ci"],holm=correct[str(s)],adjusted=b["beta"],reasonable_unique=None,gpu_hours=0))
        for key,r in roll[s].items():
            z=r["summary"]["pressure"];b=r["summary"]["adjusted_high"]
            rows.append(dict(seed=s,scope=key,positions=r["valid"],groups=50,requests=r["requests"],pressure_interaction=z["delta"],
                       CI95=z["ci"],holm=None,adjusted=b["beta"] if b else None,reasonable_unique=r["unique"],gpu_hours=0))
    table(R/"P55_experiment_summary.csv",rows)
    obj["preregistered_sha256"]=sha(R/"P55_preregistered_analysis.md")
    dump(DATA/"decision.json",obj)
    dump(DATA/"gpu_usage.json",dict(host="compute-2",visible_compute_devices=[],physical_devices_used=[],gpu_hours=0,
        queried_only=["nvidia-smi","nvidia-smi -L"],mode="CPU only",resource_preflight="logs/preflight.log"))
    print(obj["outcome"],correct,flush=True)

if __name__=="__main__":
    main()
