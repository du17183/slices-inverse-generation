"""Produce P56 historical tables and experiment reports from read-only analyses."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path

D=Path(__file__).resolve().parents[1]

def read(p):
    return json.loads((D/p).read_text())

def write(p,s):
    (D/p).write_text(s.rstrip()+"\n")

def report(n,s):
    write("reports/P56_"+n+".md",s.strip())

def table(keys,rows):
    return "\n".join(["| "+" | ".join(keys)+" |","| "+" | ".join(["---"]*len(keys))+" |",
                       *["| "+" | ".join(str(x).replace("|","/") for x in z)+" |" for z in rows]])

def pct(n,d):
    return "—" if not d else f"{100*n/d:.2f}%"

def hist():
    src=read("historical_audit/source_extracts.json")
    by=defaultdict(list)
    for f in src: by[f["stage"]].append(f)
    rows=[]
    for l in (D/"historical_audit/stages.tsv").read_text().splitlines():
        if not l:continue
        stage,part,known,limit,disposition=l.split("\t")
        files=by[stage]
        dec=[r["path"] for r in files if r["kind"]=="decision"]
        if not dec:
            dec=[r["path"] for r in files if r["kind"]=="readme"]
        evidence=f"[历史来源](../../../{dec[0]})" if dec else "目录无对应报告"
        rows.append((stage,part,known,limit,disposition,evidence))
    audit=[
        (s,len(by[s]),*(sum(x["kind"]==k for x in by[s]) for k in ("readme","decision","table","mechanism","source","resource","hash")))
        for s in sorted(by)]
    report("historical_research_audit",f"""
# P14–P55 研究知识库

直接读取 41 个已命名历史阶段的 {len(src):,} 份文本、源码、资源回执、汇总和封存索引。P14 使用项目根档案与基线子目录，P15 使用单独目录，两个 P30 目录都读取。P23 未发现同名独立目录，无数据项。用户描述的“55 个阶段”是项目历次编号背景，本地本次覆盖上述 41 个可关联标签。保留阶段名称及历史判定，统计不把多个日志副本当作独立验证。

{table(["阶段","修改处","已核查机制／证据","主要边界","现状","判定与来源"],rows)}

{table(["阶段","读取项","README","Decision","实验表","其它报告","源码","资源","哈希"],audit)}

程序按实际文件读内容并计算 SHA256；不把本轮统计扩展到未读取的所有历史二进制文件。附索引为实际读到的文件，不补造缺失报告。P46、P48、P53–55 专项数组与检查点另有输入锁。 [阅读清单](../historical_audit/input_manifest.csv) · [源码及结果摘录](../historical_audit/source_extracts.json)
""")
    report("failed_mechanism_database",f"""
# 历史失败机制与去重

{table(["阶段","修改处","机制或观测","失败或欠缺","历史归档","来源"],[r for r in rows if r[0] not in ("P14","P15","P16","P26")])}

六条禁重规则。C2 mask 保持原语义；条件发展不重写 P17 或 P22；Graph Bias、Pointer Head 和条件合法归一化对应 P18、P35、P19；表示线禁纯图向量对比和未来图完成；搜索线禁简单 DPP/MBR/DBS、投机、MAP-Elites、EOS 双分叉和用更多样本作为算法；训练目标固定原始 NTP 或原冻结 K=2 作对照，退出 P45–P55 的任务权重、注册、周期图辅助目标。

P46 的 +9.67 pp 是固定最近实验臂的 C2 正向结果，C0 −4.20 pp，历史整体 INCONCLUSIVE。P30 结构产出增量与几何保留 77.7% 同时进入证据库，不能只保留成功指标。
""")

def hybrid(a,hook):
    cs=a["cohort"];c=a["compute"]
    table1=table(["划分","晶体","中位序列","P95","有效 U/V","引用距离中位","超过 128","超过 256"],[
        (k,v["groups"],v["length_quantiles"][2],round(v["length_quantiles"][4],1),v["endpoint_positions"],
         v["reference_lag_quantiles"][0],pct(v["beyond128"],1),pct(v["beyond256"],1)) for k,v in cs.items()])
    table2=table(["T","原核心 GFLOP","全历史交互占比","全 Attention KV MiB/序列","2 层 SSM BF16 状态 MiB","两窄分支增量GFLOP"],[
        (k,f"{v['transformer_core_FLOP']/1e9:.2f}",pct(v["transformer_attention_interaction_fraction"],1),
         f"{v['KV_bytes_BF16']/2**20:.2f}",f"{v['SSM2x_cache_bytes_BF16']/2**20:.3f}",
         f"{v['two_low_rank_adapter_forward_FLOP']/1e9:.3f}") for k,v in c["case"].items()])
    report("hybrid_architecture_candidates","""
# 六种骨干及优先范围

| 编号 | 定义、条件输入与权重 | 试验价值 |
|---|---|---|
| H0 | 冻结 MatterGPT 8＋8 层顺序 streams，形成能、晶系分别条件前缀，再融合，原 LM head | 共享祖先及严格关门对照。 |
| H1 | 每流替换为纯 Mamba-2，保持条件前缀和词表；Attention 层权重无法机械映射到 SSD 参数 | 参考对照，地址检索退化风险最大。 |
| H2 | 两流内 Attention/SSM 固定交替，原层 FFN 和原 Attention 位置按可用形状保留 | 复现可行对照。Jamba 和官方混合工厂已覆盖机制。第二个架构对照优先选这一种。 |
| H3 | h′=h+W[Attn(h),SSM(h)]。两分支接受同一 h | Hymba 已实现类似融合。额外算子与缓存，未作为主候选。 |
| H4 | SSM 主干加关键阶段的历史检索，只在待补第二端点或选定结构事件路由已见键 | 可证伪路线，但和 H5 属同一族。对照固定窗口、随机等均量路由，禁借未来角色决定。 |
| H5 | 冻结 H0 上保留轻量 recurrent SSM 和语法寻址节点表，门控残差送回原 LM Head | 第一候选。显式寻址可对此前的声明做 O(1) 读取，不修改 logits 合法化。 |

H5 记录 W_t[i]，在 parser 看到第 i 个节点声明后写入 W_t[i]=P h_t。此后只在当前前缀已读到合法 U 之后从 W[u] 读取，未声明/非法查询返回零。在输入公开的 h_t 上以 S_t^j=exp(Δ_t^j a_j) S_{t−1}^j +Δ_t^j x_t^j B_t^{jT} 递推，y_t^j=S_t^j C_t^j。残差形式 z_t=h_t+α W_out[y_t; W[u]]，α 初始 0。基准减少为固定前缀或最近节点访问，不用预测未来 U/V 索引。未来可单独做闭合提交后更新的消融，当前实现只写节点声明。坐标变换不是此分支的数据来源。C0/C2 的原始 logits 入口和采样合同保留。

H5 首先比较相同参数的 MLP、SSM 但无地址表、节点表加小 MLP 但无 SSM、两者都有。独立优点必须在两项均有对照时成立。H2 只作既有方法配平，勿以换层构造多个论文创新点。

[原始骨干和融合](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268) · [H5 数学参考](../src/hybrid.py) · [真实接入](../src/attachment.py)
""")
    report("hybrid_cpu_feasibility",f"""
# 混合模块 CPU 检验与成本

{table1}

超出局部窗口的引用在当前序列并不少见，固定状态压缩会有丢失风险。这里的“距离”从节点声明到对应 U/V token，通过冻结词表解析。短序列也意味着二次项在当前 51M 骨干的理论 FLOPs 中占比较小，减小缓存或局部窗口都不能推出更快。

{table2}

FLOP 估算 F_H0≈16[2T(12d²)+2dT(T+1)]。只计当前两流核心。Attention KV 以两个张量、16 层、d=512、BF16 计。固定维度的一层 Mamba-2 d_inner=1024、d_state=64、卷积核4估算 140,288 B 的 BF16 conv+SSM 缓冲，某些实现的 state 使用 FP32。表中的两层状态开销是新增 H5 开销，原 KV 仍在。估算 512 维完整 mixer 权重 {c["Mamba2_512_mixer_params"]:,}，两个 r=128 的窄分支约 0.55M 参数含投影与简化地址层，保留分支设计余量。训练 FLOPs 以约三倍全前向为粗估，吞吐/显存/真实计算量等确定后另测。

小模块 {a["causal"]["reference_parameters"]:,} 参数，单步/分块输出、节点重编号和尾部扰动最大差都为 0，非法查询返回零。再以未改动的 {hook["base_parameter_count"]:,} 参数冻结 MatterGPT 检查点，{hook["n_examples"]} 个 70 Token 历史前缀严格加载。新增 CPU 参考模块 {hook["adapter_reference_params"]:,} 参数。关门 logits 逐位一致，启用后尾部扰动最大差 {hook["causality_max_abs"]}，改变形成能条件的最大 logit 差为 {hook["changed_condition_logits_max_abs"]:.4f}。这里只证明接入/条件传播，实际生成收益未知。

生产 Mamba-2 kernel、真实 KV 与 recurrent cache 串接、H20 数值误差和调度完全待验证。原 415 Token 窗口不延长。现有 P46 Seed42 M3 训练峰值 allocated 5.56 GiB、reserved 7.87 GiB，正式建议把 H5 的局部单卡目标上限初估为 16 GiB，真实峰值需在工程门测。两等曝光实验臂先预估 0.10–0.30 GPU·h 训练及资格，与 0.08–0.22 GPU·h 前向/评估持卡分别记账，估计未含资源排队时间。完整流水线吞吐、Token/s 当前均无 H5 实测。 [CPU 回执](../hybrid_architecture/cpu.json) · [原模型接入](../hybrid_architecture/mattergpt_hook.json) · [P46 预算](../../P46_mtp_k2_replication/reports/P46_compute_budget.md)
""")
    report("hybrid_novelty_audit","""
# H5 的独立部分与反例

Jamba 的固定交替、Hymba 的同层并联、Griffin 的局部注意力及 Graph-Mamba 的图序列状态空间建模已覆盖普通混合。Zoology 的关联回忆说明应直接测端点回访而不是只测 NLL。H5 的特定假设是节点声明和合法引用形成显式地址，能把稀少但遥远的结构标识保存为可查询状态。零初始化保留冻结分布只是迁移合同。SSM 或插层本身不支持原创主张。 [Hymba](https://arxiv.org/abs/2411.13676) · [Griffin 实现](https://github.com/google-deepmind/recurrentgemma) · [Graph-Mamba](https://arxiv.org/abs/2402.00789)

和 P18 的图边修改 attention logits 不同，H5 只向自己的残差写入已见地址。和 P35 的指针不同，地址表只读取已消费的 U，原 183 分类 head 仍决定 V。和 P17 的条件 gate 不同，门只保证部署退化，真正比较为已见声明与引用绑定和递归状态的联合贡献。如果等参数残差 MLP、无地址 SSM、索引打乱或相同容量的局部 Attention 能复现收益，则结束独立机制。可能存在基于已读键值地址的先例，当前只主张可证伪的领域机制及小规模工程证据。

[六架构定义](P56_hybrid_architecture_candidates.md) · [P18](../../P18_graph_attention_cpu/reports/P18_decision.md) · [P35](../../P35_factorized_structured_head/reports/P35_decision.md)
""")

def rep(b):
    out=[]
    for key,m in b["by_split_stage"].items():
        out.append((key,m["available"],m["same_visible_nodes_and_roots"],m["same_topology"],m["same_typed_region"],
                pct(m["same_typed_region"],m["available"]),m["unique_local_map"],m["unambiguous_edge_slots"],
                m["independent_crystals"],m["matched_composition_negatives"]))
    report("representation_candidates","""
# 局部表示候选

| 编号 | 对象与算式 | 对照和证伪 |
|---|---|---|
| B1 已观察根事件对应 | 部分图只以最后完整边为根，构造根和一跳诱导多重图。给有唯一证书的局部正对 g，用 L=Σ_i‖z_i(G)−z_{g(i)}(G′)‖²，并在相同组成/端点种类/度的其它晶体上匹配负对。 | 和 P20 全局对比分开。局部映射多解时评轨道平均或弃权，真实负例覆盖门优先。 |
| B2 周期电压的局部等变读出 | 节点置换 P 推送节点张量，图表改变下边分量按 n′=U⁻¹n+k_u−k_v 运输，回路和按 U⁻¹ 联合变换。损失仅在图表交集同槽对齐或对回路整数不变量拟合。 | 与普通 Graph Bias/边分类不同。任意 GL 后三符号出域即弃权。和相同节点类型、度数及拓扑的对照比较。 |
| B3 序列－局部图双潜变量 | s_t=Seq(x_≤t)，g_t=DeepSets(已见局部节点事件)，z_t=s_t+W g_t。仅用当前可观测事件的一致性误差保持 g，原 LM 学下一词。 | 不预测完整粗计划或未来边。和同参数 MLP、节点度/组成、无对齐支路比较。若 g 只重复 parser 或 C2 状态，结束。 |

三条路线均限定同合规前缀。从不把全 CIF 上的唯一映射传给网络，仅对历史配对作离线证书和索引。根不同、尚未提交边、未声明节点及超字母表标签独立保留状态。负例按组成、根元素、根度数匹配，防止把元素计数当作结构信号。最终仍需检验原 LM、原 C0/C2 的合理唯一、训练外新颖与几何。

[执行代码](../src/representation.py)
""")
    report("representation_cpu_feasibility",f"""
# 局部序列化对齐与强负例覆盖

{table(["划分:边事件","可用视图","根和一跳节点对应","普通拓扑","同图表精确","覆盖","唯一局部节点映射","唯一边槽","晶体组","同组成硬负例"],out)}

P53 已有 7,788 个完整图的全局唯一见证，P29 1,734/1,847 训练晶体有替代视图。局部可见图的对应关系少得多，有对称性时完整图的唯一证书不能当成线上已知。第 8 边首要局部目标在留出仅 3/872，只有 3 个晶体，三个局部图都有映射多解，同组成/根元素/根度匹配负例为 0。B1/B2 没过预写 15% 和 ≥30 留出组，未强行训练 Grouped CV 或给 AP。不同晶系、元素种类分母和逐视图不匹配保存在机器表。训练第 8 边仅有一个同组成硬负例，它与正例的拓扑摘要相同而同图表电压摘要不同，可作反例，无法估计总体规律。

{b["transformed_regions"]} 个已有真实部分图，在给定节点/边槽与方向证明后通过重编号、整数换基、镜像包裹的严格整数一致性检查。这里没有对任何原数据重生成序列。固定证明成立不等于所有观察前缀都能独立识别坐标图表或保持三符号域。

曾在汇总保存时把复合键误解包，保留失败日志和生成的同一逐视图文件，修复后复算，原始 P53/P54 未动。

[数值和分层](../structured_representation/cpu.json) · [逐视图](../structured_representation/matched_observations.jsonl.gz) · [首次日志](../logs/representation_attempt_001.log)
""")
    report("representation_novelty_audit","""
# 表示方向去重及结论

P20 已证明认证视图可作为正例，R@1 增量 44.07 pp，但纯组成参照 100%，验证没有同化学式的不同结构对，条件局部只有 train 19 / val 6。结论是强负例和条件证据不足。P54 对强控制另有反证，计入端点度与已见关系后，第 8 边 R2 增量仅 +0.0011。P56 的局部已见根对齐目标不同于全局检索和余边预测，覆盖门仍失败。P18 图注意力和 P35 指针也没有把局部对应作为监督。没有证据说明结构学信号超过原方法。

数学上只在有证书的部分图上谈不变性、等变性；同结构完整序列前缀不同可包含真正不同信息。未来文件只用于评估，组成硬负例罕见也不降低门槛。本轮 B 线归档。若以后能以原合法历史视图形成有覆盖的交换轨道，须先明确与候选可见的同组成、同度数控制的区别。

[P20](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) · [P54](../../P54_incremental_periodic_relation/reports/P54_decision.md) · [局部覆盖](P56_representation_cpu_feasibility.md)
""")

def adaptive(c):
    report("adaptive_search_candidates","""
# 等预算推理的三个候选

| 编号 | 数学决策与落点 | 最小对照及停止 |
|---|---|---|
| C1 双预算瓶颈调度 | 在 t=64 已有前缀和条件，估计核验通过 q_i、CPU 服务 c_i 和需要的 GPU suffix g_i。队列按 q_i/(λ_C c_i+λ_G g_i)，在预写双预算内决定继续或延后。平面二分类和成本回归 CPU 即可部署。 | 固定 FIFO、条件轮转、随机序、只用长度/节点/phase 成本预测。CPU 验证以 q_i/c_i 和冻结 worker-service 预算，分开只用 q_i 的等后缀槽。至少超过简单成本线 5%，同时几何、泛化和代理通过。 |
| C2 带配额的任意时输出 | 依据已观察的队列签名 b 及已分配个数 n_b，对上式乘 1/(1+n_b)，加入条件覆盖，预算到点返回完成的结构集合。 | 簇由可见前 24 词和条件预定，既不访问未来重构结构也不按实际距离选。和均衡轮转及 C1 去密度消融。多样性未上升或吞吐被抵消就 STOP。 |
| C3 继续计算价值 | 对状态 h_t 定义 V(h_t,Δb) = E[新增合理唯一收益 | h_t,继续 Δb] − λΔb，价值超过当前候选切换效用才继续。受控分支需共享前缀、等抽数和成本。 | 历史只有一条已走候选，不能估计未走续写或不同计算动作的反事实。本轮 BLOCKED。新的支持数据需独立预注册，不借 P39 单 EOS 结果。 |

回放使用 P46 标准 K=2 的 next-token head，分别读取原生 C0 和约束 C2 的历史轨迹。表中“候选 C2”指队列分配方案。最容易落地的是重构队列之前的双预算观测，改 GPU 压缩 batch 需要额外实测。每个候选在完整任务上都需核查新颖性、唯一、几何、形成能代理误差和每分钟端点。这里的模拟固定六个历史端点池，不改善生成分布，不产生新 SLICES。

[实际离线回放](P56_adaptive_search_novelty_audit.md) · [可读预算曲线](../adaptive_inference/cpu.json)
""")
    items=[]; pooled=[]; curves=[]
    for dec in ("C0","C2"):
        cc=c[dec]
        for s,v in cc["cells"].items():
            for arm in ("FIFO","RoundRobin","Random","Simple","RiskPerCost","Density"):
                row=v["curves"]["0.5"][arm]
                items.append((dec,s,arm,row["launched"],row["unique"],row["novel_unique"],
                             f'{row["geometry"]:.4f}',row["geometry_support"],
                             f'{row["proxy_abs_error"]:.4f}',row["proxy_n"],row["strata_coverage"]))
                for f,score in v["curves"].items():
                    x=score[arm]
                    curves.append((dec,s,f,arm,x["launched"],x["unique"],x["novel_unique"],x["proxy_hit"],x["geometry"],x["geometry_support"],x["cpu_service_s"]))
        for arm,v in cc["primary_vs_baselines"].items():
            pooled.append((dec,arm,v["individual"],v["delta_count"],[round(x,1) for x in v["CI"]],pct(v["overall_relative"],1)))
    with (D/"adaptive_inference/budget_curves.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("decoder","seed","fraction","policy","launched","unique","novel_unique","proxy_hit",
                                    "geometry_dist","geometry_support","worker_cpu_seconds"));w.writerows(curves)
    report("adaptive_search_novelty_audit",f"""
# 调度实测回放与历史重叠

四折按共同参考晶体隔离，6×500 个历史 C0/C2 端点。只用已读 64 Token 的状态/原生合法域、压力、熵和核变化预测结构合理性。C0 AUC 简单/丰富为 {c['C0']['AUC_simple']:.3f}/{c['C0']['AUC_rich']:.3f}，C2 为 {c['C2']['AUC_simple']:.3f}/{c['C2']['AUC_rich']:.3f}。AUC 的训练目标不读取测试匹配字段。预算曲线把截断后仍真实存在的候选按冻结匹配图再用 candidate_id 贪心重算去重，先全池复现所有原代表 ID。原审计资格仍带历史测试匹配排除，仅作为报表的评价口径，未用于模型训练或排序。几何仅在原有两两距离的子集报告，支持分母随队列变化。

{table(["策略","Seed","队列方法","完成","合理唯一","训练外合理唯一","几何均距","几何 n","代理 MAE","代理 n","请求组覆盖"],items)}

主预算为 50% 历史 CPU worker service 秒数。以串行资源总量计，超支项不产出端点。24 worker 并行调度、流水耦合和冷启动未实测。另算 25/50/75/100% 共用预先付出的 500×64 个 token 槽，再按 415−64 每条继续计。这个 padded row-token 模拟没有 GPU 秒或吞吐含义。C2 主槽预算下 Risk 相对 Random 的三 Seed 合理唯一分别为 176 对 200、165 对 190、172 对 182。历史 P30 C2 几何损失不能据此视作已经改善。

{table(["策略","队列差值","三 Seed 合理唯一差","合并差","50 组 bootstrap 95% CI","相对差"],pooled)}

丰富风险的分类性能提升没有转成对强成本基线的主终点收益。C2 主预算 RiskPerCost 相对简单成本排序三 Seed +0/+0/+1，合计约 +0.10%，CI 含零。Density 总量同简单成本基线。C0 两种复杂队列在相同预算下也不胜 FIFO、随机和轮转。故 B/C 排名不以弱 FIFO 对照的显著提升为准。

| 历史 | 原决策变量 | 当前区别和失败边界 |
|---|---|---|
| P28 DMBR/P31 DPP | 已有候选池的结构检索、行列式择优 | C1 在高成本重构前排队并限定实际服务预算，筛选收益须胜同成本简单序。 |
| P32 Graph-aware DBS | 束的 token 分数与同簇惩罚 | 不复制部分序列，不使用多束搜索，原采样不变。 |
| P33 投机 | draft/target 接受、加速 token | C1 保持模型一条预测，优化服务分配，以端到端检验。 |
| P34 MAP-Elites/GRPO | 内容描述子归档、变异与奖励优化 | C1 不优化或重采下一 Token；C2 的前缀密度不产生新档案变异。 |
| P37 在线蒸馏 | 训练学生对齐约束教师 | C1 只拟合低成本服务模型，策略和 LM 权重冻结。 |
| P38/P39 EOS 分叉 | 一条轨迹的具体 EOS 反事实 | 每请求一次固定观察点，当前不推断其未走分支。 |

[数值回执](../adaptive_inference/cpu.json) · [全预算曲线](../adaptive_inference/budget_curves.csv) · [冻结请求选择](../adaptive_inference/selected_requests.json)
""")

def scoring():
    weights=(25,20,15,15,10,10,5)
    axes=("新颖","收益","结构适配","计算","复现","解释","答辩")
    result=[]
    for line in (D/"candidate_ranking/inputs.tsv").read_text().splitlines():
        key,name,x,evidence,status=line.split("\t")
        pts=list(map(int,x.split(",")))
        result.append(dict(id=key,name=name,score=round(sum(a*b for a,b in zip(pts,weights,strict=True))/5,1),
                           axes=pts,evidence=evidence,status=status))
    result.sort(key=lambda x:(-x["score"],x["id"]))
    write("candidate_ranking/ranking.json",json.dumps(result,indent=2,ensure_ascii=False))
    report("candidate_ranking",f"""
# 候选排序

七项 0–5 打分，按 25/20/15/15/10/10/5 加权。分数是可复核的研究优先级判断，不解释为成功概率。生成收益在 CPU 阶段封顶 3。准入独立于分数。

{table(["排名","候选",*axes,"总分","打分证据","处置"],[(i,r['id']+' '+r['name'],*r['axes'],r['score'],r['evidence'],r['status']) for i,r in enumerate(result,1)])}

候选公式、源代码、权重、工程门与资源分别见 A/B/C 报告。A 线官方已有 mixer 与自然语言权重，后者与 MatterGPT 权重不混用。A1/H2/H3 主要作机制对照，H5 与 H4 是同一架构族，不把两者算两个创新。B 线近邻代码为 Graphormer、MaskGAE 和 Matformer，训练输出尚无权重。C 线目前是项目自写的预算队列，公开 SMC 项目不是本方法的直接部署依赖。完整流水线吞吐未实测的全部记为未知。

| 候选组 | 最小 CPU 门 | 将来唯一最低验证及停止 | 资源或阻塞 |
|---|---|---|---|
| A5 | 真实历史权重门关闭、尾部因果、地址运输 | 统一 NTP，带地址去地址、去 SSM、同参数对照，C0/C2 各≥300；长引用与结构端点达门 | 预计 0.25–0.75 GPU·h（单卡整个工程和试跑草案），现阶段缺生产内核 |
| A1–A4 | 参数/相关文献、分块和 state cost；固定已有接口对照 | A2 可作配平，无条件替换不作为独立 Pilot，若权重迁移需要重训并使控制失配即停 | 预计新训练 0.05–0.20 GPU·h/臂（历史 2000 更新参考），重建纯 SSM 成本未核实 |
| B1–B3 | 真实同根局部证书、硬负例与 A_train/A_val 隔离 | 先达 ≥15% 覆盖和 ≥30 验证组，且过强基线 AP；未通过不安排生成 | 当前标注阻塞，不用 GPU。若补齐，以单次小投影 0.05–0.20 GPU·h 为规划量级，未实测 |
| C1/C2 | 四折成功率/服务成本，固定预算及几何护栏 | 简单成本线的主预算增量 ≥5%，三 Seed 同向，下界>0，然后测等 GPU 和端到端 | 无生成训练，CPU 秒/内存随队列。若新外样本计时，预计 0.10–0.25 GPU·h，未获准 |
| C3 | 观察状态与未执行反事实动作的支持 | 先有配对续写数据，否则不跑风险价值算法 | GPU 成本不可从单轨迹估计 |

[混合架构](P56_hybrid_architecture_candidates.md) · [表征](P56_representation_candidates.md) · [调度](P56_adaptive_search_candidates.md) · [预写权重](../cpu_validation/analysis_lock.md)
""")
    return result

def ends(a,b,c,ranks):
    reg=b["by_split_stage"]["val:8"]
    ch=read("hybrid_architecture/mattergpt_hook.json")
    report("research_opportunity_map","""
# 研究空间与候选优先级

| 路线 | 现有证据支持的问题 | 目前最便宜的证伪 |
|---|---|---|
| A 骨干 | 远距离端点引用真实存在。已见声明可以由因果地址保留，部分权重迁移合同成立。 | 同一源检查点上固定可见前缀，长 V NLL 与冻结 C0/C2 的闭合效应是否超过地址去除和同参数 MLP。 |
| B 表示 | 完整同图不推出早期同可见区域，已见根关系定义有数学意义。 | 同组成匹配负例、跨图表支持和独立晶体覆盖。当前不足。 |
| C 推理系统 | 历史重构服务有异质性，队列策略最容易复现。 | 相同成本简化序、实际 GPU/CPU 两种预算、几何及训练外产出。复杂排序已无确定增量。 |

A5 优先验证可定位的网络结构机制，C1 为不同层级的备选。如果两者都不能通过强对照，应保留第一算法及标准训练基线，把可复现的负结果作为完整章节，重新选择局部误差或服务瓶颈这一科学对象。

[候选排序](P56_candidate_ranking.md)
""")
    report("cpu_feasibility_summary",f"""
# CPU 执行回执

| 路线 | 实际执行 | 状态 |
|---|---|---|
| A | 原生 51M 权重严格加载。在 3 个 70 词已有前缀上首尾干预、冻结门关闭，另做合成递推/分块、节点地址运输和缺地址保护 | 工程 CPU PASS。官方 Hopper 复合缓存和数值合同 BLOCKED |
| B | 真实固定四边事件的根和一跳多重电压图、局部映射与要素分层，64 个整数变换单测 | 表示合同 PASS，样本门 FAIL，未拟合不足的数据 |
| C | 3,000 现有请求，分组四折风险及成本拟合、4 个预算、6 种队列。全池先复现冻结去重 | 离线 PASS，强基线增量 FAIL，真实端到端 GPU 未验 |

0 GPU·h。远程 compute-2 CPU，nvidia-smi 仅资源读取。图表样本为已存统计和内存变换，无新生成、新重构或 DFT。训练只有轻量 CPU 风险回归（任务允许），未训练 MatterGPT。保留源获取失败和表示汇总失败日志。

[CPU 预验](../logs/preflight.log) · [A 数学参考](../hybrid_architecture/cpu.json) · [B 数据](../structured_representation/cpu.json) · [C 数据](../adaptive_inference/cpu.json)
""")
    report("thesis_innovation_positioning","""
# 论文贡献定位

1. 第一核心候选仍为 SLICES 的动态端点引用与闭合预算约束。P30 对固定队列的结构产出/效率支持明确，几何平均距离保留 77.7% 的护栏失败和整体判定需要同时披露。通用 grammar-constrained decoding 原理已有先例。
2. 标准 K=2 Parallel MTP 是训练方法和强基线。P46 的 C2 三 Seed 局部增益 +9.67 pp 与 C0 代价、总表 INCONCLUSIVE 同时写。P55 未发现独立高压 H2 迁移，退出改权重和辅助 Loss 的复测。
3. 第二创新尚未成立。H5 的贡献假设是让已观测语法地址有独立的跨时状态和可去除的训练参数，而保留原词表条件生成。其动机可复验，开关等价与因果已通过。只有当等参数上位对照不解释、跨 Seed 复现且端点优越时，才写第二核心算法。队列优化若仅胜 FIFO/随机，适合论文作为服务尽责的探索。

可写：“我们验证了地址记忆的因果可接入性，并提出待端点验证的混合架构。” 不能写“混合已经更快或更准”“SSM 首次引入晶体生成”“代理命中证实物理质量”。B/C 的归档保留阴性结果和成本适用范围。
""")
    report("P57_execution_plan","""
# P57 单 Seed 条件预注册草案

**DRAFT，未放行正式 Pilot。** 唯一首选 A5。首道门是隔离环境在 H20 上的生产内核、官方 Mamba-2 输出与 CPU 参考等价、真实 prefill 与 step 及 batch padding/状态缓存、零门原始 logits 和 C0/C2 接线。通过值 FP32 参考最大误差 ≤1e−5（统一顺序），BF16 集合/边界以预先选好的 FP32 校验及容差合约另锁，不追溯放宽。未知地址必须返回零。包、ABI、CUDA/PTX、父模型/数据/源码及设备身份要锁。CPU 端完成了参考代数和 3 个冻结短前缀；缺 H20 生产包和真实增量缓存，无本轮 GPU 授权。

试验只在工程门及单独授权之后。Seed42。权重起点 P17 M1，匹配 P46 训练顺序，2,000 updates、batch32、约 9.266M 原始监督 Token、原 AdamW/学习率及头。必备 Frozen MatterGPT、同曝光 MLE、标准 K=2、P48 W3、H5、等参数残差 MLP。H5 的无地址 SSM、地址无 SSM 至少各一臂才能声称两者互补，机制对照不足时只做限定的工程 Pilot。P48 W3 当且仅当起点、schedule、有效曝光和配置 SHA 可对齐才作为同曝光对照，仍在共同新请求上测。冻结旧终点只作历史，禁止并入新队列。 已核对 P46 M1/M3 与 P48 W3 的收据，初始权重、批顺序、2,000 更新及 9,266,069 原始输入 Token 相同，活跃时间各为 118.8、126.5、132.4 秒。正式复用时仍需核验评估用快照和运行配置。 [收据比对](../candidate_ranking/P57_comparator_receipts.json)

- 每臂 C0/C2 各 500 个独立成对请求，资源低于预估时在观察任何端点前统一定每臂 300。冻结至少 50 个条件组、固定形成能目标与晶系配额、统一重构后端和 P28 首 EOS 读出；独立请求与历史重复种子需做哈希核查。两种 decode 分别保留分母。
- 工程机制主指标为按晶体组在已冻结的长引用 V 位置（声明到目标 >128 Token）原词表 NLL，H5 相对同参数控制和最强历史基线需改善 ≥0.05 nat，配对 95% 下界为正；对≤128 子组要求非劣，预写边界 0.02 nat。不能仅靠额外参数或选择步骤通过。
- 生成主指标为全部请求分母的合理唯一率，C0 和 C2 各比较。C2 比参数控制及冻结 K2 至少 +5 pp 且 Holm 的组配对下界>0，C0 非劣边界 −5 pp。训练外合理唯一、几何比≥0.90、代理 MAE 恶化≤0.05 eV/atom 并保留覆盖≥0.90、端到端合理唯一/min 比≥0.90，和同 wall-time 检验并列。95% CI 按配对条件晶体重抽，失败、首 EOS 和 timeout 仍留分母。
- 记录同曝光和同活跃 GPU 时长两个队列、原生推理 Tok/s、分阶段端到端、加载与峰值。以 P46 2000 更新约 119–126s 活跃和 5.32–5.56 GiB allocated 为参考，估计新机制臂和控制总训练/工程 0.15–0.40 GPU·h，生成和持卡等待 0.10–0.35 GPU·h，总 0.25–0.75。预计峰值 8–16 GiB（估算，实测超位预算即停）。前瞻单 H20 硬上限建议 0.75 GPU·h，CPU 结构服务单独记录。需用户授权设备、是否共享、时间和硬上限。 compute-2 预检时根分区可用空间为 0，依赖构建、临时目录和 CUDA 缓存必须放在新建挂载盘路径，并在 GPU 工程前核实。 [资源快照](../logs/preflight.log)
- 独立失败条件：缓存/因果不对、参数或曝光不齐、长 U/V 局部目标或端点未过、有效吞吐/质量护栏损害、对照消融近似等价。停止后保留全部，不能追加训练或从多设种子挑最佳。单 Seed PASS 仅候选局部复核资格，三 Seed 正式独立确认须另审批。

C1 备选只有另外一个冻结未看开发队列上超越简单成本排序并达到双预算护栏时才可申请实际计时，固定 50% 主预算且保留 4 切点。当前 C2 +1 个端点的局部值没有达到标准。B1–B3 不启动模型训练。
""")
    report("decision",f"""
# P56 最终判定

**CONDITIONAL GO。先核验 H5 的生产接入，不放行 P57 单 Seed 正式训练。** 第一顺位 A5 语法寻址的 SSM 残差记忆。第二顺位 C1 双预算瓶颈调度。两者作用于不同阶段。B 线覆盖不足，归档。现有证据未建立第二核心算法。

| P57 要求 | 第一候选当前证据 |
|---|---|
| 独立技术区别 | 已见节点地址＋递推状态与 P18/P35/P17 有可消融区别，已有混合、图 SSM 和历史记忆先例 |
| 原始论文和代码 | 生产 mixer 的固定开源源码与官方论文已核查 |
| MatterGPT 迁移 | 冻结 51M 检查点严格加载，原 logits 可逐位回退 |
| CPU 正确与因果 | PASS。参考递推、已见地址、重标和真实尾部扰动均过 |
| 工程成本 | 理论窄分支 FLOPs 约 +1.1%，生产 step、KV/SSM/cache、H20 包与实际吞吐未验 |
| 可证伪假设/强对照 | 长引用分层、同参数、无地址/无 SSM、固定 K=2 和 W3 已写 |
| C0/C2 生成及独立停止 | 草案已写。现阶段实际生成收益未知。 |
| 联合准入 | **BLOCKED**，只到生产接入工程合同 |

## 最终问题索引

1–6. 中位 127/133 Token 适合研究结构建模，现有核心注意力交互占比不足以直接归因加速。留出 {pct(a['cohort']['A_val']['beyond128'],1)} 的真实 U/V 引用超过 128。纯状态模型有召回风险，H5 保留原显式注意力和地址表。普通交替较好复现，但方法重叠直接。已核查成熟的上游实现，目标环境内核未验。 [A 定义](P56_hybrid_architecture_candidates.md) · [A 实证](P56_hybrid_cpu_feasibility.md)

7–12. P20 主要缺同组成硬负例及真实条件覆盖。P56 的局部根构造有明确因果边界，第 8 边只有 {reg['same_typed_region']}/{reg['available']} 个留出视图，唯一局部映射为 0。固定见证变换可严格验证，强基线以外的学习信息不可推定。 [B](P56_representation_cpu_feasibility.md)

13–18. C1 可预测部分风险并排队，较 FIFO/随机的 CPU 回放有明显幅度；较简单成本排序几乎无增量。分配决策不同于 DPP/DBS/MAP-Elites，仍与一般预算排序相近。暂无端到端每分钟、等实际 GPU 秒或恢复完整 C2 多样性的证据。 [C](P56_adaptive_search_novelty_audit.md)

19–25. H5 的独立网络机制潜力最高。简单队列最易复现，H5 的理论开销当前单卡可尝试工程认证。生成收益只是优先检验的假设，候选暂不进入单 Seed 正式 P57。若生产合同或等参数消融失败，不继续调网络。第二候选只能在强成本基线有独立通过时推进。若均失败，应将下一项明确为一个新的可观测端点错误或系统瓶颈，而不重复已停止的 MTP 助损失。 [排序](P56_candidate_ranking.md) · [P57 草案](P56_P57_execution_plan.md)

compute-2 CPU，0 GPU·h。历史判定、样本和权重原地保留。
""")
    with (D/"reports/P56_experiment_summary.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("test","n","metric","numeric","status","gpu_hours"))
        w.writerows([
           ("A frozen hook",ch["n_examples"],"gate-off logits","bitwise","PASS",0),
           ("A raw inference production",0,"H20 kernel and hybrid cache","unverified","BLOCKED",0),
           ("B prefix8 checked views",reg["available"],"typed matched",reg["same_typed_region"],"FAIL",0),
           ("C C2 half budget vs simple",1500,"unique delta",1,"FAIL",0),
           ("C C0 half budget vs FIFO",1500,"unique delta",-54,"FAIL",0),
           ("P57 admission",0,"training released",False,"BLOCKED",0)])

def main():
    hist()
    a=read("hybrid_architecture/cpu.json")
    h=read("hybrid_architecture/mattergpt_hook.json")
    b=read("structured_representation/cpu.json")
    c=read("adaptive_inference/cpu.json")
    hybrid(a,h);rep(b);adaptive(c)
    ranks=scoring()
    assert [q["id"] for q in ranks[:2]]==["A5","C1"]
    ends(a,b,c,ranks)
    print([(x["id"],x["score"]) for x in ranks])

if __name__=="__main__":main()
