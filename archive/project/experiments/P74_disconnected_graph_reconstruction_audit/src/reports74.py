"""Render P74's traceable reports and cross-check named deliverables."""
from collections import Counter
from pathlib import Path
from statistics import mean,median
import re
import time

from common74 import *

BACK="../../../repositories/SLICES-v4.0.2/src/slices/"
P73REF="../../P73_c2_failure_mechanism_audit"
P53REF="../../P53_periodic_graph_relation_prediction/src/graph53.py"
C2REF="../../P30_constrained_curriculum/src/mask30.py"


def grid(header,rows):
    out=["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |"]
    out.extend("| "+" | ".join(str(v).replace("|","\\|") for v in r)+" |" for r in rows)
    return "\n".join(out)


def report(name,title,*body):
    (H/"reports"/f"P74_{name}.md").write_text("# "+title+"\n\n"+"\n\n".join(body)+"\n")


def num(v):
    return f"{v:.3f}"


def hist_reports(hist,other,s,control,rejs,eos):
    link="[逐图原文、原始 Token、日志和谱](../periodic_graph/disconnected_145.json)"
    report("historical_data_audit","P73 原始证据与身份恢复",
           "【已直接核查】P71、P72、P73 的历史清单逐文件校验通过，分别为 16,572、105、73 项。全部 145 个断连失败、44 个原生图拒绝和 34 个缺 EOS 请求按不可变 Sample ID 接回原 JSON、SLICES、Token 和原后端状态。",
           grid(["队列","请求","本轮可复核证据"],[
                (145,145,"原生图接受、原始故障、警告、矩阵、精确子群"),
                (44,44,"原 Token、Parser、原生首拒绝分支和等价变换"),
                (34,34,"原 415 Token、闭合预算与 P73 备选后缀")]),
           f"[历史裁决]({P73REF}/reports/P73_final_decision.md) · [完整性日志](../logs/historical_integrity.log) · [源码与数据](../source_audit/source_identities.json)")
    report("145_disconnected_graph_manifest","145 个断连商图原始账本",
           "【已直接核查】145/145 历史原生 checker 接受，原代码重建矩阵的同时重新核对原 Token 与图。每例保留元素、原多重边、归一边、三向电压、节点映射、连通分量、原日志摘要、缺失 CIF 状态及 NPZ 矩阵。142 条现场记录 dot 失败，3 条现场先在 GFN-FF 目标构造失败。",
           link,"[逐图可筛选 CSV](../connectivity/disconnected_145.csv) · [秩谱和参考节点](../nullspace/summaries_145.json)")
    report("44_graph_rejection_manifest","44 个原生拒绝图原始账本",
           "【已直接核查】44 条均有合法 C2 EOS、可解析 SLICES、原始有向边实例、标签、原生拒绝源行。索引保留原文本和所有诊断副本。",
           "[44 条逐图全部证据](../graph_validation/44_graphs.json) · [索引 CSV](../graph_validation/44_rejection_summary.csv)")
    report("34_eos_failure_manifest","34 条历史缺 EOS 轨迹",
           "【已直接核查】34 条保持原 415 Token、实际最后一条完整边、最后九槽 C2 原掩码和新掩码、最短闭合预算、首次被新规则阻止的位置以及原 P73 保存见证。备选没有历史匹配 CIF。",
           "[34 条完整账本](../eos_replay/34_trajectories.json) · [索引 CSV](../eos_replay/34_result_summary.csv)")
    lift=Counter(str(r["lift_components"]) for r in hist)
    report("periodic_graph_connectivity","商图、周期提升与矩阵连通性",
           "【数学推导证明】边 (u,v,t) 把 (u,z) 连到 (v,z+t)，反向取 −t。整数对早期解析对应输入晶胞的坐标轴，未给物理基矢长度。P53 认证读取原边实例，冻结 Parser 做方向归一和相同边去重后交给旧后端。原生环基由生成森林及每条非树边闭环组成。",
           "一条基环的电压是边电压按方向求和。第 j 个商图分量的提升由 Z³/H_j 的余类枚举，其中 H_j 为该分量环电压的整数生成子群。各分量独立相加。Smith 秩 < 3 时余类可数无限。满秩时是三个 Smith 不变量乘积。海量平移副本也不会连接不同商图分量。",
           grid(["个数或类型","历史计数"],[
               ("商图与坐标关联矩阵分量同数",sum(r["quotient_components"]==r["matrix_components"] for r in hist)),
               ("提升为可数无限",lift["COUNTABLY_INFINITE"]),
               ("提升恰有二分量",lift["2"]),("提升恰有三分量",lift["3"]),
               ("两个连通分量定义在此实例恰好同数",sum(r["quotient_components"]==r["lift_components"] for r in hist)),
               ("全部分量分别有 rank-3 电压",s["count_all_components_rank3"])]),
           f"【已直接核查】图的 pooled 电压秩为 3，不能据此判每个分量均贯穿全晶格。 [原图解析与方向定义]({P53REF}) · {link}")
    report("reconstruction_matrix_audit","独立重建源码所用矩阵",
           "【已直接核查】将归一边顺序固定。令 A∈Z^(m×n) 为边－点关联矩阵，源减一、目标加一，自环抵消。T∈Z^(m×3) 为边电压。原生生成森林构造 C∈Z^((m−n+k)×m)，C A=0，C T 为闭环目标。按旧 Net 顶点顺序逐分量去掉最后一个冗余星，F 是 n−k 条独立星行（−Aᵀ 的子集）。",
           "实际弧矩阵 B=[C;F] 是 m×m，未知量为每条弧的三个分数坐标分量 X_e。后端计算 X_e=B⁻¹ P。旧右端 P=[C T;0_(n−1)×3] 按单分量分配，比 B 多 k−1 行。P74 从冻结边独立构造 A、C、F、B、P，与原 Net 数组逐元素核对。145/145 在单独调用原弧乘法时出现同类不兼容。142/142 与原历史记录的整套矩阵形状完全一致。",
           "以 n−k 行零星坐标替代仅用于证明和组件内规范解。X_e=A R+T，R 是 n×3 顶点分数坐标。各分量树根坐标以显式规范固定。物理晶格度量是之后的 3×3 对称正定决策，几何优化还涉及长度、角度及余循环参数。原路径另外从节点 1 取唯一最短路径树。",
           f"[Net 构造]({BACK}tobascco_net.py#L210) · [弧求解]({BACK}tobascco_net.py#L968) · [标准坐标恢复]({BACK}core.py#L1359) · {link}")
    report("rank_nullspace_analysis","秩、零空间和精度",
           "【数学推导证明】A 的精确秩 n−k 来自生成森林的单位余子式。分量指示向量构成其全零空间基。固定一个根后列空间不变，剩余零空间维数 k−1。C 的各行独占一个非树边坐标且与 A 像空间正交，配合 F 使 B 的精确秩为 m。故弧方阵 B 满秩，现场异常属于尺寸不兼容。",
           "145 图保存每个矩阵的 SVD 谱、阈值、非零谱条件数与全秩条件数。阈值 max(shape)×eps64×σmax。秩以精确森林证书与 SVD 交叉核对。保留各分量向量、单全局参考点条件下的相对基和 X_e=A R+T 的残差。",
           "[145 逐图谱与参考节点](../nullspace/summaries_145.json) · [预定义统计规则](P74_statistical_protocol.md)")
    report("component_translation_derivation","分量间平移自由度的来源",
           "【数学推导证明】R' = R + Z U，其中 Z 为 n×k 分量指示矩阵，U 有 k×3 个分量平移参数。A Z=0，因此 R 与 R' 给出同一 A R+T，也保持原有各环电压。固定一个整体平移后仍有 3(k−1) 个局部实自由度，在分数坐标中周期取模。一个缺额指一个标量节点坐标方向，每个图再乘以 3，142 是请求数。",
           "该结论在固定共同 L 与指定组件内弧的条件下成立。原拓扑也不直接给出共同晶格的物理度量、组件形状、非键邻接或排斥能。若显式加入空间群轨道对应、跨组件距离或能量项，可引入新约束，必须另测。单个空间群头部编码未被原弧系统用来绑定两组坐标。",
           "[各分量的参数族形式](../reconstruction/component_coordinate_families.json)")
    m=[r for r in hist if r["historical_group"]=="MATRIX_EXCEPTION"]
    q=[r for r in hist if r["historical_group"]=="UPSTREAM_OTHER"]
    get=lambda z,key: num(mean(x[key] for x in z))
    lfmt=lambda xs: ", ".join(f"{k}×{n}" for k,n in sorted(Counter(str(r["lift_components"]) for r in xs).items()))
    report("142_vs_3_analysis","142 个现场维度错误与 3 个先发错误",
           grid(["指标","142 个维度异常","3 个先发异常"],[
               ("平均商图分量",get(m,"quotient_components"),get(q,"quotient_components")),
               ("提升分量计数分布",lfmt(m),lfmt(q)),
               ("平均矩阵分量",get(m,"matrix_components"),get(q,"matrix_components")),
               ("平均秩缺额",get(m,"rank_deficit_vs_connected"),get(q,"rank_deficit_vs_connected")),
               ("平均零空间维度，单坐标未固定",get(m,"scalar_nullity"),get(q,"scalar_nullity")),
               ("缺额=k−1", "142/142","3/3"),("cocycle 警告",142,3),("历史重构失败",142,3)]),
           "【已直接核查】3 条原始日志先打印 math domain error，然后外层解包 None。只运行原 GFN-FF 目标生成针对这 3 条复核，异常都定位在 core.py 1201 行的目标内积平方根。若沿独立矩阵诊断继续，3 条同样有 k−1=1 的后端尺寸不兼容；现场最先触发的是内积域错误。",
           grid(["Sample ID","第一异常行","错误","平方根的两项输入"],
                [(r["sample_id"],r["exception_events"][0]["line"],r["exception_events"][0]["message"],
                  r["exception_events"][0].get("sqrt_inputs",NA)) for r in other]),
           "[三条目标构造原始回放](../reconstruction/three_upstream_replay.json) · [输出日志](../logs/three_upstream_full_trace.log)")


def reconstruction_reports(hist, summary, components, controls, syn):
    report("reconstructor_source_audit","冻结重构器的输入和隐含连通合同",
           f"【已直接核查】Parser 将规范方向的边、原元素节点和整数电压传到 `convert_graph`。原 `check_SLICES` 查环数、节点覆盖、轴支撑及基函数异常，无单分量 guard。基函数返回 −1 或打印缺基警告也不会自动成为拒绝。 [Parser]({BACK}core.py#L283) · [checker]({BACK}core.py#L471) · [Net 格式]({BACK}core.py#L1228)",
           f"【已直接核查】`get_cocycle_basis` 要求 n−1 并创建同样行数的零坐标。随后 `to_structures` 形成 P 并执行 `B⁻¹P`，再以节点 1 的单一最短路径树恢复所有坐标。GFN-FF 位于弧矩阵乘法前。后续是缩放、可选 Stage 2 以及旧 MLIP 精修。 [cocycle]({BACK}tobascco_net.py#L210) · [重构入口]({BACK}core.py#L1801) · [坐标]({BACK}core.py#L1359)",
           "代码级故障是把通过检查的多分量输入交给单分量实现并产生晚期维度报错。数学级问题是即使修复尺寸与遍历，也缺少能确定分量位置的约束。")
    same=sum(x["case_nodes"]==x["control_nodes"] for x in controls)
    same_e=sum(x["composition_jaccard"]==1 for x in controls)
    report("connected_graph_control","145 对冻结历史连通图对照",
           "【已直接核查】从 1,247 个 C2 合理且商图连通的历史端点中一次性选 145 个不重复控制。最小代价派对使用节点差、边数差、元素集合 Jaccard、逐轴非零边数差与 pooled 电压秩。相似度仅用于对照，不作为成功回归。失败组没有历史晶胞规模供匹配。",
           grid(["指标","实际值"],[
               ("一一配对 / 原 CIF 完整性",f"{len(controls)} / {len(controls)} SHA 已核"),
               ("同节点数",f"{same}/{len(controls)}"),
               ("平均节点数绝对差",num(summary["mean_match_node_difference"])),
               ("平均边数绝对差",num(summary["mean_match_edge_difference"])),
               ("元素集合 Jaccard 中位",num(summary["median_match_element_jaccard"])),
               ("元素集合完全一致",same_e),
               ("pooled 周期电压秩相同",summary["controls_equal_rank"]),
               ("对照弧矩阵与 RHS 尺寸相容",len(controls))]),
           "因控制组按历史成功条件选择，不能据此估计任何连通图的成功率或将化学差异归零。合成图补充尺寸的受控对照。",
           "[对照身份、维度、晶胞与 CIF 路径](../reconstruction/connected_controls.csv) · [完整矩阵诊断](../reconstruction/connected_controls.json)")
    table=[]
    for j in syn:
        s=j["source_matrix"]
        f=j["fixture"]
        d=j["original_call"]
        ge=j["geometry_certificate"]
        error=d.get("relative_fractional_in_truth_cell_RMSD_A",[])
        table.append((f["name"],len(f["elements"]),s["quotient_components"],s["lift_components"],
                      d.get("graph_accepted",NA),s["anchor0_scalar_nullity"],d["stage_count"],
                      num(ge["known_edge_root_rec_RMSD_A"]),num(error[0]) if error else NA))
    report("synthetic_periodic_graph_tests","已知几何的原后端小型 CPU 对照",
           "【CPU合成实验验证】7 个明确晶格、分数坐标、边端点和复制晶胞的夹具。边是夹具预先定义的连接，标签由真实坐标复制差反解保存。用原 SLICES to_structures 小型调用，每例 25 秒上限，relax_model=none。仅小夹具允许原几何阶段，历史 145 图只分析矩阵。阶段 2 返回的几何、尺寸异常和原始日志都保留。",
           grid(["夹具","节点","商图 k","提升 k","原生通过","固定全局根的秩缺额","原后端返回阶段数","已知 RHS 的组件 RMSD Å","原标准坐标在真实晶胞口径 RMSD Å"],table),
           "连通六节点及单节点夹具均返回标准与第二阶段结构。六节点真实几何并未被拓扑唯一恢复。三组断连对照及双分量有限指数、低秩情形均按预测报相应尺寸错误。商图连通但提升指数二的对照图被原生拒绝，进入强制诊断调用时另有晶格基失败。CPU 合成结果用于接口诊断。",
           "[坐标真值、原后端数据、几何误差](../synthetic_tests/results.json)")
    report("componentwise_reconstruction","分量内求解与共享整数坐标系",
           f"【已直接核查】逐个重建 {components['total_components']} 个分量的独立森林、弧矩阵与根固定坐标。在同一观测整数图表，用给定余循环零规范分别得到 X_j 与 R_j。与整体参考解的最大坐标误差为 {components['gauge_difference_max']:.2e}，弧残差上界 {components['radius_residual_max']:.2e}。这些是无物理度量的拓扑规范解。",
           grid(["分量或图","数量"],[
               ("可单独计算 3D 原生重心度量的分量",components["metric_statuses"]["NATIVE_BARYCENTRIC_METRIC"]),
               ("周期电压秩不足 3 的分量",components["metric_statuses"]["INSUFFICIENT_CYCLE_VOLTAGE_RANK"]),
               ("所有分量均得到本底度量的图",components["all_metrics_available"]),
               ("该口径各分量独立度量数值一致的图",components["all_metrics_agree"])]),
           "原图标签已共享同一整数图表。独立求得的几何度量不同，不可由分别选择的三个物理基拼装成已知共同晶胞。低维分量也可能在已知三维共同晶格内存在，低秩只限制各自图中可见方向。",
           "[逐分量参数化输出](../reconstruction/component_coordinate_families.json)")
    report("component_merge_analysis","合并输出为参数族",
           "【数学推导证明】在保持元素、边、平移和共同整数标签的前提下，候选族为 r_j(τ_j,L)=(R_j+τ_j)L，每个分量一个 τ_j∈T³。令 τ_0=0 固定整体原点，L 为未由输入明确给出的共享物理晶格。对给定 R_j 的内部输入，仍需要确定独立的 k−1 相对平移向量。NPZ 的零根仅作为参数表示。",
           "【CPU合成实验验证】双分量和三分量例基于同一原图和同一 L，平移末组件后跨组件距离变化，已声明边的每一条弧保持逐值相同。P74 因此输出相对位置符号及组件内规范坐标，未创建任何历史合并 CIF。",
           "[可辨识性真值对照](../synthetic_tests/results.json) · [参数族](../reconstruction/component_coordinate_families.json)")
    report("reconstruction_interface_decision","接口问题和信息边界裁决",
           grid(["类型","观察","结论"],[
                ("实现兼容性","142 条现场乘法形状复现，再加 3 条潜在尺寸问题","显式连通性诊断和后端合同需要修复"),
                ("上游数值","3 条现场内积目标域错误","独立定位，修形状不能处理"),
                ("拓扑下的信息少","145 条都有分量相对平移自由度","附加测量或独立物理模型才可挑选合并族成员"),
                ("物理不可行","各图无匹配参考几何或全局搜索","数据不足，INCONCLUSIVE")]),
           "两类归因重叠。同一个请求可以有实现不兼容，也可以在数学上缺唯一几何。140 余个后端错误不能按工程修复的情景直接换算成新合理晶体。")


def validators_reports(rejects, receipt, eosreceipt):
    orig=receipt["reasons"]
    details=grid(["首拒绝原因","例数","原合同是否满足","实现不一致证据"],[
        ("节点映射",0,"—","无"),("元素映射",0,"—","无"),
        ("轴支撑缺失",orig["PERIOD_AXIS_ABSENT"],"不满足非零轴支撑","已测视图一致"),
        ("多重边或自环拒绝",0,"—","无"),
        ("商图环数 < 3",orig["CYCLE_COUNT_LT3"],"不满足图完整性门","已测视图一致"),
        ("标签转换与规范化差异",0,"—","无"),("未决首拒绝",0,"—","无")])
    report("44_graph_rejection_audit","44 个原生拒绝的源分支",
           "【已直接核查】原生成 C2 接受 44 个实际 EOS，Parser 成功，冻结原生检查拒绝。标签可被解析且符号合法。43 个缺至少一个非零电压轴，1 个归一后商图环数不足三。两者都违反现行完整 3D 检查，低维图在较宽的周期图定义下仍有数学意义。",
           details,"[每图首拒绝、秩和规范化](../graph_validation/44_graphs.json)")
    report("graph_validator_consistency","四层图合同",
           grid(["层","实际约束","44 图状态"],[
                ("Token mask","词法、连续端点索引、闭合预算、全覆盖 EOS","44 通过"),
                ("Parser","分段、元素、方向和整数像标签","44 通过"),
                ("Native graph validation","循环和周期支撑等","44 拒绝"),
                ("Reconstruction","矩阵及嵌入还需匹配后端域","历史没有运行")]),
           f"【CPU合成实验验证】本轮对 44 个图实际测试反序重新编号、边重排、反边取负、同步置换晶胞轴、组合变换共 {receipt['n_variants']} 个等价视图。转换还原后逐一核对带多重边的规范袋，原生首拒绝分支无变化。C2 不覆盖原生图门属于原设计的机制边界。",
           f"[原 C2]({C2REF}) · [原生图规则]({BACK}core.py#L471)")
    ds=[r["reduced"]["raw_original"] for r in rejects]
    m=[r["reduced"]["retained"] for r in rejects]
    report("minimal_counterexamples","44 个同拒绝分支的局部最小反例",
           f"【已直接核查】每个图保留原始声明及所有节点覆盖。在诊断副本逐条尝试删除边，每次只在保留同一拒绝行时接受更小输入。最后证明每个副本再删任一边就会失去覆盖或改变分支。44/44 得到一边最小证书。原边数中位 {median(ds):g}，缩减边数中位 {median(m):g}，范围 {min(m)}–{max(m)}。",
           "该最小性是固定节点、保持首拒绝的 1-minimal。未证明全局最少边。原档图未删除或替换任何边。研究附带的逆向等价回放也不更改图验证规则。",
           "[逐图最小反例与等价视图](../graph_validation/44_graphs.json)")
    cond=eosreceipt["conditions"]
    report("EOS_budget_audit","415 槽与 EOS 的边界",
           "【已直接核查】原采样从 BOS 后执行 415 个位置，EOS 是其中一个采样 Token。旧 mask 的搜索只预留内容事件成本，未单独为 EOS 扣一格。每条缺 EOS 轨迹跑满窗口，最终 Token 后全节点覆盖且落在完整边态，但已经没有位置可消费 EOS。",
           grid(["逐图已确认条件","34 例中的数量"],[
                ("采样窗口内曾允许 EOS 但实际未选",cond["EOS_once_available"]),
                ("最后一个可采样位置允许 EOS",cond["EOS_available_at_last_slot"]),
                ("首次将失去 EOS 机会的位置本来允许 EOS",cond["EOS_available_at_first_removed"]),
                ("窗口耗尽后第一次或再次达到完整边与全覆盖",cond["Full_coverage_after_expiry"])]),
           "一例在更早位置可以立即 EOS，实际继续生成。其余 33 例在窗内从未达到可消费 EOS 的状态。不是已采样 EOS 被读出丢掉。")
    report("EOS_minimal_patch","独立 EOS 槽修补分支",
           "【数学推导证明】调用原 C2 mask，但把内容可用预算设为 r−1。原合法 EOS 的阈值为零，因此 r≥1 时原 EOS 允许性完全相同。如果 r=1 且原终止谓词满足，唯一候选是 EOS；否则拒绝强制 EOS。保持原词法、引用和覆盖条件。仅去掉占满 EOS 槽而失去终止路径的动作。",
           f"【已直接核查】{eosreceipt['checked_positions']:,} 个历史位置逐个与 P73 动作后精确最小长度对照，旧 EOS 谓词完全相同，现有 {eosreceipt['archived_valid_paths_retained']:,} 条合法完成轨迹逐 Token 保留。完整合法集合只有在必要的预算边界发生最小收缩。",
           "[分支源码](../eos_replay/P74C_eos_reserve_patch/eos_reserve.py) · [回放收据](../eos_replay/receipt.json)")
    report("34_trajectory_replay","34 例 EOS 回放的结果",
           grid(["指标","数量或状态"],[
               ("原始缺 EOS",34),("EOS 槽可完成",34),("原 P73 备选后缀 Parser 往返",34),
               ("备选后缀原生图检查通过",34),("补丁后完整首 EOS",34),
               ("CIF 重构新验证","0，NOT AVAILABLE"),("最终合理结构新验证","0，NOT AVAILABLE"),
               ("图级未恢复",0)]),
           "【已直接核查】每条备选使用冻结失败前缀与已存见证，无新模型调用。因无同一备选后缀对应的历史三维结果，34 只能作为图级恢复候选。",
           "[逐条前缀及备选](../eos_replay/34_trajectories.json)")


def closeout(hist,s,components,g,er):
    report("graph_geometry_identifiability","周期商图能确定哪些几何量",
           "【数学推导证明】输入直接给元素、拓扑、电压及有时的空间群标签。它固定整数复制关系、环生成子群和图内线性拓扑关系。物理晶胞尺度、晶格角及非边距离没有直接编码。即使固定公共 L 与每条边的度量，145 个图仍有 3(k−1) 个内部相对位移自由度。",
           "【CPU合成实验验证】为双分量构造保持边矢量却改变分量间距离的两份已知坐标，直接证明这个固定图不能唯一给出三维结构。两份只满足构造的图约束，物理可行性没有由该测试验证。",
           "[合成证书](../synthetic_tests/results.json) · [位移推导](P74_component_translation_derivation.md)")
    report("information_sufficiency","按量区分信息充分性",
           grid(["要求","原图是否给足","需要的额外信息"],[
               ("还原固定整数图表的边和电压","给足","使用原始标签与节点映射"),
               ("给定各边向量和公共 L 后，分量内坐标","在每个分量固定原点后给足","提供弧 RHS；P74的重心规范是算法选择"),
               ("共同物理晶胞与分量内形状","一般不足","度量、局部几何或有约束的优化目标"),
               ("分量间相对位置","不足","跨分量位置锚、距离、联合物理目标或独立几何标签"),
               ("稳定性 / 能量 / 唯一合理结构","INCONCLUSIVE","独立结构参考、适用力/能量模型及几何验证")]),
           "【由历史数据推断】组件分解可以准确报告不可辨识的参数。它为接口调试和参数识别提供基线，不能跳过补充信息。")
    report("reconstruction_failure_boundary","重构失败不能直接推导物理结论",
           "【已直接核查】145 个历史失败均无最终 CIF。已复现实测 142 例维度不一致和 3 例更早的 GFN-FF 域错误。145 例均有结构性相对平移自由度。几何可实现性、能量、力和物理稳定性均 NOT AVAILABLE。",
           "【数学推导证明】弧方阵满秩与顶点坐标向量存在多个等价参数簇可同时成立，余空间由已验证的关联矩阵确定。粗略排除整个多分量类别会改变输入族，并可能丢掉原生语义允许的图。",
           "[输入与原失败证据](../periodic_graph/disconnected_145.json)")
    r=grid(["方向","现有证据","下一步准入"],[
        ("明确后端连通域及错误报告","142 实际矩阵异常，3 个更早域异常","GO，工程改善"),
        ("分量感知周期图重构","145 图的精确平移参数族","CONDITIONAL GO，仅有独立几何或锚数据再做 CPU 原型"),
        ("相对平移几何优化","图输入欠约束且无独立真值","暂缓，先定义可辨识的额外信息"),
        ("原生周期图全局检查","43 缺轴，1 环数不足，220 等价视图一致","统一合同和诊断，保留低维／多分量样本"),
        ("EOS 修补","34/34 见证，1,466/1,466 完成轨迹不变","GO，C2 的终止工程改进"),
        ("第二核心算法","没有独立端到端收益对照","未定")])
    report("candidate_algorithm_ranking","P75 候选分流与停止条件",
           r,
           "【由历史数据推断】如果能得到历史可信公共晶格和跨分量位置标签，才在独立样本比较分量式求解、给锚的最小二乘、原生单分量路径和等算力已有方案。若额外信息仍不能识别位置，或增加接口吞吐却没有独立质量或成本优势，停止作为核心算法。",
           "保留 C2 冻结协议的合理结构收益，不用 P74 改写解码比较。")
    report("novelty_boundary","论文创新性边界",
           "【由历史数据推断】关联矩阵核、余类数和分量按块求解是数学工具。本轮可写成一个可复现的接口负结果，具体指出原 SLICES 后端的维度假设、不可辨识的自由度、属性与几何评价边界。预留 EOS 归入第一算法 C2 的工程完善。",
           "成为第二算法需要新的独立机制、成熟对照与可移植收益。仅将 145 个错误更名为“多分量可处理”或者任意摆放分量不满足这个标准。")
    report("second_innovation_decision","第二核心算法尚未确定",
           "**接口修复 GO。带独立几何信息的组件原型 CONDITIONAL GO。由原图唯一恢复完整几何 STOP。**",
           "理由是尺寸问题真实且可修，但只能计算组件内部规范坐标族。公共晶胞与组件间相对坐标需要额外信息。P74 给出了确切机制和受控反例，尚无独立对照收益。")
    report("evidence_boundary","证据等级和结论范围",
          grid(["证据等级","内容"],[
              ("已直接核查","145/44/34 身份、原生返回分支、145 矩阵、142 现场形状、3 负平方根输入"),
              ("数学推导证明","生成森林秩、Smith 余类、A 的零空间、3(k−1) 自由度、EOS 保留规则"),
              ("CPU 合成实验验证","七个原后端夹具、已知 RHS 恢复误差、固定 L 的不唯一性"),
              ("历史数据推断","重构有显式合同改进空间，C2 应保留最小终止补丁支线"),
              ("启发式诊断","未来借助额外几何估计公共布置，仅待验证"),
              ("数据不足，INCONCLUSIVE","145 实际物理可行性、缺 EOS 后缀最终合理性、第二算法独立收益")]),
          "冻结输入与派生反例分开，历史控制是条件成功组。P74 在 compute-1 仅使用 CPU，不更新时间、权重、C2 或历史数据。")
    answers=[
        "是，历史原生图接受 145/145，CPU 原生 checker 亦重新通过 145/145。",
        "142/142 独立恢复形状与原报错完全一致。弧方阵本身满秩。",
        "仅 8/145 图两计数相等。另 137 图的周期提升有可数无限个分量。",
        "是。各商分量内的环电压整数子群决定提升余类数。",
        "弧系统求每边三维分数弧。节点布局由图路径恢复，晶胞度量在后续几何阶段单独处理。",
        "是。单全局根下的节点关联矩阵缺额 k−1。145 张方弧矩阵满秩，旧 RHS 多 k−1 行。",
        "是。分量指示向量张成 A 的零空间。固定整体平移后仍有 3(k−1) 个自由度。",
        "有。物理晶胞度量、内部分量度量和非键合约束还需要额外信息。",
        "3 个先在 GFN-FF 目标内积平方根遇到负值。若单独计算弧系统，也复现相同维度机制。",
        "是。代码预期 n−1 条余循环和一棵从节点 1 到所有顶点的树。",
        "145 个择出的历史连通成功对照均尺寸兼容。两个连通合成返回两阶段，另一个提升指数二的连通图失败。没有总体成功率结论。",
        "314 个分量都可计算内部拓扑规范坐标。155 个达到独立 3D 重心度量，159 个电压秩不足 3。未验证其独立完整物理重构。",
        "输入共用整数图表。8 个图中每个分量均能单独求出度量，但这些度量在任何一图内都没一致。",
        "不能从现有约束唯一确定。",
        "有。同一已知公共晶胞与边关系可对应不同分量间距。完全物理合理性未证。",
        "可以。固定 6 节点的 k=1、2、3 对照及不同指数、低秩的夹具支持。",
        "有。先按组件求解并输出含 τ、L 的族。145 个历史图均没有人为指定合并位置。",
        "缺公共物理晶格、跨组件几何关系及用于选择位置的独立测量、条件或能量信息。",
        "44 个确实违反当前原生 3D checker，43 缺轴，1 环数不足。其周期图仍可在较宽定义下合法。",
        "两层的接受域不同，属于原 C2 的终止合同与完整图合同边界。未发现已测视图中的实现分歧。",
        "可以。44 个在节点全覆盖与同首拒绝分支条件下均提取一边最小反例。",
        "是。34 个已存备选都完整发出 EOS 并通过 Parser 往返和原生图检查。",
        "能避免原有的硬窗口 EOS 槽位缺口。图级见证已经复验，真实采样收益未测。",
        "有 1 条曾可以 EOS 但继续取样。最后一个可采样位置 34 条均禁止 EOS，最后消费后均达到覆盖完整。",
        "在可完成动作上保持原集合，守恒原 EOS 判定。只删除确定会耗尽 EOS 预算的边界动作。",
        "是。属于第一算法的终止工程完善。",
        "142 个有直接历史尺寸异常，另 3 个先发域错误，独立弧系统显示同一潜在接口不兼容。",
        "145 个在现有关联约束下都缺相对位置。该结论与程序问题重叠。",
        "有独立几何或锚数据时可进行有限 CPU 原型。无额外信息时止于参数族和错误分流。",
        "不足。接口级机制可复现，但独立的结构、成本或质量收益仍没有证据。"
    ]
    report("final_decision","P74 裁决与 30 项回答",
           "**已复现 142 个现场尺寸异常，145 个图都存在相对平移不可辨识。修复后端接口和补足 EOS 预算可进入工程验证。第二核心算法仍未确定。**",
           "P75 的分量感知方向只在有独立公共晶胞与跨分量几何信息时考虑 CPU 原型。145 图输出参数族。34 个备选属于图级恢复，所有历史合理结构计数保留。",
           "### 30 项回答","\n\n".join(f"{i}. {x}" for i,x in enumerate(answers,1)),
           "[可追溯报告索引](../README.md)")


def main():
    host()
    hist=read(H/"periodic_graph/disconnected_145.json")
    s=read(H/"statistics/matrix_summary.json")
    c=read(H/"statistics/components_summary.json")
    g=read(H/"graph_validation/receipt.json")
    b=read(H/"eos_replay/receipt.json")
    r=read(H/"graph_validation/44_graphs.json")
    e=read(H/"eos_replay/34_trajectories.json")
    other=read(H/"reconstruction/three_upstream_replay.json")
    control=read(H/"reconstruction/connected_controls.json")
    syn=read(H/"synthetic_tests/results.json")["cases"]
    assert read(H/"reconstruction/native_recheck_145.json")["n"]==145
    hist_reports(hist,other,s,control,r,e)
    reconstruction_reports(hist,s,c,control,syn)
    validators_reports(r,g,b)
    closeout(hist,s,c,g,b)
    csvout("reports/P74_experiment_summary.csv",[
        dict(scope="historical",metric=k,value=v,denominator=n) for k,v,n in [
            ("native_accepted_disconnected",145,145),("matrix_shape_logged",142,145),
            ("upstream_math_domain",3,145),("matrix_shape_independent",145,145),
            ("component_relative_translation_underdetermined",145,145),
            ("countably_infinite_lift",137,145),("connected_control_arc_compatible",145,145),
            ("native_axis_reject",43,44),("native_cycle_reject",1,44),
            ("per_graph_one_edge_minimal_reject",44,44),("valid_eos_witness",34,34),
            ("native_graph_pass_for_eos_witness",34,34),("physical_endpoint_validated_for_eos_witness",0,34),
            ("complete_original_replay_retained",1466,1466)]])
    (H/"README.md").write_text("""# P74 断连周期商图重构接口诊断

**145 个输入都通过原生图检查。142 个历史矩阵尺寸异常完全重现，另外 3 个现场先触发 GFN-FF 目标函数的负平方根。145 个图全部存在分量相对平移不可辨识。**

旧弧矩阵满秩，右端却按单分量预留多余行。数学上固定整体原点后还剩 3(k−1) 个分量平移自由度。145 个图仅保存带参数的组件族。34 个 EOS 后缀全部通过原生图，物理端点未经验证。compute-1 CPU，0 GPU·h，P71 至 P73 原档 SHA 全部核对。

- 表一 [145 图的矩阵与 142/3 对照](reports/P74_142_vs_3_analysis.md)
- 表二 [原后端合成接口对照](reports/P74_synthetic_periodic_graph_tests.md)
- 表三 [44 个原生周期图拒绝](reports/P74_44_graph_rejection_audit.md)
- 表四 [34 个 EOS 回放](reports/P74_34_trajectory_replay.md)
- 表五 [P75 算法准入](reports/P74_candidate_algorithm_ranking.md)

[最终裁决与 30 项回答](reports/P74_final_decision.md) · [组件族](reconstruction/component_coordinate_families.json) · [逐图矩阵索引](connectivity/disconnected_145.csv) · [主报告 CSV](reports/P74_experiment_summary.csv) · [SHA256](SHA256SUMS)
""")

if __name__=="__main__":main()
