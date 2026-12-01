"""Build the complete P75 evidence and decision bundle."""
from collections import Counter
from statistics import mean
import re

from common75 import *

BACK="../../../repositories/SLICES-v4.0.2/src/slices/"
C2="../../P30_constrained_curriculum/src/mask30.py"
P74R="../../P74_disconnected_graph_reconstruction_audit"
P73R="../../P73_c2_failure_mechanism_audit"


def md(name,title,*sections):
    (H/"reports"/f"P75_{name}.md").write_text("# "+title+"\n\n"+"\n\n".join(sections)+"\n")


def grid(cols,rows):
    result=["| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |"]
    result.extend("| "+" | ".join(str(v).replace("|","\\|") for v in row)+" |" for row in rows)
    return "\n".join(result)


def first_reports(h,rows,comp):
    md("historical_evidence_audit","历史证据和输入保护",
        "【已直接核查】P71、P72、P73、P74 的封存清单各为 16,572、105、73、385 项，全量验证通过。原始序列和日志只读。以 P73 逐请求、P74 原图／矩阵与旧 (142+3) 账本为来源。P30/P43/P53/P54/P55/P57 源文件供接口定位。44 与 34 都保持历史身份。",
        "【已直接核查】P73 的 C2 1,500 请求、1,247 合理、1,237 合理唯一，以及配对合理率收益 +49.80 pp、95% CI [+47.36,+52.39] 仍按原口径。10 个重复属于成功。P75 图级与重构接口验证没有回填冻结实验。",
        f"[P73 裁决]({P73R}/reports/P73_final_decision.md) · [P74 裁决]({P74R}/reports/P74_final_decision.md) · [历史 SHA](../logs/historical_integrity.log) · [输入源码身份](../source_audit/identities.json)")
    md("component_reconstruction_architecture","实际旧路径和新接口",
        f"【已直接核查】旧 Parser 读有向周期边并按旧约定归一，`convert_graph` 保留整数像；`Net.simple_cycle_basis` 用生成森林找基环；`get_cocycle_basis` 请求 n−1 条星行并分配同样的目标行。GFN-FF 目标在弧求解之前。旧重构接着做 B⁻¹P、基于节点 1 的路径积分、度量缩放、Stage 2 和力场精修，最后确定现有 CIF 输出。",
        "令 n 为节点数、m 为旧归一边数、k 为商图约束分量数。A 是 m×n 边－点关联矩阵，C 是 (m−n+k)×m 环基，F 是 (n−k)×m 星基。B=[C;F] 为 m×m，旧 P=[CT;0_(n−1)×3] 为 (m+k−1)×3。P75 与封存 P74 的边、A、C、F、B、RHS、节点核逐元素核对；142 项原发生的形状完全重现。",
        f"[接口模块](../src/component_reconstructor.py) · [Parser]({BACK}core.py#L283) · [后端]({BACK}core.py#L1801) · [Net]({BACK}tobascco_net.py#L210) · [评估和 CIF]({BACK}../../../../scripts/evaluate.py#L67)")
    tags=("MATRIX_EXCEPTION","UPSTREAM_OTHER")
    fam=read(H/"parameterized_structures/145_families.json")
    by={t:[x for x in fam if ("F_LEGACY_OBSERVED" in x["classification"])==(t=="UPSTREAM_OTHER")] for t in tags}
    def graph_set(t):
        ids={r["sample_id"] for r in by[t]}
        return [r for r in rows if r["sample_id"] in ids]
    sub=[graph_set(t) for t in tags]
    num=lambda f,j:f"{mean(f(x) for x in sub[j]):.3f}"
    md("componentwise_reconstruction","145 个历史断连图的内部约束",
        grid(["指标","142 现场尺寸异常","3 先发域异常"],[
            ("原生图接受",142,3),
            ("平均商图分量",num(lambda x:len(x["components"]),0),num(lambda x:len(x["components"]),1)),
            ("无限提升数量",sum(r["periodic_lift_components"]=="COUNTABLY_INFINITE" for r in sub[0]),sum(r["periodic_lift_components"]=="COUNTABLY_INFINITE" for r in sub[1])),
            ("平均矩阵分量",num(lambda x:len(x["components"]),0),num(lambda x:len(x["components"]),1)),
            ("固定整体原点的标量秩缺额",num(lambda x:len(x["components"])-1,0),num(lambda x:len(x["components"])-1,1)),
            ("平均相对位移维数",num(lambda x:x["relative_translation_dof_without_external_geometry"],0),num(lambda x:x["relative_translation_dof_without_external_geometry"],1)),
            ("共同物理晶胞可辨识",0,0),("全部内部物理几何可辨识",0,0),("完整几何唯一",0,0)]),
        f"【已直接核查】{sum(x['groups'] for x in comp)} 个分量都得到本地节点映射、内部秩、指示核和根规范下的分数坐标参考。后者来自重心规范。没有把参考位置作为历史量测。137 个图无限提升有可数无限分量，7 个恰有 2，1 个恰有 3。",
        "[全量组件](../component_geometry/145_internal_components.json) · [原始图和矩阵索引](../graph_components/145_graphs.json) · [SVD/核](../nullspace/145_spectra.json)")
    md("shared_lattice_identifiability","共同晶胞的整数约束与物理可辨识性",
        "【数学推导证明】对每个商图分量构造生成森林和环电压，令 H_i 由这些电压整数生成。其提升分量由 Z³/H_i 计数。全图查 H=ΣH_i，保留 Smith 不变量与 Hermite 整数基。它说明共同的整数图表和周期方向，物理度量仍是未知的正向非奇异晶胞。",
        "给定边的笛卡尔位移 b 时，环闭式 (C T)L=C b；若观测提供三个独立方向的充分约束，可解共同 L。合成补秩例的两分量秩为 1、2，联合为 3，且共同晶胞回收通过。145 个历史图均联合秩 3，但没有可归属的 b、L 或跨分量锚，因此不能从秩推出物理晶胞。",
        "换整数基 U 时，行向量约定下 L′=UL，T′=TU⁻¹，f′=fU⁻¹。笛卡尔位移不变，Smith 指标与提升数量保持。受控双分量例也验证了一个独立的跨组笛卡尔位移向量可在已知内部弧的条件下使系统唯一。",
        "[历史电压子群及整数基](../graph_components/145_graphs.json) · [合成共同晶胞](../synthetic_tests/geometry.json) · [整数换基与跨组向量](../synthetic_tests/chart_and_cross_vector.json)")
    md("parameterized_structure_family","分量参数化重构结果",
        "【数学推导证明】有量测时用 Bobs X=Y，Bobs 堆叠原始边槽对应的关联行和电压、已知晶胞行、可用节点锚或相对位移约束。X=[R;L]，三列笛卡尔分量。解为 X₀+NΘ。N 是实际观测矩阵的核，残差和阈值同时保存。无绝对锚时固定一个整体原点。",
        "145 条历史只有拓扑。固定一整体原点后的一般线性未知量包括 3(n−k) 个分量内部坐标、3(k−1) 个分量相对平移、9 个晶胞条目。只在给定 L 与内部形状且无跨分量信息时，剩余空间恰为 3(k−1)。共同晶胞非退化的开域另行标识。独立分量坐标可输出规范参考，但无权实例化最终晶体。",
        grid(["图","k","内部几何已知","共同晶胞","相对位移参数","结果"],[
              (r["sample_id"],len(r["components"]),"只有规范参考","未知",r["relative_translation_dof_without_external_geometry"],"PARAMETERIZED") for r in rows[:3]]),
        "[145 个结构族与身份](../parameterized_structures/145_families.json) · [筛选 CSV](../parameterized_structures/145_summary.csv)")
    md("reconstruction_interface_implementation","隔离实现与分派",
        "【已直接核查】ComponentAwareReconstructor 以原 SLICES、图节点顺序和原始边槽为身份，原生图门保留。重构运算的归一边与原始图实例并存，另保留自环、重边和边电压。连通旧路线经显式后端回调收到原始文本和种子，返回原字段；多分量或提供间接几何量测时走新约束接口。",
        "明确返回六类状态。欠约束有完整表示时返回参数族；无足够信息或旧路线只有中间结果时返回 UNDERDETERMINED。输出唯一 CIF 仅限观测给足自由度并经一致性/晶胞门，或连通旧后端返回原来已经定义的单一端点。旧端点的单一表示不构成物理唯一性证明。",
        grid(["输入","旧后端","P75","无额外真实观测时的状态"],[
             ("单分量连通","原路径","回调传递原结果","旧端点或 UNDERDETERMINED"),
             ("双分量","尺寸不兼容","组件内规范与平移参数","PARAMETERIZED_RECONSTRUCTION"),
             ("三分量","尺寸不兼容","组件内规范与平移参数","PARAMETERIZED_RECONSTRUCTION"),
             ("多分量特殊电压","混合秩输入仍会触发维度或上游异常","全图／分量整数秩分别检查","PARAMETERIZED_RECONSTRUCTION"),
             ("145 个历史断连图","142 维度与 3 个上游域异常","145 个保留全部原图的参数族","PARAMETERIZED_RECONSTRUCTION")]),
        "[接口实现](../src/component_reconstructor.py) · [失败状态](P75_failure_state_contract.md)")


def geometry_reports(syn,h):
    md("geometric_identifiability","可辨识性按观测分解",
        "【数学推导证明】只将未知坐标作共同或分量整体平移时，图内 AR+TL 不变。所有 145 个历史图具备这三维分量平移子空间，另缺晶胞和内部物理形状。A/B/E 类均无证据。142 个属于 C 与 D；3 个同时具有先发数值 F。F 不撤销其输入信息边界。",
        "联合秩是整数周期标签的性质。笛卡尔观测矩阵的秩、零空间投影和残差用于分别判定晶胞、分量内部和相对原点。程序矩阵方阵满秩本身不证明物理逆问题可辨识。",
        "[合成证书](../synthetic_tests/geometry.json) · [分类逐例](../parameterized_structures/145_summary.csv)")
    md("information_source_audit","145 图可用信息和数据缺口",
        grid(["量","状态","实测范围"],[
            ("原 SLICES、元素、节点、边、整数电压","直接获得","145/145"),
            ("CIF、物理晶胞、坐标","缺失对应的原始成功端点","0/145"),
            ("组件内部真实几何","未观察，仅可推断规范解","独立真值 0/145"),
            ("跨分量距离、方向、坐标锚","缺失","0/145"),
            ("元素半径","已存在经验参数","能产生拒绝或距离下界"),
            ("非键合模型和优化目标","代码可定位","提供建模先验，历史真实目标未知"),
            ("历史请求条件","已存在","形成能／带隙和晶系不提供几何锚")]),
        "【已直接核查】封存的失败表、CIF 索引和原日志没有 145 个病例的已验证对应几何。未将相似对照结构或目标数据集的 CIF 交给失败例。原子排斥或外部能量只作为未来可观测信息候选。")
    rows=[]
    prev={x["fixture"]["name"]:x for x in read(P74/"synthetic_tests/results.json")["cases"]}
    for fix in syn:
        v=fix["results"]
        r=v[0]
        old=prev.get(fix["id"])
        rows.append((fix["id"],r["status"],
            old["original_call"]["stage_count"] if old else "不适用",
            v[1]["family"]["cartesian_free_dim"] if len(v)>1 else "—",
            f"{v[2]['truth_roundtrip_rmsd_A']:.2e}" if len(v)>1 else "—"))
    md("synthetic_geometry_validation","受控坐标与唯一性校验",
        "【已直接核查】使用既存及 CPU 合成夹具，保留真坐标、真晶胞、原边和组件映射。对每个接受图分别检验无观测、边笛卡尔位移、边加每组件锚、边加晶胞、部分边位移。已知真值必须落在实际零空间族，给足锚后 CIF 做周期坐标往返。对同一图的平移／晶胞改变，图输入产生相同参数族身份，补齐独立量测后输出不同 CIF。",
        grid(["图","仅图状态","原小夹具阶段数","边向量下剩余维数","带锚 CIF 真值 RMSD Å"],rows),
        "受控结论不外推到 145 个缺少这些输入的真实历史图。连通提升指数 2 的原生拒绝在新接口被保留。互相冲突的晶胞观测产生 INCONSISTENT_CONSTRAINTS。",
        "[真值与全部输出](../synthetic_tests/geometry.json)")
    md("relative_translation_constraints","额外约束能确定什么",
        grid(["信息","能约束的量","唯一性边界"],[
            ("精确 L","为组件赋共用度量","不约束跨分量平移"),
            ("单个跨分量距离","约束一个标量","一般只缩小可行域"),
            ("同一周期像的完整三维位移向量","约束一对分量的 3 个平移参数","向量连接图覆盖所有组且内部模型已知时可定"),
            ("散布在分量各处的绝对原子锚","给出位置关系","知道对应节点、周期像和内部形状是前提"),
            ("分子内部几何","固定形状，可减少内部自由度","保留各分量的位置和可能的朝向自由度"),
            ("硬核排斥、非键合势或外部能量","排除碰撞、定义相对偏好","可行域或多个局部极值，需额外假设和验证"),
            ("空间群标签与其他先验","限制可考虑的对称位置","通常缺少轨道/节点对应及连续参数")]),
        "【数学推导证明】形状先验或能量最优需要先固定量测域和周期规范。三维向量附加的硬约束可直接用秩测试。单一标量距离和排斥一般无法使 3(k−1) 消失。")


def eos_reports(e,all34):
    same=sha(H/"eos_patch/P75C_eos_reserve_patch/eos_reserve.py")==sha(P74/"eos_replay/P74C_eos_reserve_patch/eos_reserve.py")
    assert same
    md("EOS_contract_audit","EOS 与内容预算合同",
        "【已直接核查】BOS 后最多采样 415 个 Token，EOS 消耗一个位置。旧 C2 内容截止规则没有为 EOS 扣位。合法 EOS 仍需完成边事件且覆盖所有声明节点。补丁不能覆盖或替换这两个条件。",
        "P74 保存的 34 个原失败均消耗最后一格。P75 按原 Token 重放，实际 EOS 失败原始记录保留。34 个替代后缀按原保存证书使用，未采样新文本。",
        f"[旧 Mask]({C2}#L22) · [P74 发现]({P74R}/reports/P74_EOS_budget_audit.md)")
    md("EOS_patch_implementation","独立 C2 终止分支",
        "【已直接核查】P75C 的包装器逐字节继承封存的 P74 版本，使用原掩码在 r−1 下的集合。r≥1 时保留原 EOS 允许性。所有仍能终止的动作不删除。唯一收缩是会耗尽预留 EOS 的边界动作。r=1 时只有已经满足原终止条件才允许 EOS。",
        "没有改正式 C2 或改变 Parser、权重、周期图规则。此补丁归入 C2 第一算法的工程维护。",
        "[补丁源码](../eos_patch/P75C_eos_reserve_patch/eos_reserve.py)")
    statuses=e["statuses"]
    trace=Counter(r["reconstruction"].get("legacy",{}).get("stage") for r in all34)
    first=H/"statistics/eos_before_timeout_class_fix.json"
    comparison=""
    if first.is_file():
        q=read(first)
        comparison=(f"第一次串行探查完成 {q['legacy_standard']} 个标准坐标，{q['legacy_roundtrip']} 个标准 CIF 往返。"
            "复核用明确传播的 8 秒时限，避免旧 GFN-FF 将时限异常吞掉并返回 None。"
            "两次记录并列保留。中间阶段完成数量受探查时限和共享 CPU 影响。"
            " [第一次全部 34 结果](../eos_patch/replay_34_before_timeout_class_fix.json)")
    md("EOS_34_trajectory_results","34 条冻结后缀的分级结果",
        grid(["指标","数量"],[
            ("历史缺 EOS",34),("EOS 合同、Parser、C2 Replay、原生图分别通过","34 / 34 / 34 / 34"),
            ("多分量参数族",statuses.get("PARAMETERIZED_RECONSTRUCTION",0)),
            ("旧连通路线完成标准坐标",e["legacy_standard"]),
            ("标准坐标内存 CIF 往返",e["legacy_roundtrip"]),
            ("标准 CIF 通过原冻结 Matcher",e["legacy_frozen_matcher_roundtrip"]),
            ("连通旧接口计算超时",trace["STAGE1_DEADLINE"]),
            ("连通旧接口其他失败",trace["LEGACY_STANDARD"]),
            ("最终唯一 CIF 已验证",e["cif_unique"]),
            ("最终合理结构已验证",e["reasonable_verified"]),
            ("图级未恢复",0)]),
        "【已直接核查】全部 34 条执行新重构接口。多分量结果保存完整仿射参数族。连通路线直接调用原 `to_structures`，在标准坐标后、Stage 2 和 MLIP 前退出。中间结构在内存做 CIF 往返并保存哈希，分母保持 34。未走正式三阶段历史合理性路径，0 表示本轮无人验证为终态，不代表后续优化必败。",
        comparison,
        "[逐案 EOS/Parser/接口账本](../eos_patch/replay_34.json) · [CSV](../regression/eos_34.csv)")
    md("EOS_1466_regression","1,466 条已完成轨迹回归",
        f"【已直接核查】{e['retained']:,}/1,466 条逐位重放了全部历史 Token（含首 EOS 后的补齐）。首 EOS、原合法结束、C2 与 Parser 身份均无变化。原生检查回放接受 {e['native_retained_positive']:,}、拒绝 {e['native_retained_negative']:,}，44 条拒绝保持。原 CPU 看门狗仅没有存下真实阶段，现用相同文本重跑原生检查接受，两版本图义无差。",
        "[完整 Token 和 SHA](../eos_patch/archive_1466.json) · [逐轨迹 CSV](../regression/eos_1466.csv)")


def gfn_reports(g):
    md("GFNFF_source_audit","GFN-FF 原始路径和错误写入",
        f"【已直接核查】`get_nbf_blist` 从归一商图生成 GFN-FF 分子邻居表和原弧槽。旧 `get_inner_p_target` 在 1173 行写长度平方。角记录的两个有方向 GFN-FF 端点对单独映射到旧弧槽，1201 行沿这两个槽写入角内积。",
        "三个历史报错都找到早于报错的写入者。角记录三个超胞节点编号相同，两个端点对因此落到同一弧槽。三个槽都是零电压自环，几何位移严格为零，而旧 GFN-FF 径向目标要求正长度。旧代码把带符号的角内积写进该槽的径向对角线，值变负。随后的角组合读取该对角元素并开方，抛出 ValueError。错误由原函数打印并返回 None，外层重构解包失败，尚未进入弧乘法。",
        f"[NBF 构建]({BACK}core.py#L933) · [径向和角项]({BACK}core.py#L1155) · [冻结调用]({BACK}core.py#L1816) · [本轮追踪](../gfnff_patch/summary.json)")
    md("GFNFF_mathematical_domain","径向平方和角内积的定义域",
        "【数学推导证明】Gram 对角是 ||u_i||²，恒非负。不同槽的带符号角内积可为负；当角两端投影为同一槽，兼容值必须等于该槽原平方长度，含端点反向符号。角观测与同边不变量冲突时，原观测无法在现有目标空间准确表示。",
        "补丁分离并保留径向源值，在不同槽计算角项。若同槽值与原平方长度一致，保留兼容冗余；否则记录冲突并拒绝整个完整目标。附带矩阵只用于诊断投影。没有绝对值或无条件 clamp。独立的数值开方函数只在调用方有可说明的上游绝对误差界时允许修正边界。",
        "[补丁接口与约束代码](../gfnff_patch/guarded_targets.py)")
    rows=[]
    for r in g["historical"]:
        c=r["alias_writer"]
        rows.append((r["id"],c["slot"][0],r["physical_quotient_edge"],f"{c['radial']:.5f}",f"{min(r['original_FP64']['failure']['sqrt_inputs']):.9f}",
             f"{min(r['original_FP32']['failure']['sqrt_inputs']):.9f}",
             f"{r['observed_precision_matrix_max_abs']:.2e}",f"{r['diagonal_nonzero_condition']:.3f}"))
    md("GFNFF_numerical_analysis","三个历史异常的精度诊断",
        grid(["Sample","被写槽","原图端点和电压","原径向 Å²","FP64 报错值 Å²","FP32 模拟 Å²","FP32/64 目标组件最大差","非零径向条件数"],rows),
        "【已直接核查】原 Python/NumPy FP64 量和旧函数 Trace 保留，FP32 为同一公式的逐操作模拟，没有改原代码精度。负值量级约 0.57–1.35 Å²，FP32 与 FP64 同槽触发；与目标矩阵差相比远超可解释舍入。根因是将交叉角内积写入模长平方位置。",
        "对有效正径向 a，sqrt 的绝对导数为 1/(2√a)，逐例记录。舍入边界单测取已知精确非负量和两个浮点圆整源的保守 ε(|a|+|b|) 界。三个历史异常从未走负值容差路径。条件数仅为观测到的非零对角范围比；未将部分目标矩阵当作完整物理 Gram 矩阵。",
        "[原 NBF、FP64/FP32 数组与事件](../gfnff_patch/summary.json) · [目标数组 SVD 与非零谱条件数](../gfnff_patch/actual_target_spectra.json)")
    md("GFNFF_patch_validation","GFN-FF 补丁和边界测试",
        grid(["测试","旧版本","P75 隔离补丁"],[
            ("3 个真实例","sqrt ValueError，随后 None 解包","3 次结构化 INCONSISTENT_CONSTRAINTS，无原域异常"),
            ("5 个正常 GFN-FF 对照","保持原结果","矩阵、索引、权重 5/5 逐值一致"),
            ("正值、零、近零正值","合法","一致"),
            ("微小负数有证书","旧式抛域异常","受证据上界限制的边界归零"),
            ("微小负数无证书／明显负值","旧式抛域异常","显式拒绝"),
            ("非有限／维度异常","一般异常或静默吞错","显式拒绝")]),
        "【已直接核查】数值守卫通过。本轮没有恢复三个冲突观测所需的可区分周期弧身份，也没有把投影矩阵当成可用的完整力场输入。生产接入和三维几何恢复仍未放行。",
        "[补丁原型](../gfnff_patch/guarded_targets.py) · [回归数据](../regression/gfnff.csv)")


def final_reports(h,e,g,s,fields):
    live=s["live_control"]["original_standard"]
    md("unified_regression","统一逐案回归",
        grid(["组","实测","证据"],[
            ("145 断连历史图（142+3）","矩阵逐元素一致，145 参数族","新旧矩阵、节点核、零空间、原日志"),
            ("44 原生图拒绝","44/44 原首分支重现，原型 UNSUPPORTED_INPUT","新旧 checker"),
            ("34 EOS 后缀","34/34 图级通过，逐个进接口","标准结构、参数化、超时/失败分别保存"),
            ("1,466 完成轨迹","1,466/1,466 逐位一致","Token、首 EOS、原生判定"),
            ("145 连通历史端点","145/145 旧存档 CIF 与端点字段回放","生产结果原字段逐位／字节传递"),
            ("实时连通接口","2 合成 + 1 历史短控制走旧标准路径","直接与包装返回逐项相同"),
            ("已知几何","11 个合成夹具与 3 项状态边界","无锚多解、给锚唯一、矛盾、域外、数值失败"),
            ("GFN-FF","3 原异常、5 正常真实调用和 8 项数值单测","原 FP、类型和索引")]),
        "【已直接核查】逐案 CSV 保存原输入摘要、实现身份、状态、错误、时间和结果摘要。相同历史请求跨表时按同一身份处理。样本不是同质性能评估。",
        "[回归数据目录索引](../regression/index.json)")
    md("backward_compatibility","连通旧接口与历史证据的兼容性",
        f"【已直接核查】原生图门保留，合法集合在原 EOS 谓词和非预算结构条件上保持。145 个历史合理端点的原 CIF 内容和原字段均完整穿透包装器。额外实测两合成和历史 `{s['live_control']['sample']}` 的直接旧标准坐标与包装调用相同，实测到标准阶段 {live['stage1']}。",
        "历史三阶段端点为源回放，不是重新执行 145 次精修。样本按已有端点选取，兼容结论限于执行范围。未改任何历史合理性标准或 StructureMatcher 阈值。",
        "[旧端点 SHA](../regression/legacy_archive_145.json) · [实时控制结果](../statistics/regression.json)")
    md("failure_state_contract","六类状态及证据",
        grid(["状态","含义","本轮测试"],[
            ("UNIQUE_RECONSTRUCTION","给定充分硬观测的唯一坐标，或旧回调单一结果","带组件锚合成／历史透传"),
            ("PARAMETERIZED_RECONSTRUCTION","可表示的欠约束仿射族，无唯一 CIF","145 多分量历史"),
            ("UNDERDETERMINED","图或标准中间端点不能证明完整几何","图-only 连通／EOS 标准阶段"),
            ("INCONSISTENT_CONSTRAINTS","观测残差或固定晶胞域冲突","矛盾晶胞，另 GFN-FF 同槽冲突"),
            ("NUMERICAL_FAILURE","求解失败或旧数值接口错误，超时另记","输入允许的故障注入和旧接口"),
            ("UNSUPPORTED_INPUT","原生图拒绝或形状、类型超合同","44 原生拒绝／非法对象")]),
        "【已直接核查】合成坐标仅从已知显式观测求解。所有失败分支的输出都没有假造 CIF。可辨识性与实验合理性为两种独立判定。")
    md("related_work","成熟算法和对照边界",
        "来源核对日 2026-11-27。以下为第一方实现、原论文或作者维护文档。",
        "SLI2Cry 的原论文采用重心初值、GFN-FF 几何目标和势模型精修。它自身引入几何先验，可作为同输入比较的主要系统基线。论文采用的精修器与本地冻结版本不同。 [论文](https://www.nature.com/articles/s41467-023-42870-7) · [作者代码](https://github.com/xiaohang007/SLICES)",
        "Systre 把周期网的重心放置用于拓扑归一及对称，适合核对环和拓扑，并可对照规范化组件嵌入。拓扑放置没有补上独立分量的实验几何。 [GAvrog 官方实现与发行](https://github.com/odf/gavrog/releases) · [原理和应用](https://journals.iucr.org/a/issues/2009/02/00/sh5079/)",
        "PyXtal 使用空间群、Wyckoff 位点、化学计量与距离下界构造候选。分子包装需要已知分子对象、体积或晶胞以及允许的对称条件。它只适用于明确能获得这些输入的子集。 [算法文档](https://pyxtal.readthedocs.io/en/latest/Algorithm.html) · [实现](https://github.com/MaterSim/PyXtal)",
        "GAtor 和 Genarris 代表刚性片段或分子晶体在外部目标下的全局搜索，前者的原论文包含 DFT 优化和重排名。若未来取得分量结构及可信能量，有针对性的等算力候选比较才公平，不能把真实测试几何给任一算法当作输入。 [GAtor 原文](https://arxiv.org/abs/1802.08602) · [作者实现入口](https://www.noamarom.com/software/gator/) · [Genarris 原文](https://arxiv.org/abs/1803.02145)",
        "【由研究设计推断】最直接成熟对照是相同硬观测下的锚定最小二乘，耗时与几何误差都可比。P75 此解本身即该基线。成熟包装搜索的输入当前未齐全，本轮只核对合同和源码。")
    md("algorithm_novelty_boundary","工程改进和算法研究边界",
        "【由历史数据推断】修 RHS、把图拆为组件、确切地输出自由度、错误分类、预留 EOS、保护 GFN-FF 对角槽，均可改善 C2 所在系统的可审计性和正确性。它们没有建立独立的结构预测收益。",
        "仅在独立几何先验可得时，才可能研究带不确定约束的共同晶胞与多解搜索。公平对照至少含同约束线性求解、原 SLI2Cry 和适用时的成熟堆积算法。验证使用冻结独立晶体的锚之外几何与定量误差，分别检查成本和结果外推。")
    md("second_innovation_decision","第二核心算法裁决",
        "**多分量参数接口 CONDITIONAL GO。EOS 工程补丁 GO。GFN-FF 域保护 GO，三例完整几何仍待解决。P76 纯图几何算法 STOP。**",
        "145 个图不存在已验证的物理共同晶胞或跨分量真值。接口可正确保存族和判定条件，无法从当前图恢复唯一合并晶体。没有独立算法对照收益。第一算法 C2 原固定请求收益保持，第二核心算法继续未定。")
    par=e["statuses"].get("PARAMETERIZED_RECONSTRUCTION",0)
    stage=e["legacy_standard"]
    intermediate=e["legacy_roundtrip"]
    answers=[
        "是，142/142 的现场弧矩阵与 RHS 形状独立复现，另 3 图具有同一潜在尺寸缺口。",
        "弧方阵 m×m，旧右端 (m+k−1)×3，匹配星基的 RHS 是 m×3。",
        "旧 get_cocycle_basis 预设 n−1 条星行，坐标回收从一个节点 1 出发。",
        "145 图的有限商图断连。137 图的无限提升有可数无限分量，7 图有 2，1 图有 3。",
        "314 个分量都可计算内部规范坐标。没有对应的历史真实内部几何。",
        "整数标签共享坐标图表。物理共用晶胞需要量测，合成补秩例通过。",
        "子群给整数指标和方向。只有结合充分的笛卡尔位移等观测才能确定 L。",
        "历史队列仍不可辨识。",
        "145 图都有 3(k−1) 个相对平移方向。此数不是总自由度。",
        "有。物理晶胞和内部形状也未观测，实际维数按约束矩阵计算。",
        "可以，仿射族保留核、平移和未观测的内部／晶胞自由度，另有非退化晶胞的开域。",
        "保留原边槽、多重边、自环、节点、标签与 Parser 判定。归一边只在计算域。",
        "11 个已知几何合成夹具验证充分／部分约束和同图多解。",
        "可以。参数族和未知状态均没有唯一 CIF。",
        "145 例中没有已验证的共同物理晶胞和跨分量位置量测。",
        "独立的跨分量向量、足够锚或显式物理约束，另需内部形状、共同晶胞和周期像身份。",
        "现阶段属于正确性与接口工程。",
        "有条件研究外部约束下的多解估计，但现有数据还没满足独立基线和收益门。",
        "是，34/34 通过了原 EOS、Parser 往返、C2 回放和原生图检查。",
        "是，1,466/1,466 含 EOS 后位置逐位相同。",
        "结构规则没有变化。只收缩耗尽终止预算的旧动作。",
        f"标准坐标 {stage} 个，内存 CIF 往返 {intermediate} 个，参数族 {par} 个。最终唯一 CIF 已验证 0。",
        "最终合理结构已验证 0。未执行昂贵 Stage 2 和力场终态。",
        "零电压自环使角项两端映射同一槽，带符号角内积覆盖原正的平方键长。正径向目标也与零弧位移冲突。",
        "公式索引投影错误。FP32 和 FP64 在同槽出现同数量级负值。",
        "5 个正常原后端对照矩阵、索引和权重逐值一致。三例冲突明确拒绝。",
        "145 原存档内容和字段透传，实时旧标准入口三例符合。未对 145 个重跑终态精修。",
        "对唯一几何需要独立几何或物理信息，且须验证假设。",
        "当前停止 P76 纯图几何方向。先取得独立约束和公平基线再考虑。",
        "不足。第二核心算法未确定。"
    ]
    md("final_decision","P75 裁决与 30 项回答",
        "**C2 终止补丁通过，多分量接口交付参数族，GFN-FF 域保护通过。第二核心算法维持未定。**",
        "P75 使用 compute-1 CPU，0 GPU·h。实际矩阵、合成几何、冻结 EOS 与历史 GFN-FF 原始证据均已保存。",
        "### 30 项回答", "\n\n".join(f"{i}. {a}" for i,a in enumerate(answers,1)),
        "[报告与五张表](../README.md)")


def main():
    host()
    h=read(H/"statistics/history.json")
    rows=read(H/"graph_components/145_graphs.json")
    c=read(H/"component_geometry/145_internal_components.json")
    s=read(H/"statistics/regression.json")
    syn=read(H/"synthetic_tests/geometry.json")["fixtures"]
    e=read(H/"statistics/eos.json")
    a=read(H/"eos_patch/replay_34.json")
    g=read(H/"gfnff_patch/summary.json")
    first_reports(h,rows,c)
    geometry_reports(syn,h)
    eos_reports(e,a)
    gfn_reports(g)
    final_reports(h,e,g,s,None)
    csvout("reports/P75_experiment_summary.csv",[
        dict(scope=scope,metric=k,count=v,denominator=n) for scope,k,v,n in [
          ("disconnected","parametric_families",145,145),("disconnected","reshaped_matrix_cases",142,142),
          ("disconnected","physical_cell_identifiable",0,145),("disconnected","physical_geometry_unique",0,145),
          ("EOS","retained",e["retained"],1466),("EOS","native_pass",e["native"],34),
          ("EOS","parameterized",e["statuses"].get("PARAMETERIZED_RECONSTRUCTION",0),34),
          ("EOS","old_standard_reached",e["legacy_standard"],34),
          ("EOS","diagnostic_cif_roundtrip",e["legacy_roundtrip"],34),
          ("EOS","unique_final_verified",e["cif_unique"],34),
          ("EOS","reasonable_final_verified",e["reasonable_verified"],34),
          ("GFN-FF","explicit_conflicts_replacing_domain_error",3,3),("GFN-FF","normal_output_identical",5,5),
          ("regression","connected_archive_identity",s["old_connected_controls"],145),("regression","native_rejects_retained",44,44)]])
    (H/"README.md").write_text(f"""# P75 多分量重构与几何可辨识性

**145 个历史断连图均进入参数族。142 个现场维度异常独立复现。合成图证明充分外部观测可以给出唯一解，历史图没有这样的观测。**

34 个 EOS 后缀全部通过图级验证并接入重构。{e['statuses'].get('PARAMETERIZED_RECONSTRUCTION',0)} 个返回参数族，{e['legacy_standard']} 个抵达原标准坐标，{e['legacy_roundtrip']} 个标准 CIF 往返，最终唯一／合理晶体已验证 0。1,466 个历史完成序列逐位保持。

GFN-FF 三个案例的角项覆盖原平方键长，守卫改为显式拒绝同槽冲突。五个正常对照的矩阵、索引和权重一致。第二核心算法未定。

仅 compute-1 CPU，0 GPU·h。P71–P74 原输入 SHA 全量核对。

- 表一 [145 图矩阵与几何边界](reports/P75_componentwise_reconstruction.md)
- 表二 [原接口与受控几何比较](reports/P75_synthetic_geometry_validation.md)
- 表三 [参数化结构族](reports/P75_parameterized_structure_family.md)
- 表四 [34 条 EOS 分级结果](reports/P75_EOS_34_trajectory_results.md)
- 表五 [GFN-FF 结果](reports/P75_GFNFF_patch_validation.md)

[最终裁决与 30 项回答](reports/P75_final_decision.md) · [原型](src/component_reconstructor.py) · [完整回归索引](regression/index.json) · [主结果 CSV](reports/P75_experiment_summary.csv) · [SHA256](SHA256SUMS)
""")


if __name__=="__main__":main()
