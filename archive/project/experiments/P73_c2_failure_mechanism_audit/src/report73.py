"""Build the requested report set from reproducible structured receipts."""
from collections import Counter
from common73 import *

AUDIT = read(H/"failure_funnel/receipt.json")
STAT = read(H/"statistics/results.json")
TEST = read(H/"feasibility_verifier/results.json")
RUNTIME = read(H/"feasibility_verifier/runtime_and_backend.json")
FAILS = read(H/"feasibility_verifier/per_failed_request.json")
DATA = read(H/"failure_funnel/request_records.json")
PAIRS = csv_read(H/"paired_analysis/pairs.csv")
D1 = [r for r in FAILS if r["diagnostic"]=="D1_C2_LENGTH_TO_EOS"]
NATIVE = [r for r in FAILS if r["diagnostic"]=="D2_NATIVE_ALTERNATIVE_WITNESS"]
C2 = [r for r in DATA if r["arm"]=="C2"]
P71_STATE = "../../P71_composition_topology_geometry_diagnosis"
P72_STATE = "../../P72_fixed_budget_topology_coverage"
C2_SRC = "../../P30_constrained_curriculum/src/mask30.py"
STATE_SRC = "../../../p15_20261122/src/constraints.py"
NATIVE_SRC = "../../../repositories/SLICES-v4.0.2/src/slices/core.py"
BACKEND_SRC = "../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py"
EVAL_SRC = "../../../scripts/evaluate.py"
P55_REF = "../../P55_constraint_triggered_mtp/reports/P55_decision.md"
P57_REF = "../../P57_grammar_addressed_ssm_memory/reports/P57A_c2_branch_rollback.md"
P43_REF = "../../P43_structured_sequence_research/reports/P43_event_representation_audit.md"
OLD_RAPG = "../../../../experiments/20261121_compute-1_pgcd_p5/reports/P5_GO_STOP_Decision.md"

STAGE = {"S0":"输入异常","S1":"生成未终止","S2":"Token语法失败","S3":"C2非法动作",
         "S4":"解析或原生图拒绝","S5":"重构异常/看门狗","S6":"精修无端点",
         "S7":"端点合理性拒绝","PASS":"合理结构","UNIQUE":"合理唯一结构","DUPLICATE":"重复合理端点"}


def table(cols, items):
    lines = ["| " + " | ".join(cols) + " |","| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in items:
        lines.append("| "+" | ".join(str(v).replace("|","\\|") if v is not None else "—" for v in row)+" |")
    return "\n".join(lines)


def report(name, heading, *parts):
    (H/"reports"/f"P73_{name}.md").write_text("# "+heading+"\n\n"+"\n\n".join(parts)+"\n")


def pct(x):
    return f"{x*100:.2f}%"


def bound(x, y):
    return f"[{100*x:.2f}, {100*y:.2f}]%"


def interval(name):
    q=STAT["bootstrap"][name]
    return bound(q["low"],q["high"])


def run_audit():
    report("historical_data_audit","P71/P72 历史原件核对",
        "【已直接核查】P71 原始 SHA 清单 16,572 项和 P72 清单 105 项通过。P71 自然 roster 135 批、两臂原始生成 JSON 270 份和终端 JSON 3,000 份逐请求比对 P72 gzip 副本。1,752 个原有 CIF 全数复算 SHA 并在 CPU 重新读入，0 读失败。没有重构或精修。",
        table(["核查项","C0","C2"], [
            ("请求",1500,1500),("原档完整端点",502,1250),("合理",500,1247),("合理唯一",492,1237),
            ("合理重复",8,10),("历史重构异常",3,160),("精修未返回端点",0,11),("CPU看门狗",1,1),
            ("整条记录缺失",0,0)]),
        "历史 SYNTAX_FAIL 为 C0 99、C2 34，其中 15／34 是无 EOS 引起的空读出。拆分后，主要 Token 语法错误为 84／0。S5 的 4／161 另含各 1 个 CPU 看门狗。旧历史计数与归因分母一致。",
        f"[P71 原收据]({P71_STATE}/reconstruction/receipt.json) · [P72 历史核查]({P72_STATE}/reports/P72_historical_data_audit.md) · [请求索引](../failure_funnel/request_records.json)")

    report("request_traceability","请求和端点的可追溯性",
        "【已直接核查】所有 1,500 个 Request ID 两臂各出现一次。批 RNG 由组共享，135 个组分别持有一个种子。配对两臂的条件顺序、晶系、训练种子、批种子及权重一致，自然轨道前缀为空。四类结局全部进入分母。",
        "目标条件按冻结代码写入浮点向量并按固定晶系 one-hot 编码。全部目标值处在对应晶系训练集逐属性最小值和最大值内。该检查未验证联合分布覆盖。C2 Replay 保存 Token 序号、已有有向边记录、路由、已覆盖节点、合法集合及 EOS。失败日志索引与来源路径均可回查。",
        f"[条件入口]({STATE_SRC.replace('constraints.py','infer.py')}#L58) · [训练标签范围](../source_audit/training_label_ranges.json) · [原始 Token](../manifests/C0_C2_original_generation.jsonl.gz) · [原始状态](../manifests/C0_C2_original_outcomes.jsonl.gz) · [CIF 索引](../manifests/CIF_index.json) · [逐请求归因](P73_per_request_failure_attribution.csv)")

    k = STAT["counts"]
    report("C0_C2_paired_comparison","配对产出总表",
        table(["C0","C2","配对数","主要首停依据"],[
            ("合理","合理",k["BOTH_OK"],"两臂均通过"),
            ("合理","未通过",k["C0_ONLY"],"重构维度异常 1，精修塌缩 1"),
            ("未通过","合理",k["C2_ONLY"],"C0 S4 682，S2 58，S1 8，S7 1"),
            ("未通过","未通过",k["BOTH_FAILED"],"逐阶段组合见交叉表")]),
        "【由历史数据推断】合理率 C0 33.33%，C2 83.13%，差 +49.80 个百分点。组配对区间见统计报告。净合理端点增加 747，净 E3 代表增加 745。",
        "[逐对数据](../paired_analysis/pairs.csv) · [分阶段交叉表](../paired_analysis/stage_cross_table.csv) · [统计](P73_statistical_analysis.md)")


def funnel():
    c2stage=[x for x in STAT["stages"] if x["arm"]=="C2" and x["metric"]!="DUPLICATE"]
    stages = table(["阶段","请求数","占 1,500","首次失败数","Wilson 95%"], [
        [STAGE[x["metric"]],x["count"],pct(x["fraction"]),x["first_failure_count"],
         bound(x["wilson_lo"],x["wilson_hi"])] for x in c2stage])
    report("failure_funnel","C2 完整首停漏斗",
        "【已直接核查】C2 的 253 个未通过端点全部可追溯。首停互斥，合理结构、唯一结构是输出指标。S4 的 44 条是原生图检查拒绝，Parser 本身成功。S5 包含 160 次历史重构异常和 1 次看门狗。",
        stages,
        "S6 的 11 条历史日志均出现单原子体积塌缩且仅返回两阶段。S7 的 3 个完整端点有 2 个体积越界和 1 个近接碰撞。175 个已返回 CIF 的未收敛标签须独立阅读，其中 172 仍过原合理性门。",
        "[S0–S8 完整逐请求表](P73_per_request_failure_attribution.csv) · [失败原日志](../failure_funnel/failure_logs.jsonl.gz)")
    report("failure_taxonomy","253 条未通过请求的互斥归因与诊断标签",
        table(["首停类型","数量","占未通过比例","解码可解释边界"],[
            ("缺 EOS 窗口耗尽，随后证明无终止路径",34,pct(34/253),"S1；确定性长度边界"),
            ("独立 Token 语法","0",pct(0),"历史空读出的 34 条由 S1 解释"),
            ("实际 Token 排除或 Replay 实现不一致","0",pct(0),"34 条未形成完整终止，不计非法动作"),
            ("原生图不接受",44,pct(44/253),"S4；原 C2 合同允许 EOS"),
            ("重构异常",160,pct(160/253),"S5；图通过，不证成图物理不可实现"),
            ("精修无端点",11,pct(11/253),"S6；历史 cell collapse"),
            ("原合理性几何拒绝",3,pct(3/253),"S7；已保存 CIF"),
            ("CPU重构看门狗",1,pct(1/253),"S5；具体子阶段未决")]),
        "【已直接核查】多标签单独保存。D1 34 条与 S1 的 34 条是同一批请求。重复 10 条属于成功。解析错、周期图拒绝、矩阵异常、精修失败、精修未收敛和几何过滤分别记录。没有把 P0 形成能代理当作合理性过滤。",
        f"[原合理性规则]({EVAL_SRC}#L94) · [标签统计](P73_failure_stage_statistics.csv)")
    b = STAT["bootstrap"]
    report("failure_stage_statistics","两臂首停率与组配对区间",
        table(["阶段","C0首停","C2首停","C2−C0 pp","Request Group 95% pp"],[
            (STAGE[s], AUDIT["counts"].get("C0:"+s,0), AUDIT["counts"].get("C2:"+s,0),
             f"{100*b['delta_'+s]['point']:+.2f}",interval("delta_"+s)) for s in STAGES[:-1]]),
        "阶段区间使用组配对，漏斗 Wilson 区间用于描述。多标签次数不可相加为总失败，C0 诊断性 C2 Replay 排除不作为 S3。",
        "[主要阶段和多标签 CSV](P73_failure_stage_statistics.csv) · [组抽样序列](../statistics/group_bootstrap.csv)")


def state_and_proof():
    r0 = min(x["t"] for x in D1)
    r1 = max(x["t"] for x in D1)
    ex = next(x for x in D1 if x["sample_id"]=="P71:natural_009_02:C2")
    report("C2_state_machine_audit","原 C2 状态机与源码",
        f"【已直接核查】原自然采样经 P71 调用 P30 的 `decode`，用 `Masks.allowed_ids(Prefix, 415−t)` 限制 logits，再做 top-k/top-p 和 multinomial。位置从 BOS 后计 0。自然请求统一 415 步，首 EOS 后 C2 只接受填充 EOS。空集合才注入强制 EOS，P71 自然 C2 无此事件。 [P71入口]({P71_STATE}/src/generate71.py#L139) · [P30采样器](../../P30_constrained_curriculum/src/sample30.py#L16)",
        table(["阶段","可消费动作","提交语义"],[
            ("header","头部 trie 子词元或首元素","终态头部允许进入 atoms，头部距离来自原词表"),
            ("atoms","元素声明或 U","连续端点索引和节点上限 20"),
            ("edge","U 或全覆盖 EOS","EOS 不检查图周期秩、连通分量或重构器能力"),
            ("second","已声明节点 V","暂存 U、V；尚未提交"),
            ("image","周期标签","提交有向三元组；更新端点计数、覆盖与重复键"),
            ("ended","EOS 填充","不可延长原首 EOS 之前的晶体")]),
        f"按阶段用 P15 慢版 `State.allowed` 与 P30 优化 `Masks` 作逐位置集合等价核查。保存原有有向边和标签，重复键用于统计，C2 本身不禁止重复。 [状态更新]({STATE_SRC}#L72) · [预算掩码]({C2_SRC}#L6) · [P43事件分割]({P43_REF}) · [逐位置状态](../prefix_replay/C2_states.jsonl.gz)")

    report("local_vs_global_feasibility","C2 终止与下游可行性的区别",
        f"【由确定性状态机证明】原 C2 闭合预算对补足覆盖边成本进行限制，但非 EOS cutoff 没单独保留 EOS 槽。{len(D1)} 条实际轨迹在动作前有合法后续。执行该步后剩余长度小于到首 EOS 的最小长度。最早的选择位置 {r0}，最晚 {r1}，均以 0 为起点。",
        f"【已直接核查】示例 `{ex['sample_id']}` 在 t={ex['t']} 余 {ex['r']} 槽，正在选 V，选了 {ex['chosen']}。实际动作通过原 C2；从同一前缀改选的短证书 `{' '.join(ex['c2_witness'])}` 能在窗口内终止，也通过原生图检查。",
        "C2 的原始终止与独立原生图认可分开。44 条图拒绝都已通过 C2 首 EOS。有界补后缀在这 44 条实际 EOS 前缀均找到了原生认可的见证，证书只保证图检查。",
        "[状态机](P73_C2_state_machine_audit.md) · [推导](P73_feasibility_invariant_analysis.md) · [真实前缀逐例见证](../prefix_replay/failed_prefix_witnesses.csv)")

    report("dead_end_classification","D1、D2 与 D3 分类",
        table(["类别","请求数","证据"],[
            ("D1 原 C2 终止无解",34,"合法动作触发硬窗口 EOS 不可达，逐例有更早的可行兄弟动作"),
            ("D2 原生图可行备选",44,"实际首 EOS 被原生图层拒绝；同一 EOS 前缀存在有限探查证书"),
            ("D3 已终止并通过图层",174,"160 重构异常、11 精修缺端点、3 几何过滤"),
            ("D3 路径上的看门狗",1,"新 CPU 图解析／检查可通过，原 worker 的超时子阶段仍未记录")]),
        "【由确定性状态机证明】D1 的出错状态是精确不可完成。此前存在路径的事实不能说明模型给这条路径多少概率。原生图拒绝后的 EOS 已吸收，对更早前缀只能从真实合法的搜索证书得出存在性。",
        "[逐个失败请求](../feasibility_verifier/per_failed_request.json)")

    report("historical_prefix_replay","实际 Token 和历史前缀重放",
        f"【已直接核查】C2 1,500/1,500 序列未发现被原规则禁止的实际 Token。1,466 条合法遇到首 EOS 并核对尾部填充。34 条使用全部 415 槽而没有 EOS。拒绝 EOS 位置、masked_steps、dead_step、首次 EOS 均和原日志一致。C0 在事后 C2 规则下有 521 条到达合法 EOS，979 条出现排除，C0 自身没有这些掩码。",
        f"完整状态文件包括 {TEST['states']:,} 个 BOS 后、Token 消费前的 C2 状态。节点声明和已提交有向边由增量字段保存，按请求和位置连接即可复原任一完整前缀。真实 C2 失败 253 条都保留最后成功 Token、最后完成边、失败位置或后端阶段。",
        f"P55 已保存的 16,693 个对照位置掩码一致，P57 七份真实冻结前缀按原状态机重放。P55/P57 的结果仅作代码回归，P71 概率仍不可得。 [P55旧结论]({P55_REF}) · [P57分支回退合同]({P57_REF}) · [核验账本](../feasibility_verifier/results.json)")

    report("feasibility_invariant_analysis","到首 EOS 的精确最小长度",
        "【由确定性状态机证明】令 m 为尚未被完整边覆盖的节点数，B(m)=3⌈m/2⌉，r 为剩余 Token 槽。每条完整边最多覆盖两个新节点，最短路径可把未覆盖节点成对连接，剩一个时使用合法自环。C2 接受重复边且原生图约束不参与 C2 EOS。周期标签从冻结非空合法集中取得。",
        table(["阶段","到首 EOS 的精确剩余成本"],[
            ("header","h + 5。h 为原 trie 最短到头部的距离"),
            ("atoms","max(3,B(m)) + 1"),
            ("edge","B(m) + 1"),
            ("second","2 + B(max(0,m−1[U 未覆盖]−1)) + 1"),
            ("image","1 + B(m−|{U,V}∩未覆盖|) + 1"),
            ("ended","0")]),
        "原掩码的非 EOS cutoff 比对应路线少保留一个 EOS 槽。消费合法动作后仅当剩余槽数不少于该动作后最小成本时，才存在 C2 完整补全。同一图的原生检查有额外约束。图循环数 b=|E_unique|−|V|+c，每追加一条边至多增加一阶，因此 b+q<3 可证明无法通过原生循环数门，其中 q 是预留 EOS 后最多能提交的边数。该充分判负条件在本队列没新增命中，其反面不是图层充分条件。",
        f"重构后端的连通域另外保守检查：全节点已覆盖、处在边界时，补成一个商图分量并结束至少要 3(c−1)+1 个词元。样本支持这个后端的连通合同，其他后端和可合法表达的多分量结构需要单独适配。 [原生图规则]({NATIVE_SRC}#L471) · [各失败见证](../prefix_replay/failed_prefix_witnesses.csv)")


def paired_and_directions():
    a = [r for r in PAIRS if r["pair_type"]=="C0_ONLY"]
    report("paired_failure_analysis","各配对结局中的失败阶段",
        table(["配对结局","C0首停","C2首停","请求"],[
            [r["comparison"],r["C0"],r["C2"],r["requests"]] for r in csv_read(H/"paired_analysis/stage_cross_table.csv")]),
        "【已直接核查】共同失败和两种独占成功均以 Request ID 配对，没有按参考晶体或相似性重新配对。两臂 1,500 个自然请求保持分母。",
        "[逐对样本](../paired_analysis/pairs.csv)")

    report("C2_recovered_requests","C2 恢复了哪些 C0 失败",
        "【已直接核查】在 749 条 C2 独占成功中，C0 有 682 条死在 S4，含原生图拒绝 492 和 Parser 异常 190。492 个原生拒绝里，489 个在节点未覆盖处分支返回，2 个商图循环少于三，1 个缺周期轴。另有 58 个 C0 词法失败、8 个无 EOS 和 1 个几何不合理。",
        f"【由历史数据推断】在相同请求条件和同批采样种子下，恢复现象主要来自原生图覆盖及端点合法性改善。恢复率为 749/1,000=74.90%，Request Group Bootstrap 95% {interval('recovery_given_C0_failed')}。该配对结果不拆分各个 C2 子规则的独立贡献。",
        "[原生拒绝分支](../failure_funnel/native_checker_rejects.csv) · [个案交叉表](../paired_analysis/stage_cross_table.csv)")

    report("C2_specific_failure_modes","C0 成功而 C2 未通过的请求",
        table(["Request ID","C2首停","首差 Token位置","C0词元","C2词元","旧 C2 是否允许 C0词元","C2首EOS","C2分量"],
            [[x["request_id"],x["C2_reason"],x["first_divergence"],x["C0_token"],x["C2_token"],
              x["C0_token_allowed"],x["C2_eos"],x["C2_components"]] for x in a]),
        "【已直接核查】两例的 C2 都在窗口内合法 EOS，首次分歧时原 C0 词元均在 C2 合法集合。发生了配对采样差异，现有证据不能将失败直接归因到某个被屏蔽词元或闭合预算。",
        f"【由历史数据推断】在 500 个 C0 成功的请求中新增失败 2 个，0.40%，组区间 {interval('new_failure_given_C0_success')}。更常见的新增表观 S5 观察来自更多样本经过 S4，需按 S4 条件分母阅读。")

    report("failure_mechanism_to_algorithm_mapping","从失败机制到可证伪方向",
        table(["机制","现有证据","优先验证"],
            [("缺少 EOS 预留",34,"最低长度预留，和同预算固定 C2 比较"),
             ("原生图 EOS 缺周期轴／循环不足",44,"原生检查在同前缀有备选，未来先验证其解码支撑和端到端成本"),
             ("后端断连图接口",145,"失败前确定组件＋秩缺额，先核对可保留多分量的重构接口"),
             ("精修塌缩",11,"用已有输入查精修合同，物理解释未验证"),
             ("端点几何规则拒绝",3,"依据冻结距离和体积规则，P0 不作质量门"),
             ("看门狗",1,"工程计时和阶段打点")]),
        "【已直接核查】C2 经原生图检查的 1,421 个历史结果中，断连 145 个全部重构失败。连通 1,276 个中 1,247 个合理，15 个重构异常、11 个精修无端点、3 个几何拒绝。超时个案的图门只在本轮独立重放通过，不加入原有效分母。",
        f"【由确定性状态机证明】无向商图 n 节点、c 分量的关联矩阵秩为 n−c。原 `get_cocycle_basis` 要求 n−1，短缺只打印警告，后续 `to_structures` 仍继续组装。142 条异常的矩阵轴短缺全部刚好为 c−1，且 142 条均留有 cocycle 警告。证据定位于当前后端接口，不证明多分量晶体在数学或物理上不可存在。 [cocycle]({BACKEND_SRC}#L210) · [后端求解入口]({NATIVE_SRC}#L1801) · [异常逐例](../failure_funnel/reconstruction_signatures.csv)")

    report("candidate_algorithm_ranking","P74 研究准入与次序",
        table(["候选方向","历史证据","机制证据","P74建议"],
            [("Reconstruction-aware 接口","145 个断连图全部失败，142 个同签名","n−c 与 n−1 的矩阵维度缺口；可提前标记","优先 GO，仅 CPU 根因确认和适配合同设计"),
             ("狭义 EOS 可达性修补","34 个 C2 无 EOS","精确必要且充分的长度，全部有兄弟见证","可做小修复对照；计入 C2"),
             ("广义 Future-Feasibility-Aware Decoding","34 个边界个案，主要失败在重构","原生 cycle 上界没有新增命中","STOP 作为 P74 主线"),
             ("Verifier-guided Search","44 个原生拒绝存在图后缀见证","模型支持与等预算收益未知","暂缓"),
             ("Geometry-aware Generation","11 无精修，3 几何过滤","接口、优化和物理机制未分离","暂缓"),
             ("系统效率优化","一个看门狗，145 个可预知接口失败","可在早期分流并避免无效调用，实际节省待测","作为工程次任务")]),
        f"【由历史数据推断】P74 优先研究可证明的图－重构接口。需比较保持多分量语义的适配与旧路径，并把简单 EOS 保留和不改图的 EOS 标签/失败报告作为对照。历史 RAPG 曾证明若干结构剪枝，但旧归档实际轨迹上没有增量，不能当作本轮新算法证据。 [RAPG旧结论]({OLD_RAPG})",
        "拟议后续停止条件：若独立 CPU 检查不能重现维度缺口、读不到可保存的组件及嵌入状态、适配会静默删真双分量样本，或复核只能跳过失败而没有增加合理唯一结构或减少等语义工作量，则停止作为第二算法。GPU、生成和训练无本轮证据放行。")


def verifier_reports():
    no_route = len(D1)
    state = TEST["local_states"]
    runtime = AUDIT["timing_action_cost_ns"]
    report("feasibility_verifier_design","外部最小验证器设计",
        "【由确定性状态机证明】函数输入为冻结 Prefix、原合法集合、待定候选和剩余槽。端点覆盖状态无未来边读入。输出 FEASIBLE、INFEASIBLE、UNKNOWN。对于原集合外的候选或未知源状态，返回 UNKNOWN。不会改写冻结状态、动作集合、EOS 或周期标签。",
        "原 C2 完成长度可用闭式解。原生图条件只用独立 checker 给出正见证，有限后缀族依次测试固定节点上的三种单轴平移与预定组合，至多 18 次。失败不作确定性判负。回放历史只复原真实前缀，见证后缀仅用于 CPU 合同验证。",
        "[验证接口](../src/feasibility73.py) · [有界见证](../src/verify_feasibility73.py)")

    report("cpu_verifier_results","实时验证、覆盖与计算开销",
        table(["指标","结果"],[
            ("可恢复历史 C2 状态",f"{TEST['states']:,}"),
            ("被选动作全部局部允许的状态",f"{TEST['states']:,}"),
            ("严格 C2 EOS 可完成状态",f"{state['FEASIBLE']:,}"),
            ("严格 C2 EOS 不可完成状态",f"{state['INFEASIBLE']:,}，34 个请求"),
            ("启发式疑似死路",0),("原 C2 界内 UNKNOWN",state.get("UNKNOWN",0)),
            ("原生循环界提前判负",TEST["native_bound_states"]),
            ("历史最早首次不可完成状态",min(x["first_d1_after"] for x in D1)),
            ("平均最短闭合内容预算，不含 EOS",f"{TEST['mean_remaining_closure']:.3f} Token"),
            ("单候选检查平均／P95",f"{runtime['mean']/1e3:.2f}／{runtime['p95']/1e3:.2f} μs"),
            ("实际整合法集合扫描平均／P95",f"{RUNTIME['all_candidate_mean_ns']/1e3:.2f}／{RUNTIME['all_candidate_p95_ns']/1e3:.2f} μs"),
            ("整集合计时样本",f"{RUNTIME['timed_states']:,} 个历史位置"),
            ("诊断过程峰值 RSS",f"{TEST['max_rss_kib']/1024:.1f} MiB，含 Python 和数据载入"),
            ("原生有界证书实际最大尝试数",TEST["max_search_trials"]),
            ("断连图 EOS 前仍有桥接及原生 checker 见证",RUNTIME["graph_native"]["FEASIBLE"]),
            ("EOS 前本窗口内已不足加桥接并结束",RUNTIME["graph_token_budget"]["INFEASIBLE"])]),
        "【已直接核查】34 个窗口失败的同前缀兄弟路线全部能通过原生 checker。44 个原生图拒绝的同一 EOS 前缀也全部找到后缀见证。两组证书都不覆盖重构、几何或属性。图桥例不做实际生成、CIF 或优化。",
        "[开销与桥接结果](../feasibility_verifier/runtime_and_backend.json) · [断连队列逐例](../feasibility_verifier/backend_connectivity_witnesses.csv)")

    report("verifier_error_analysis","误判、适用域与未知",
        f"【已直接核查】{TEST['abstract']['cases']:,} 个有限抽象状态／预算案例用源状态转移穷举，与闭式判定完全一致。覆盖头部 trie、最多 4 节点、所有合法端点占位及余量 0–13。1,466 条真实有 EOS 序列的所有 C2 位置都有同一条实际合法完成证书，误拒 0。34 条的否定证书只在窗口已失去 EOS 余量时触发，实际先有保留路。",
        "解析成功、原生 checker 通过和 CIF 成功是不同事件。原生代价界只是可证判负条件。对其他输入、词表变更、未知前缀、真合法多分量、重构和几何不可泛化。无实测推理概率及实际回退收益。",
        f"抽查 P55 16,693 个旧位置与 P57 7 前缀复核通过。原生有界搜索遇到的拒绝证据保留在日志，未作为上游解析错误。 [有限状态与旧交叉检查](../feasibility_verifier/results.json)")


def final_reports():
    b=STAT["bootstrap"]
    report("statistical_analysis","失败漏斗的不确定度与配对产出",
        "【已直接核查】本轮是历史回溯分层统计。4,000 次任务 × 训练种子内重抽 135 个 Request Group，组内保持两臂配对；253 个失败未单独当成独立样本。Wilson 区间为计数描述，组配对 percentile 95% 用于对照差。分组和随机种子在统计协议中保存。",
        table(["指标","点估计","组配对 95%"],[
            ("合理结构率差 C2−C0",pct(b["delta_reasonable"]["point"]),interval("delta_reasonable")),
            ("C2 恢复率，分母 C0 失败",pct(b["recovery_given_C0_failed"]["point"]),interval("recovery_given_C0_failed")),
            ("C2 新增失败，分母 C0 通过",pct(b["new_failure_given_C0_success"]["point"]),interval("new_failure_given_C0_success"))]),
        "[统计协议](../manifests/statistical_protocol.md) · [全部重抽统计](../statistics/group_bootstrap.csv) · [区间 JSON](../statistics/results.json)")

    report("missing_data_analysis","缺失、未触达及未决账本",
        table(["核查项","C0","C2"],[
            ("原 Token／终端记录缺失",0,0),("实际解码逐位置 logits","1,500 未保存","1,500 未保存"),
            ("原 C2 状态","不适用","已从冻结输入确定重放"),
            ("档案无完整 CIF","998","250"),("应有 CIF 但缺失或不可重读",0,0),
            ("已读 CIF 但缺优化收敛标识",2,22),
            ("完整端点几何拒绝而具体分项缺失",0,0),
            ("CPU看门狗内阶段未决",1,1),("P71自然 E3 比较未知／单向不一致",0,0)]),
        "【已直接核查】无 CIF 的计数含正常上游失败及不产生端点，不能当作文件丢失。历史失败结果的 stage 及看门狗日志保留。语法事件边界异常可定位 Token，但 10 条 C0 非法空间群头部只能可靠定位为整段，不虚构一个单词元根因。所有运行态 logits 均不可用，旧 P55 独立队列数据不能替代。")

    report("evidence_boundary","证据等级与论文表述",
        table(["证据等级","支持的结论"],[
            ("已直接核查","原始计数、CIF、回放掩码、原生检查分支、重构异常签名"),
            ("由历史数据推断","已观察队列的配对收益、重构接口为主要瓶颈，不能解释所有历史失败"),
            ("由确定性状态机证明","给定词表／窗口的 C2 EOS 可达性与见证；对原生图的循环数必要界"),
            ("仅有启发式诊断","候选短后缀作为搜索方法、在线收益、D1 以外终点改善"),
            ("数据不足，INCONCLUSIVE","逐位置模型概率、体积塌缩的材料原因、所有断连图的可重构性与跨训练稳定性")]),
        "形成能代理是独立输出诊断，原合理性判断只用结构量。C2 进程自身没有读取历史未来图。在有界后缀见证中使用原生 parser/图合同，不进行 MatterGPT 前向、三维重构、几何优化或 DFT。",
        f"【已直接核查】P43 事件审计、P55 约束归因、P57 缓存回退所给口径只用于适配与回归。 [P43]({P43_REF}) · [P55]({P55_REF}) · [P57]({P57_REF})")

    answers=[
        "是，253/253 有原请求 Token、终端状态与日志路径。",
        "34 条达到 415 上限仍无首 EOS。",
        "首停语法 0 条。历史 SYNTAX_FAIL 的 34 条是缺 EOS 的空读出。",
        "非法实际 Token 或 replay 不一致 0 条。若 replay 要求完整首 EOS，34 条未完成。",
        "160 条历史重构异常，另有 1 条重构 CPU 看门狗，子阶段未决。",
        "11 条精修无最终 CIF，均有体积塌缩日志。返回 CIF 的 175 条未收敛是独立标签。",
        "3 条完整端点不过原几何合理性，体积越界 2、近接碰撞 1。",
        "10 条合理但 E3 重复，位于 1,247 条合理结果中。",
        "1,500 条的实际 Token 都合法，1,466 条达到首 EOS 合同。",
        "原闭合预算少了 EOS 预留，不能保证在 415 槽内终止。它也没有编码原生完整图检查。",
        "有。34 条真实轨迹走过允许动作后，原 C2 EOS 已无可行后续。",
        "有。到 EOS 的精确最小长度下界与构造见证吻合，34 个病例都有选择坏动作前的兄弟证书。",
        "坏动作之后是结构性无路；在它之前存在备选。44 个原生拒绝选中的 EOS 前也有可行图备选，模型概率不可核实。",
        "无法判断。P71 未保存逐位置 logits 或采样后概率。",
        "没有 C2 提前 EOS 违反覆盖的记录，34 条是长度耗尽。",
        "原掩码没有识别这些晚期 EOS 死路。剩余槽与闭合成本可提前一动作识别。",
        "可识别 34 条 EOS 死路，也可仅凭图分量标记 145 条已观测后端接口风险。",
        "1,466 条完成序列及有限状态对照零误拒。原生其他图条件一律用见证或 UNKNOWN，域外不保证。",
        "EOS 缺口用闭式保留一槽即可。通用多步搜索未显示对真实主要失败的独立收益。",
        "暂缓。缺少在线概率支撑与等算力改善证据，短后缀证书不能证明搜索收益。",
        "是。160 次异常，占 253 条的 63.24%。图—后端接口证据集中在 145 个断连图。",
        "优先 P74 CPU 图—后端接口验证。保留合法多分量，并区分可识别与可修复。",
        "不能。P0 形成能代理不参与原几何接受，不能区分失败物理原因。",
        "足以优先开展有限 CPU 接口根因研究。通用 FFAD 与新训练不放行。",
        "第二核心算法尚未成立。最值得试证的是后端可实现性契约及安全分流／适配，与仅保留 EOS 的最小修补对照。"
    ]
    report("final_decision","P73 裁决与 25 项回答",
        "**STOP 把通用 FFAD 作为 P74 主线。GO 仅限 CPU 图—重构接口根因研究。** 历史中明确有 34 条 C2 合法动作引发的 EOS 不可达路径。精确检查足以给出最小修正。主体失败是下游图—重构接口，其中 145 个通过原生检查的断连商图全部重构失败，不能用同一个 EOS 保留规则解决。",
        "本轮的两种局部修复证书都未执行生成。按 34 个窗口失败全转化估计的理论上限是 +2.27 pp，实际提升未知。不能将分流后的失败更名当作结构产出收益。",
        "### 25 项回答",
        "\n\n".join(f"{i}. {x}" for i,x in enumerate(answers,1)),
        "[算法准入](P73_candidate_algorithm_ranking.md) · [五张表及原件](../README.md)")


def main():
    check_cpu()
    run_audit()
    funnel()
    state_and_proof()
    paired_and_directions()
    verifier_reports()
    final_reports()
    table_rows=[]
    for arm in ARMS:
        a=[r for r in DATA if r["arm"]==arm]
        for k in STAGES[:-1]:
            n=sum(r["first_failure"]==k for r in a)
            table_rows.append(dict(section="terminal_stage",arm=arm,metric=k,count=n,denominator=len(a),fraction=n/len(a)))
    table_rows.extend(dict(section="paired_result",arm="PAIR",metric=k,count=v,denominator=1500,fraction=v/1500)
                      for k,v in STAT["counts"].items())
    table_rows.extend(dict(section="C2_verifier",arm="C2",metric=k,count=v,denominator=253,fraction=v/253)
                      for k,v in TEST["diagnostics"].items())
    tabular("reports/P73_experiment_summary.csv",table_rows)
    readme = """# P73 C2 剩余失败机制审计

**结论。缺 EOS 的 34 条源于可证明的窗口终止缺口。剩余失败主要发生在已通过原生图检查之后。通用 FFAD 不作为 P74 主线。下一步优先 CPU 图—重构接口验证。**

C2 1,500 请求，1,247 合理，1,237 合理唯一，253 失败。34 条窗口耗尽，44 条原生图拒绝，160 条重构异常，11 条精修塌缩，3 条几何过滤，1 条 CPU 看门狗。145 个原生检查通过的断连商图全部重构失败。其中 142 个有维度差 c−1 的原始异常。

本轮仅 compute-1 CPU，0 GPU·h。既存 CIF 已读和逐文件核验。没有生成、训练、重构、几何优化或 DFT。1,500 对原输入及 P71/P72 历史 SHA 均核对。

- 表一 [C2 完整首停漏斗](reports/P73_failure_funnel.md)
- 表二 [C0/C2 配对结果](reports/P73_C0_C2_paired_comparison.md)
- 表三 [253 个未通过请求](reports/P73_failure_taxonomy.md)
- 表四 [未来可行性和 CPU 成本](reports/P73_cpu_verifier_results.md)
- 表五 [下一算法准入](reports/P73_candidate_algorithm_ranking.md)

[25 项回答](reports/P73_final_decision.md) · [主结果 CSV](reports/P73_experiment_summary.csv) · [逐请求 CSV](reports/P73_per_request_failure_attribution.csv) · [源码身份](source_audit/source_lock.json) · [SHA256](SHA256SUMS)
"""
    (H/"README.md").write_text(readme)

if __name__=="__main__":
    main()
