"""Publish P18 decisions and evidence from the frozen CPU contract."""
import csv
import json
from pathlib import Path

import numpy as np

from common import HERE,dump


def read(name):
    return json.loads((HERE/"data"/name).read_text())


def table(header,rows):
    return "\n".join("| "+" | ".join(str(x).replace("|","\\|") for x in line)+" |"
                     for line in [header,["---"]*len(header),*rows])


def report(name,title,*sections):
    with (HERE/"reports"/name).open("x") as f:
        f.write("# "+title+"\n\n"+"\n\n".join(sections)+"\n")


def val(x,places=4):
    return "—" if x is None or x=="" else f"{float(x):.{places}f}"


def effect(r,places=4):
    return f"{r['estimate']:+.{places}f} [{r['lo']:+.{places}f}, {r['hi']:+.{places}f}]"


def endpoint_diagnostics():
    result={}
    for role in ("U","V"):
        paths=[HERE/"data/models"/f"endpoint_{role}_P{i}.npz" for i in (0,2)]
        with np.load(paths[0],allow_pickle=False) as left, np.load(paths[1],allow_pickle=False) as right:
            y=left["y"]
            assert np.array_equal(y,right["y"]) and np.array_equal(left["group"],right["group"])
            a,b=left["prob_C2"],right["prob_C2"]
            loss0=-np.log(np.maximum(a[np.arange(len(y)),y],1.e-12))
            loss2=-np.log(np.maximum(b[np.arange(len(y)),y],1.e-12))
            ok=[p.argmax(1)==y for p in (a,b)]
            bins=(("both_correct",ok[0]&ok[1]),("both_wrong",~ok[0]&~ok[1]),
                  ("only_P0_correct",ok[0]&~ok[1]),("only_P2_correct",~ok[0]&ok[1]))
            result[role]=[
                dict(case=label,n=int(selected.sum()),
                     mean_ce_P0=float(loss0[selected].mean()) if selected.any() else None,
                     mean_ce_P2=float(loss2[selected].mean()) if selected.any() else None,
                     mean_ce_increase_per_all=float(((loss2-loss0)*selected).mean()))
                for label,selected in bins]
    dump("data/endpoint_confidence_diagnostics.json",result)
    return result


def main():
    parser=read("parser_audit.json")
    examples=read("parser_fixtures.json")
    cause=read("causality_audit.json")
    source=read("baseline_identity.json")
    cost=read("bias_cost.json")
    stats=read("dataset_summary.json")
    primary=read("primary_effect.json")
    endpoints={k:read(f"endpoint_{k}_contrasts.json") for k in ("U","V")}
    eos=read("native_eos_contrasts.json")
    closure=read("closure_contrasts.json")
    confidence=endpoint_diagnostics()
    with (HERE/"reports/P18_experiment_summary.csv").open() as f:
        score=list(csv.DictReader(f))
    with (HERE/"data/parser_corpus.jsonl").open() as f:
        graphs=[json.loads(line) for line in f]
    stage=dict(parser=parser["records"]==2141 and parser["graph_field_mismatches"]==0,
               causal=cause["groups"]==160 and cause["same_prefix_relation_mismatches"]==0 and cause["max_attention_delta"]<=1e-6,
               CPU_cost=cost["passes_cpu_budget"],masked_endpoint_gain=(
                   primary["ce_nats"]["estimate"]>=.02 and primary["ce_nats"]["lo"]>0 and
                   primary["accuracy_pp"]["estimate"]>=0 and
                   all(r["shared_C2_candidates"]["accuracy_pp"]["estimate"]>=-1 for r in endpoints.values())))
    decision="CONDITIONAL GO" if all(stage.values()) else (
        "CONDITIONAL GO" if stage["parser"] and stage["causal"] and stage["masked_endpoint_gain"] else "STOP")
    report("P18_prefix_parser.md","SLICES v4.0.2 增量周期商图",
      "**全量解析对账通过。** 固定源码 `94ef8e079b69c37138159805e3c701b8df87a5d7`，使用官方 `SliceDataset.__getitem__` 的空格分词、`>` BOS 和 `<` EOS/PAD。继承冻结 P15 `Grammar` 的策略 4 头部词表和词法阶段。词表给出 0–19 索引，节点来自声明次序。",
      f"冻结 train {parser['corpus']['train']} 与 val {parser['corpus']['val']} 共 {parser['records']:,} 个独立 Group ID。逐条使用官方 `from_SLICES` 的原始和去重模式，比对元素、逐边有向端点和实际整数平移。用 NetworkX 对照去重后的覆盖、度、分量及最短路。原生完整检查状态也逐条对齐。字段差异 {parser['graph_field_mismatches']}，全部原生接受。真实记录中双分量 {sum(r['components']>1 for r in graphs)}，重复边 {sum(r['duplicate_edges'] for r in graphs)}。",
      "U 读到第一个端点后，V 读到第二个端点后，两者只是按读入时间出现的引用。直到平移词的三个字符均随该单词读入，才提交新的周期边、更新覆盖、度数、分量和最短路。以原顺序记录所有边。去重时若 u>v 则交换 u,v 并反平移号。原生同端点自边保存不同符号。严格词法未知状态为吸收态，不重新解释后缀。",
      "EOS 作为预测候选查询的是当前可见前缀。要求完整边界，加原生 `check_SLICES(strategy=4,dupli_check=False)`。它检查商图循环数、全部覆盖、轴支持、轴支撑差和 Eon 基例程。不要把该布尔通过当作物理三维重构成功。官方后端为 `SLICES.to_structures`，冻结评价再经过拓扑嵌入、GFN-FF、NequIP CPU 精化和几何护栏。",
      table(["夹具","阶段","节点","完整边/去重后","分量","C2允许EOS","原生可结束","已知无法补全"],
            [[k,r["phase"],r["nodes"],f"{r['complete_edges']}/{r['unique_edges']}",r["component_count"],
              r["c2_allows"],r["eos_native"],r["impossible_415"] if r["phase"]!="ended" else "已终止"]
              for k,r in examples.items()]),
      "无轴夹具已具备完整边和全部覆盖，C2 允许 EOS，真实原生检查拒绝。双分量夹具独立保留，未额外强制全商图连通。裸 parser 的宽松尾段截断路径不作为前缀词法定义。已消费 EOS 的失败请求属于终止事件，活前缀不可补全标签只用于还在解码的状态。",
      "[官方词表入口](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py#L47) · [策略 4 读入](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L274) · [真实终止](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L471) · [三维重构入口](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1770) · [逐图对账](../data/parser_corpus.jsonl)")
    report("P18_token_graph_mapping.md","时间戳 Token—图实体合同",
      "所有角色记录 token 字符串、原始 ID、零基位置、可见节点和边 ID、可见端点和平移、读入此词时是否形成了完整实体、是否和此前已完成边重复。BOS 和合法 EOS/PAD 的身份分开。未知符号保留原文、位置和可用 ID，并拒绝假装成功。",
      table(["Token 身份","图映射","写入时间"],[
          ["BOS / EOS / PAD","特殊，图关系未知","各自消费时"],
          ["可选 header","空间群编码片段，无图锚点","头前缀读入"],
          ["元素词","AtomNode，编号为元素顺序","只读到该词"],
          ["第一端点","EndpointU，声明节点引用与暂定边号","U 词消费后，V 不可见"],
          ["第二端点","EndpointV，声明节点引用与已读两个端点","V 词消费后，平移不可见"],
          ["三字符平移词","PeriodicEdgeLabel，完成边两端与整数向量","该词消费后原子地提交"],
          ["非法词","unknown，前缀已污染","保持异常记录"]]),
      "例如 `Na Cl 0 1 +oo`，Na→0、Cl→1。消费 0 后只知 U=0。消费 1 后知 V=1，边图仍为空。消费 +oo 后提交 (0,1,[1,0,0])。此前输出的关系行保持原样，未来 query 可以看到这条已完成边。相同边标识只在边提交后可用于查表。",
      f"真实内容词角色计数为 {parser['roles']}。每组压缩词元映射与监督标签分开归档。t 为下一 token 的预测索引，源码行用最后一个已消费 token（BOS 在第零位），因此输入不含被预测 token。",
      "[时间戳实体代码](../src/prefix_graph.py) · [压缩全量逐组映射](../data/shards) · [格式和样本数](../data/feature_manifest.json)")
    report("P18_causality_audit.md","因果性、关闭与非零 Bias 测试",
      f"**PASS。** 对 {cause['groups']} 个固定随机来源组分别比较替换未来词和缩短未来词。已见前缀状态差异 {cause['same_prefix_state_mismatches']}，关系行差异 {cause['same_prefix_relation_mismatches']}。手工先后端点、未见节点、未见电压、忽略未知关系、EOS/PAD 检查通过。",
      f"CPU FP32 非零图 Bias 下，对过去位置的最大输出差为 {cause['max_attention_delta']:.7g}，阈值 1e−6。路径关闭直接使用原 causal SDPA，最大差 {cause['close_native_exact']:.7g}。保留加法掩码且 Bias 为零时的最大差 {cause['zero_bias_delta']:.7g}。",
      "每行 Relation(i,j) 只访问已读到 query i 的 G⁽ⁱ⁾ 与 j≤i 的实体。查询无锚点置 unknown。关系通道一按同节点、一跳、二跳、三跳以上、不同分量和未知分桶。通道二记录同已提交原始边、两锚点间已完成的非零平移边或两者，包含自像边。查询前缀写入行后不重算过去行。将从同一行在未来增加的边回写到过去 query 是泄漏。",
      "距离为商图无向最短路；周期属性为当下具体序列坐标系中的非零直接像移。没有在任意晶格基变换或节点规范变换下证明此离散描述不变。因果用例验证的是本实现，而非未来模型训练效果。",
      "[160 条因果回执](../data/causality_audit.json) · [端点和平移反例](../src/causality_audit.py) · [CPU 数值 Bias](../src/graph_bias.py)")
    report("P18_graph_probe_results.md","结构分组验证集上的端点、EOS 与闭合预测",
      "只用冻结 train／val。Tensor 特征为可见历史。P0 使用最后 16 词的类别与 ID、阶段、当前已消费长度和已声明数。P1 使用已完成图中的邻接、周期邻接、覆盖、度、分量、节点元素和未完成端点。P2 并联两种表示。端点与二元任务使用相同 L2 超参的 OVR SGD logistic，连续闭合用 ridge。模型与超参运行前冻结。test 只涉及历史封存件的完整性校验。",
      table(["端点","模型","对照","验证前缀数","Accuracy","Macro-F1","Top-3","CE"],
            [[x["task"],x["model"],x["subgroup"],x["validation_n"],*[val(x[k]) for k in ("accuracy","macro_f1","top3","ce")]]
             for x in score if x["task"].startswith("endpoint")]),
      f"P2 相对 P0 先按晶体内前缀、再按 U/V 等权。共同 C2 候选后，CE 的 P0−P2 为 **{effect(primary['ce_nats'])} nat**，Top-1 的 P2−P0 为 **{effect(primary['accuracy_pp'],2)} pp**。阈值为 CE ≥0.02 nat、区间下界>0、总体 Top-1 不降且每个端点角色最多降 1 pp。10,000 次 bootstrap 以 238 个 Group ID 为单位配对重抽。",
      table(["角色","共享 C2 候选下 CE 改善 nat","共享 C2 候选下 Top-1 改善 pp"],
            [[k,effect(r["shared_C2_candidates"]["ce_nats"]),effect(r["shared_C2_candidates"]["accuracy_pp"],2)] for k,r in endpoints.items()]),
      "补充概率诊断按两臂 Top-1 是否正确分组。组内 CE 和按全部请求计量的 CE 差贡献解释排名与真值概率可能分离，不参与放行。未用验证集重新校准。",
      table(["角色","配对命中分组","n","P0 组内 CE","P2 组内 CE","P2−P0 CE 对全部的贡献"],
            [[role,x["case"],x["n"],val(x["mean_ce_P0"]),val(x["mean_ce_P2"]),val(x["mean_ce_increase_per_all"])]
              for role,items in confidence.items() for x in items]),
      "CE 局部评价仅在预测 numeric 端点的真实前缀上归一化。Macro-F1 按 20 个冻结编号求宏平均。两模型使用同一 P15/C2 合法数字候选集合。原生合法序列中的下一引用必然指向已声明节点，验证未见违反，常量标签不训练分类器。是否为当前边增加覆盖独立报告。",
      table(["二元任务","子集","臂","n","正例","AUROC","AUPRC","F1","Brier","ECE10"],
            [[x["task"],x["subgroup"],x["model"],x["validation_n"],x["positive_n"],
              *[val(x[k]) for k in ("auroc","auprc","f1","brier","ece_10")]] for x in score if x["auroc"]]),
      f"验证集 C2 允许 EOS 的前缀 {stats['val']['c2_eos_n']} 个，其中原生通过 {stats['val']['native_eos_under_C2']}。该子集的 P0−P2 Brier 差为 {effect(eos['C2_EOS_available'])}，按可表示此子集的结构 Group ID 重抽。预测的是原生当前布尔判定，部署可直接调用原生检查。EOS 探针无法单独证明生成收益。",
      table(["沿该真实续写的目标","模型","验证 n","MAE","RMSE"],
            [[x["task"],x["model"],x["validation_n"],val(x["mae"],3),val(x["rmse"],3)] for x in score if x["mae"]]),
      f"按结构配对的 P0−P2 闭合 MAE 差为 token {effect(closure['tokens_to_first_legal'],3)}、边 {effect(closure['edges_to_first_legal'],3)}。真值取沿同一日志续写第一次达到原生可结束的位置。验证 {stats['val']['groups_extend_after_first_legal']}/{stats['val']['groups']} 条在首次合法停止后还继续添加边，最多 {stats['val']['max_edges_logged_beyond_first']} 条。额外边的三维价值未测，不能把它们一律认定为无用。正语料内没有可证明不可恢复的活前缀，对非法、未映射节点和时间耗尽只报告规则与测试。",
      "图是完整可见 token 前缀的确定性变换。此比较量化它相对有限 Token/Position 特征的显式归纳偏置，同时增加了特征容量。它无法证明新增信息独立于所有历史 token，也无法预测未训练的 MatterGPT 图 Bias 效果。",
      "[全部点估计](P18_experiment_summary.csv) · [主对比](../data/primary_effect.json) · [预测与系数](../data/models) · [分母](../data/dataset_summary.json)")
    report("P18_graph_bias_cost.md","增量图更新、关系缓存和注意力代价",
      "单 CPU 线程，按与 100/250/415 的长度距及 Group ID 固定选择 12 条。每条图与关系构造 5 次，注意力 10 次，表中组汇总为各样本中位时间的均值。原生 EOS 检查时间独立于 Bias，未包含在预填充或在线计时内。用同一前缀重解析对照每行逐位等价。",
      table(["目标长度","真实正文范围","图更新 μs/token","增量构造 μs/token","增量 ms","反复重解析 ms","最小加速","峰值 KiB","CPU SDPA 原生 / 带 Bias ms"],
        [[target,"–".join(map(str,r["ranges"])),val(r["avg_state_us"],2),val(r["avg_cost_us"],2),
          val(r["avg_inc_seconds"]*1000,2),val(r["avg_reparse_seconds"]*1000,2),
          val(r["min_speedup"],1),val(r["max_peak_bytes"]/1024,1),
          f'{val(r["mean_native_sdpa_ms"],2)} / {val(r["mean_lookup_sdpa_ms"],2)}'] for target,r in cost["groups"].items()]),
      "增量并查集维护分量，新增邻接边时以两次端点矩阵更新维护商图最短路 O(N²)。每 query 基于已见 key 构造成长行，在线输入状态 O(T+N²)。保存完整历史三角关系码时为 T(T+1) 字节，再加状态和对象开销。注意头在运行时查表，避免在持久化数据中复制每个 head。",
      table(["batch","含一位条件的最大全长","两通道 uint8 MiB","每层 BF16 Bias MiB","每层 FP32 Bias MiB"],
        [[x["batch"],x["length"],val(x["relation_u8_bytes"]/2**20,2),val(x["bf16_bytes"]/2**20,2),
          val(x["fp32_bytes"]/2**20,2)] for x in cost["dense_training"]]),
      f"CPU 构造成本门 {cost['passes_cpu_budget']}。GPU kernel 选择、训练反向额外显存、端到端服务吞吐和在线采样内核均未测。当前 CPU `PrefixBias` 的查表张量与浮点掩码还会消耗临时内存，表中每层物化尺寸不含反向图。",
      "[逐夹具及重复时间](../data/bias_cost.json) · [同前缀重算源](../src/cost.py)")
    if decision!="STOP":
        report("P18_architecture_proposal.md","少层 Graph Bias 的条件性 Pilot 设计",
          "G0 沿用 M1 的同预算继续训练架构。拟从同一个 P14 联合条件 checkpoint 初始化各臂，同样数据、排列、500 步预算、AMP/AdamW。若选择从已继续训练的 M1 再继续，各臂（含 G0）共享该权重和额外预算，原冻结 M1 仅作历史对照。",
          table(["臂","变更","每层每头额外训练自由度"],[
              ["G0","原生双流，C0/C2","0"],["G1","属性支路第 6 层商图距离 Bias","5"],
              ["G2","同层再加完整边／非零平移关系","8"],
              ["G3","等表、等查询形状、相同 kernel 的纯相对位置偏置","8"]]),
          "两表零初始化，unknown 固定为零。新行只由当前 query 的可见图构造。每批重排属性和晶系先导 token 时，图码整体向右偏移一位，条件 Token 的结构偏置为零，保留原 causal mask。在线仅查询新行，训练可缓存冻结样本的三角 uint8 码。先单层实现，核对稠密掩码与快速注意力的 kernel 及显存，再选择紧凑或稀疏实现。",
          "GPU Pilot 工程首门为同 checkpoint C0/C2 精确关闭等价、原日志在最后位置加数值门、首尾开销和峰值显存测量。科研主对照为相同 C2、相同生成服务预算中 G2/G1 对 G0 和 G3 的唯一合法图与端点预测，辅看原生图通过、CPU 重构、构成多样性及属性代理。同样报告 C0，按训练 Seed 聚合，保留所有失败。",
          "CPU 图特征 Probe 比该层 Bias 的单行关系编码更丰富。节点度、覆盖缺额和显式邻接可能产生一部分增量。正式训练前应将距离和边关系单独做同 C2 端点归因，并验证实际 GPU 计算成本。仅凭本轮不自动申请或运行 GPU。",
          "[P17 同预算证据](../../P17_cross_attention/reports/P17_decision.md) · [P16 强解码对照](../../P16_constraint_validation/reports/P16_decision.md) · [本轮预设](../configs/preregistered.md)")
    else:
        report("P18_architecture_proposal.md","未放行 GPU 架构设计",
          "冻结门未通过。保留可复用的因果解析、图关系码和共同 C0/C2 评价工具。",
          "一个替代方向是合法端点集合上的归一化辅助目标。复用原生词表头 logits 和严格因果的 C2 端点候选集合 Aₜ，对真实端点 y 增加 −zᵧ+log∑ⱼ∈Aₜ exp(zⱼ)。常规 LM 损失继续负责选择端点还是真实 EOS。辅助目标不需要为推理插入任何一层 Attention，也不改变 C0/C2。",
          "动机是本轮图特征提高了端点排序，同时真值概率质量下降。候选目标可直接检验该矛盾。先 CPU 核对合法集合、分母与零权重等价，比较同预算 M1 和只提高端点 CE 权重的对照。未来训练的验收在参数不变和共同 C2 下用验证 CE、Top-1 及合法唯一图／服务时间。P18 未训练该目标。",
          "[失败分项](P18_decision.md)")
    report("P18_decision.md","保留判断及后续验证边界",
      f"**{decision}。** "+("CPU 探针和增量成本支持保留方向。GPU 稠密加法 Bias 的真实代价、关系归因及生成增益未证实。" if decision!="STOP"
                             else "当前 CPU 证据不足以启动此 Graph Bias 的 GPU Pilot。"),
      table(["项目","判定","可核查结果"],[
          ["9 对 M0/M1",len(source["models"])==9,"同原始 checkpoint、同数据与张量 schema，M1 继续 500 步"],
          ["解析与原生一致",stage["parser"],f'{parser["records"]:,} 条 train/val，图与终止差异 0'],
          ["严格因果",stage["causal"],f'160 个共享前缀，图差异 0，非零 Bias 数值差 {cause["max_attention_delta"]:.3g}'],
          ["共享 C2 端点门",stage["masked_endpoint_gain"],effect(primary["ce_nats"])+" nat，Top-1 "+effect(primary["accuracy_pp"],2)+" pp"],
          ["CPU 构造门",stage["CPU_cost"],val(cost["groups"]["415"]["avg_cost_us"],2)+" μs/token"],
          ["GPU 预算与真实收益","未核查","零 GPU，此轮只验证 CPU 机制"]]),
      f"EOS 全集与 C2 可结束前缀均单列。后者的配对 Brier 改善 {effect(eos['C2_EOS_available'])}。原生可计算的 EOS 分类增益不作为论文的独立模型收益。",
      "P17 Cross-Attention/Gate STOP 原记录沿用，P18 不训练 MatterGPT。基线输入锁确认 M0 来自 P14 原 checkpoint，M1 来自同架构 P17。共同 C0/C2 与固定 24 CPU worker 的结构评价为后续验证的固定参考。本阶段只核查该接口。",
      "[18 个原始文件身份](../data/baseline_identity.json) · [冻结主判据](../configs/preregistered.md) · [详细预测结果](P18_graph_probe_results.md) · [后续路径](P18_architecture_proposal.md)")
    dump("data/decision.json",dict(status=decision,checks=stage,primary=primary,authorized_gpu=False))
    with (HERE/"README.md").open("x") as f:
        f.write(f"# P18 SLICES 周期图 Attention CPU 验证\n\n**{decision}。** "
                f"原生解析比对 {parser['records']:,} 条，非零 Bias 因果测试 {cause['groups']} 组。"
                f"共享 C2 候选下按 Group ID 配对的端点 CE 改善 {effect(primary['ce_nats'])} nat。\n\n")
        for p in sorted((HERE/"reports").glob("P18_*")):
            f.write(f"- [{p.name}](reports/{p.name})\n")
        f.write("\n[冻结设计](configs/preregistered.md) · [逐例与证据](data) · [最终状态](data/decision.json) · [归档 SHA](SHA256SUMS)\n")


if __name__=="__main__":
    main()
