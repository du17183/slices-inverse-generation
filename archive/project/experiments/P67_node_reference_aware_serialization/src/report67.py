"""Render the complete P67 evidence package from frozen numerical results."""
from collections import Counter
from pathlib import Path
import json
from p67 import *

def f(x,n=3):return '—' if x is None else f'{float(x):.{n}f}'
def ci(x,n=3):return '['+', '.join(f(v,n) for v in x)+']'
def t(h,rr):return '\n'.join(['| '+' | '.join(map(str,h))+' |','| '+' | '.join('---' for _ in h)+' |',
                          *['| '+' | '.join(map(str,a))+' |' for a in rr]])
def md(name,text):(H/f'reports/P67_{name}.md').write_text(text.strip()+'\n')
def lk(p,title=None):return f'[{title or Path(p).name}](../{p})'
def old(p,title=None):return f'[{title or p.name}](../../{p.relative_to(E)})'

def method_reports(z,init):
    cite={
        'parser':old(P43/'scripts/event43.py','P43 Parser 与 Token 回环'),
        'TLS':old(P62/'src/serialize62.py','P62 TLS 原实现'),
        'c2':old(E/'P30_constrained_curriculum/src/mask30.py','冻结 C2'),
        'vocab':old(E/'baseline_eform_seed42/vocab.json','冻结 Vocabulary'),
    }
    md('historical_mechanism_audit',f"""
# 历史机制

P66 TLS 相对 BFS 的 C2 严格库外合理唯一率提升 2.47 pp，三个训练 Seed 差为 −0.60、+3.20、+4.80 pp，冻结结论 STOP。边事件距离 9.2693→8.8890，声明到引用均值保持 66.4178 Token。P67 采用 P66 的 2,323 个冻结结构，复用 P43 Parser 及 P62 BFS/TLS。原序、BFS、TLS 的新 CPU 视图逐条与历史完全一致。属性代理与 P65 的证据边界保持一致。

{old(P66/'reports/P66_final_decision.md')} · {old(P65/'reports/P65_research_decision.md')} · {cite['parser']} · {cite['TLS']}
""")
    md('slices_grammar_audit',"""
# 实际 SLICES Strategy-4 和合法节点范围

1. tokenizer 对空格分隔的原子符号、数字端点、平移标签逐个映射到固定词表。一个原子元素为一个 declaration token，多位端点编号也是一个 token。
2. BOS 为 >。先读晶系/空间群 header，再依声明顺序以 0 开始隐式编号，词表端点连续 0–19。C2 仅允许已声明的编号。
3. 每个边事件恰为 U、V、三轴周期平移三元组，在原 Parser 中各一 Token，U/V 表明边方向。单元格的周期轴方向及偏移在本任务保留，未交换方向。若把 U/V 对调，原生约定要求翻转电压向量。
4. 多重边、自环和完全重复边在审计记录中保留；原生解析的 fix_duplicate_edge=False 验证完整多重集。开启原生去重时，比对原规则归一化后的集合。
5. EOS 为 <，历史模型训练及批处理可以继续用该 token 补齐，真正序列在首个 EOS 截断；P43 回环输入不含尾部 padding。C2 的剩余位置检查包括端点覆盖下界，每新增完整边可覆盖至多两节点。

[词表](../../baseline_eform_seed42/vocab.json) · [P43 语法](../../P43_structured_sequence_research/scripts/event43.py#L29) · [原 C2](../../P30_constrained_curriculum/src/mask30.py#L22) · [SLICES 原生解析](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L202) · [Tokenizer](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py#L42)
""")
    md('source_implementation_audit',f"""
# 实现与只读输入

{cite['parser']} 的半开索引直接给声明和边的 Token 位置。实现在 Graph.parse / encode / verify，逐项复核原生解析。程序只重排完整已知结构，输入分组继承 P66。P62 原目标和优化器未改，NRLS 边交换日志与原优化器输出和次数比对。原始、随机、Degree、Degree/Span、RCM、谱序、BFS、TLS 全纳入。

锁定模型起点 SHA 为 {init['checkpoint_sha']}。旧模型及词表不写入。冻结输入、运行资源和实际输出有独立清单。

{lk('src/nrls67.py')} · {lk('src/certify67.py')} · {lk('manifests/input_lock.json')} · {lk('logs/unit_tests.log')}
""")
    md('reference_distance_objective',"""
# 真实 Token 的目标与精确下界

在每个边的原始半开 Span 中，第一个和第二个 Token 是 U/V。一个节点的首次、末次、平均、最远引用位置按其所有完整周期边计算，自环同时贡献 U 和 V。真实距离为引用位置减去声明位置，因为所有声明出现在所有引用之前。

令 R 为所有 U/V 位置的和。边块长度固定为三个 Token，完整边换序只重新分配这些位置，R 不变。令 c(v) 为一个节点在所有原始 U/V Token 中出现的次数，则 2m·J_ref=R−Σ_v c(v)d(v)。所有声明槽等长。若位置 i<j，c(a)>c(b)，交换这两个节点可使 Σ c(v)d(v) 增加 (c(a)−c(b))(j−i)。所以按 c(v) 升序配置声明槽达到全局最小 J_ref。声明跨度在实际词表中全部为 1，次数/跨度规则与 Degree 完全相同。对 Degree 的等频平局可有多个最优视图，均值仍相同。

J_event 只依共享原节点的边事件邻接和边排列。节点编号双射不改变事件图，两个目标因而可分离。边排序还可以改变引用分布的 P95 和阈值尾部，需要另测。小型穷举用真实 Token、24 个节点排列和两套边顺序验证公式，保留重边和自环。

[测试](../tests/test_nrls67.py) · [逐节点真实 Offset 和每组理论下界](../graph_mapping/)
""")
    md('node_relabeling_algorithm',"""
# 节点双射和端点同步

节点排列是新位置对应旧节点的排列。由此建立 old_to_new，声明块按该排列写元素。每条完整边在两个端点同时使用 old_to_new，周期标签、方向和边身份保留。校验元素对应、前缀 header、长度、原始有向电压多重集和开启原生 duplicate fix 后的商图。原生 fix 会在端点次序倒转的记录上翻转电压符号，审计独立重算其规则。每个节点 offsets 包含声明 Span、来自 U/V 的每一次引用、首次/末次/均值/最远。

[逐组转换证书](../graph_mapping/) · [节点重排实现](../src/nrls67.py)
""")
    md('joint_serialization_algorithm',"""
# 锁定的一版 NRLS

归一化联合目标为 .5×J_ref/L＋.5×J_event/max(1,m−1)。L 为实际 Token 长度，m 为原始边事件数。节点侧使用确定性的参考频次最优解。边侧保留原边事件身份，先用原 P62 字典序 BFS，再执行原相邻交换至多八次交替扫描，只接受距离减少，整轮无接受就停。保存每次边交换的原代价、更新代价和归一化代价，逐图比对原优化器结果与提议数。无 λ 搜索。

由于目标可分离，一版 NRLS 恰好是 Degree 节点解加 TLS 边解。联合打分得到的改善可归因于两项已有操作各自的目标。每组采用固定 tie-break，随机诊断单独使用 Group ID 的 SHA 派生 RNG。

[原 P62 优化](../../P62_serialization_marginal_likelihood/src/serialize62.py) · [实现](../src/nrls67.py) · [交换记录](../graph_mapping/)
""")
    md('no_target_graph_leakage',"""
# 信息边界

Train、Validation、Test 分组在锁中保留，旧周期图轨道不跨分割。次数规则、RCM、谱序、边搜索及参数在所有 Evaluation 前固定。测试图只用来审计该已冻结编码规则。没有实际模型训练或推理，因此无生成端信息可用于排序。预算准入计划中的解码器只提供生成 Prefix 和既有条件，不接入 NRLS Graph 对象、CIF 或真实未来边。

[逐组分割](../manifests/split_groups.json) · [预注册](P67_preregistered_analysis.md)
""")
    md('novelty_boundary',"""
# 原创性与论文边界

CPU 对现有表示的核心发现是可证明的目标可分离，以及按实际引用次数排序达到精确下界。两个轴分别可用 Degree 与原 TLS 完成，在本合同下没有测得独立于这些简单方法的均值机制。三维等价仍要走原生回环测量，与图证书分开。无单 Seed 生成证据，论文可报告表示审计、数学退化及数值重构敏感性。公开研究中，RCM 为稀疏图排序，Diamant 等直接研究限制生成图带宽，Bu 等研究自回归排序和 latent sort。本文的比较范围是冻结 SLICES 的真实声明到引用距离。资料核查于 2026-11-26。 [SciPy RCM 官方接口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.reverse_cuthill_mckee.html) · [图带宽生成论文](https://proceedings.mlr.press/v202/diamant23a.html) · [自回归图排序论文](https://arxiv.org/abs/2305.15562)
""")

def cpu_reports(z,cif):
    pairs=z['paired']
    primary=z['primary']
    val={q['method']:q for q in z['rows'] if q['split']=='val' and q['role']=='all'}
    base=z['stronger_simple']
    compare=lambda split,a,b:next(r for r in pairs if (r['split'],r['role'],r['method'],r['baseline'])==(split,'all',a,b))
    lengths=[]
    for k,z0 in val.items():
        lengths.append([NAMES[k],f(z0['mean'],4),f(z0['median'],2),f(z0['p90'],2),
            f(z0['p95'],2),z0['maximum'],f(z0['p128_pp']),f(z0['p256_pp']),f(z0['p384_pp'])])
    evt=[[NAMES[k],f(v['event_j'],4),f(v['event_j'],4),f(v['event_p95'],3),f(v['event_bandwidth'],3)] for k,v in val.items()]
    md('cpu_algorithm_comparison',f"""
# 表一｜Validation 真实引用距离

每组对声明—端点距离先取均值，主均值以 238 个结构等权。尾部分位和阈值按引用计数合并（每组全保留）。边事件均值、P95 和带宽先按每结构汇总，对可定义图等权。覆盖分母、U/V 拆分以及 Train/Test 另表。

{t(['方法','均距','中位数','P90','P95','最大距离','≥128 %','≥256 %','≥384 %'],lengths)}
## 表二｜边事件局部性

{t(['方法','Event J','事件均距','P95 事件距离','事件图带宽'],evt)}
{lk('metrics/algorithm_aggregate.csv')} · {lk('metrics/offsets_by_structure.csv')}
""")
    dabr=[]
    for split in ('val','test','train'):
        for a,b in [('B3','B0'),('B4','B0'),('B5','B0'),('B5','B2'),('B5','B4'),('B5','B3')]:
            q=compare(split,a,b)
            dabr.append([split,NAMES[a]+'−'+NAMES[b],f(q['mean_delta'],4),ci(q['mean_ci95'],4),f(q['p95_delta'],2),
                ci(q['p95_ci95'],2),f(q['p128_pp_delta'],4),ci(q['p128_pp_ci95'],4),f(q['event_j_change'],4)])
    detail=[[r['split'],NAMES[r['method']],r['role'],r['n_refs'],f(r['mean'],4),f(r['p95'],2),r['maximum'],
            f(r['p128_pp']),f(r['p256_pp']),f(r['p384_pp'])] for r in z['rows'] if r['role']!='all' and r['split'] in ('val','test')]
    md('reference_distance_results',f"""
# 引用位置、尾部和配对区间

正差表示相对基线更远或尾部比例上升。每次重抽完整 Crystal Group，重新合并真实 Token 的引用直方图，4,000 次百分位区间。固定实验覆盖三个已有分割。主验证集选定最强节点简单基线 {NAMES[base]}。

{t(['分割','比较','均距差','95% CI','P95 差','95% CI','≥128 差 pp','95% CI','事件 J 差'],dabr)}
## U/V 分列

{t(['分割','方法','端点','引用数','均距','P95','最大','≥128 %','≥256 %','≥384 %'],detail)}
{lk('metrics/paired_intervals.csv')} · {lk('metrics/algorithm_aggregate.csv')}
""")
    cg=cif['counts']
    gate=dict(z['cpu_pre_cif_gate'])
    gate['CIF_paired_equivalence']=cg['DIFFERENT']==0 and cg['ONE_FAILED']==0 and cg['MATCH_ERROR']==0 and cg['MATCH']>0
    assert not all(gate.values())
    decision=dict(decision='STOP',gate=gate,best_simple=base,primary=primary,cif=cif,gpu_started=False,gpu_hours=0.,P66_changed=False)
    write('metrics/decision.json',decision)
    md('cpu_gate_decision',f"""
# STOP｜CPU 准入

NRLS 对 {NAMES[base]} 的均距差为 {f(primary['mean_delta'],4)} Token，95% CI {ci(primary['mean_ci95'],4)}。原均距差下限为相对下降至少 10%，观察到 {f(primary['relative_mean_decrease']*100,3)}%。所有 2,323 个组都与 Degree 的精确下界一致。预注册门槛逐项记录如下。

{t(['冻结门','结果'],[[a,'PASS' if b else 'FAIL'] for a,b in gate.items()])}
GPU CUDA 进程数为 0。CIF 仅为工程重构证据，单独上报。

{lk('metrics/decision.json')} · [冻结阈值](P67_preregistered_analysis.md)
""")
    counts=z['certificates']
    md('graph_equivalence_contract',f"""
# 全分割的原生周期图等价

测试所有完整图及九种视图。保留原元素到新节点映射、原边方向、周期轴、电压向量、边多重集、完整关联、自环。额外核对原生 duplicate fix 前后的图，原 head 和长度一致。测试 2,323×9 = 20,907 视图，全部通过。

{t(['分割','结构',*METHODS],[[k,COUNTS[k],*[v[m] for m in METHODS]] for k,v in counts.items()])}
{lk('graph_mapping','Token 和独立原生图证书')} · {lk('tests/test_nrls67.py')}
""")
    md('C2_compatibility',f"""
# 原 Parser 与 C2

每个 Token 用相同 C2 Controller 及实际 415−i 预算回放。全部 20,907 视图通过冻结 C2，P43 Parser 与 PrefixGraph 双实现回环通过。反例测试验证孤立非法编号会被拒绝，同步重映射对周期自环、同一端点的正/负周期边与重复边有效。生成侧合法率需实际生成验证，本轮工程通过率指已有数据的编码。

{lk('metrics/cpu_certificate_receipt.json')} · {lk('logs/unit_tests.log')} · {old(E/'P30_constrained_curriculum/src/mask30.py')}
""")
    comp=rows('metrics/cif_validation.csv')
    unmatched=[a for a in comp if a['status']!='MATCH']
    mm=[a for a in comp if a['status']=='MATCH']
    vol=[float(a['volume_ratio_B5_B0']) for a in comp if a['volume_ratio_B5_B0']]
    md('cif_reconstruction_equivalence',f"""
# 238 个冻结 Validation 组的真实 CIF 回环

原序、NRLS 各 238 次。统一 NequIP S/L、原生 SLI2Cry 重构流程、同组 RNG、28 独立工作进程、单结构 90 秒。用实际保存的 CIF 跑冻结双向 StructureMatcher。周期图证书和 CIF 几何一致性单独判定。

{t(['结果','组数'],cg.items())}
共同成功的 {len(vol)} 组，体积/原子比 B5/B0 的范围为 {f(min(vol) if vol else None,4)} 至 {f(max(vol) if vol else None,4)}。双向几何匹配的 {len(mm)} 组有 CIF 路径、体积比、RMS 和 SHA。未匹配、失败、超时全部如下。

{t(['组','证据','原序状态','NRLS 状态','组成一致','体积/原子比'],[[r['group'],r['status'],r['original_status'],r['NRLS_status'],r['composition_equal'],f(r['volume_ratio_B5_B0'] or None,4)] for r in unmatched])}
两条单侧失败均在 NRLS 的晶格度量张量计算处出现同一 TypeError。逐组 traceback 表明出现 NoneType 与 float 的乘法错误。当前只定位到计算位置，具体晶格基为何缺失尚未单独验证。共同成功但几何不匹配的六组保持组成一致。 [晶格度量源码](../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py#L706) · {lk('reconstruction/validation/cif_0660/B5/outcome.json','cif_0660 异常')} · {lk('reconstruction/validation/cif_2161/B5/outcome.json','cif_2161 异常')}

{lk('metrics/cif_validation.csv')} · {lk('reconstruction/validation','原始和 NRLS CIF、JSON、日志')}
""")
    md('reference_mechanism_attribution',f"""
# 节点与边的贡献分离

B0/BFS/TLS 验证平均声明距均为 {f(val['B0']['mean'],4)} Token。固定顺序或重排边时，固定节点声明的总引用距离守恒。改成 Degree 后为 {f(val['B3']['mean'],4)}。NRLS 与 Degree 的均值逐组相等。TLS 与 NRLS 的 Event J 均为 {f(val['B5']['event_j'],4)}，表示其事件收益全部继承自边排序。尾部比例变化和 J 无必然单调关系。

{lk('metrics/paired_intervals.csv')} · [精确下界](P67_reference_distance_objective.md)
""")
    vs=compare('val','B3','B0')
    rcm=compare('val','B4','B0')
    md('simple_baseline_attribution',f"""
# Degree、RCM 及其与 NRLS 的关系

Degree 相对原序平均降低 {f(-vs['mean_delta'],4)} Token（{f(vs['relative_mean_decrease']*100,3)}%），完整引用频次排序在冻结表示下是精确最优。RCM 相对原序降低 {f(-rcm['mean_delta'],4)} Token，未超过 Degree。NRLS 对 Degree 的均值增量为 0；其边局部性等同现有 TLS。长引用和真实生成的用途分别受 CPU 门及单 Seed 证据边界约束。

[全部 CPU 对照](P67_cpu_algorithm_comparison.md) · [配对区间](P67_reference_distance_results.md)
""")
    return val,decision

def gated_reports(z,cif,decision):
    md('training_configuration',"""
# 条件训练配置｜CPU 门 STOP

如获准入，Seed301 的五个 MLE 臂共用 P17 M1 初始化、同一训练组和双计算槽，16 组/批，AdamW fused，lr 1e−4，β=(.9,.95)，矩阵衰减 .1，梯度裁剪 1，BF16 AMP/FP32 权重。计划 2,000 更新，固定 Step2000 做生成。先保存 0/250/500/1000/1500/2000。训练只可读冻结的 Train groups。Seed301 的本地历史配置和目录搜查无可见碰撞。CPU 门 STOP，因此未生成训练 batch 或权重。P66 初始化 SHA 已复核。

[冻结方案](P67_preregistered_analysis.md) · [历史 Seed 搜索](../source_audit/seed301_scan.txt) · [初始化和输入](../manifests/input_lock.json)
""")
    a=read(P66/'metrics/decision.json')['gpu_hours']
    tt=a['train']*5/12
    zz=a['generate']/18000
    md('training_budget',f"""
# GPU 预算与资源账本

CPU 门未通过，本轮 Benchmark、训练与推理实际共 **0 GPU·h**。预算上限 4 GPU·h。compute-1 的物理 H20 0–3 与 UUID 已通过 NVML 名称查询留档，CUDA 逻辑编号仅在条件放行时才运行验证。本地受限环境的 NVML 查询起初无设备访问，宿主只读查询完成。没有调整其他进程。

仅按 P66 的历史账本把 12 次训练线性折算为 5 次，训练约 {f(tt,3)} GPU·h。按 P66 18,000 请求 GPU 用量线性折算，3,000/5,000 条核心生成约 {f(3000*zz,3)}/{f(5000*zz,3)} GPU·h。外部对照、冷启动和共享波动另计。这些是历史比例参考，不能代替 P67 Benchmark。

{lk('logs/compute-1_resource_readonly.log','compute-1 资源与进程快照')} · [预注册](P67_preregistered_analysis.md)
""")
    md('pilot_training_results',"""
# 单 Seed Pilot｜未获准入

训练任务 0 个，Optimizer Updates 0，GPU 验证 0，生成 checkpoint 0。没有验证 NLL 或训练样本可作训练收益判断。停止由 CPU 引用距离门及工程回环门触发。

[CPU 判据](P67_cpu_gate_decision.md)
""")
    md('generation_protocol',"""
# 条件性正式生成方案

统一使用原 C0/C2、温度 .90、top-k 50、top-p .90、415 token，P66 的 CIF 重构和 90 秒候选超时。锁定 Pilot 主比较 NRLS 对最强简单节点排序，其次对 BFS。统一 300 条/臂/解码，正式揭盲前可依整体预算改变。P0 代理仅探索性。每个失败计入全部生成请求分母。CPU 准入失败，以上条件性方案未进入正式请求抽样或生成 manifest 封存。

[冻结方案](P67_preregistered_analysis.md)
""")
    val=decision['best_simple']
    pending=['原始 MLE','BFS MLE','TLS MLE',f'{NAMES[val]} MLE','NRLS MLE']
    md('generation_results',f"""
# 表三｜单 Seed 生成结果

未执行 GPU Pilot。未执行列使用“—”，分母是 0 个正式请求，不计作零成功率。CIF 验证只重构已有 Validation 序列。

{t(['臂','C0 合理率','C0 新颖唯一率','C2 合理率','C2 合理唯一率','C2 新颖唯一率','几何距离'],[[a,*(['—']*6)] for a in pending])}
[准入结果](P67_cpu_gate_decision.md) · [实际 CPU 回环](P67_cif_reconstruction_equivalence.md)
""")
    md('novelty_diversity_analysis',"""
# 库外新颖性和多样性

继承 P65/P66 的严格训练暴露 1,903 和完整已审计扩展 23,583。两类库定义分开，公开完整作者训练语料仍未知。未执行 Pilot，故无新颖唯一率、几何两两/最近邻距离、角度指纹、簇数或同组成生成对。已存在结构的 CIF 回环可测重编码一致性，不能计入生成新颖性。

[训练暴露参考 SHA](../manifests/input_lock.json) · [P66 库](../../P66_tls_multiseed_replication/reports/P66_reference_library.md)
""")
    md('prediction_analysis',"""
# 预测能力｜未核查

CPU 图证书与实际 Token 距离均已测量。P67 没有教师强制模型前向、训练或自由生成，故没有自己的验证 NLL、U/V Top-1、完整边、长引用、EOS 或分视图泛化结果。P66 模型预测的历史结果不充作 NRLS 的证据。

[机制结果](P67_reference_mechanism_attribution.md) · [P66 预测历史](../../P66_tls_multiseed_replication/reports/P66_event_prediction_results.md)
""")
    md('structure_distribution_analysis',"""
# 自由生成结构分布｜未核查

所有 CPU 重排序对严格保留原元素多重集、节点、完整有向周期边及每图 Token 长度。对已存在 Validation 的 238 个原序/NRLS CIF 重构配对，可核查求解敏感性。缺少正式生成，模型的组成、周期图复现、重复率、度数分层及谱系新颖性均待独立证据。

[CIF 敏感性](P67_cif_reconstruction_equivalence.md) · [逐分割 CPU 证书](../graph_mapping/)
""")
    ctab=[]
    for m in METHODS:
        r=[q for q in z['rows'] if q['method']==m and q['role']=='all']
        s=sum(q['sort_s']+q['encode_s'] for q in r)
        ctab.append([NAMES[m],f(s,4),0,0,
            '共享 CIF 配对账本' if m in ('B0','B5') else '—','—'])
    md('compute_efficiency',f"""
# 表四｜实测 CPU 与 GPU 用量

CPU 排序时间为全部 2,323 个结构的方法特有排序与编码调用累计墙秒，可能含进程被抢占以及 TLS/NRLS 的交换日志和原优化器复跑校验。共享图构建未计入每方法列。Parser 与图证据的总体计时在运行日志。CPU 原序/NRLS 的 476 次配对重构共 {f(cif['elapsed'],1)} 秒墙钟，28 个 Worker。其他臂未执行实际几何重构。由于 GPU Pilot 未启动，新颖结构吞吐及端到端收益均未测。

{t(['方法','CPU 排序/编码累计秒','训练 GPU·h','推理 GPU·h','重构 CPU','新颖/分钟'],ctab)}
{lk('logs/cpu_certification.log')} · {lk('metrics/cif_receipt.json')}
""")

def final_report(z,cif,decision):
    base=decision['best_simple'];g=decision['gate'];p=z['primary'];s=cif['counts']
    ans=[
        '允许在现有节点可寻址范围内使用任意双射，并同步改声明块和端点。约束涵盖现有 0–19 词表和 C2。',
        '会。同一原节点随声明排列移动，一个 declaration 刚好一个 Token。',
        '需要。测得覆盖、多重边、自环、U/V 全部同步保持。',
        '完全保持。每条原有向边对照同一个轴和电压向量。原生翻边规范同时变换符号。',
        '能。验证集由 66.4178 降至 65.3955 Token（1.539%），且为精确下界。',
        'RCM 低于原序，仍高于 Degree，验证均值 65.9363 Token。',
        '固定声明及边长时，边重排保持全部 U/V 位置和，因而均距守恒。',
        '对原序可同时缩短两项。相对 Degree 只缩短事件 J，均距无增益。',
        f'均距差 {f(p["mean_delta"],4)}，P95 差 {f(p["p95_delta"],2)}，长引用差 {f(p["p128_pp_delta"],4)} pp，未过预设门。',
        '全部 2,323 个图 × 9 视图通过原生周期图等价。',
        f"仅 {s['MATCH']}/238 组几何双向匹配，{s['DIFFERENT']} 组共同成功但不匹配，{s['ONE_FAILED']} 组单侧失败。",
        '所有已有认证视图均通过 Parser/C2。自由生成端合法率未评。',
        '离线图只用于既有结构的规则审计，三分割隔离。实际生成未启动。',
        '未核查，CPU 门失败未训练或跑模型。',
        '未核查。',
        '未核查。',
        '未核查，正式请求 0。',
        '未核查。',
        '无生成样本衡量多样性；同一图的 CIF 已发现数值求解敏感性。',
        '未核查，C0 请求 0。',
        '没有统一新队列比较，P66 外部数字留作历史参考。',
        '实测有 CPU 排序额外耗时，生成效益未测，无法估算净吞吐。',
        '当前目标可分离，NRLS 等价于 Degree 节点解与现有 TLS 边解，未观察到均距增量机制。',
        '不进入三 Seed，CPU 门 STOP。',
        '当前配置证据不足。可将精确下界、边排序与节点代理的机制边界及重构敏感性写入论文。']
    md('final_decision',f"""
# P67 STOP

【已直接核查】平均真实引用距离对简单基线 {NAMES[base]} 的增益为 **0.00%**（完全相等）。P95 未降，≥128 Token 的比例略增。图语义与 C2 校验通过，真实三维回环存在确定的未匹配和单侧失败。CPU 门已阻止 GPU，实耗 **0 GPU·h**。

## 25 个问题

{chr(10).join(f'{i}. {x}' for i,x in enumerate(ans,1))}

[CPU 决定](P67_cpu_gate_decision.md) · [理论下界](P67_reference_distance_objective.md) · [实际 CIF](P67_cif_reconstruction_equivalence.md)
""")
    flat=[r|dict(phase='CPU offsets',gpu_hours=0) for r in z['rows']]
    flat+=[dict(phase='GPU Pilot gated',method='A'+str(i),n_requests=0,gpu_hours=0,status='NOT_RUN_CPU_STOP') for i in range(5)]
    table('reports/P67_experiment_summary.csv',flat)
    (H/'README.md').write_text(f"""# P67｜Node-Reference-aware Locality Serialization

**STOP，0 GPU·h。** 固定词表中，低引用次数节点先声明、高频节点后声明可达到真实 Token 平均引用距离的精确下界。2,323 个结构上，NRLS 与 Degree 的真实引用均值逐组相等。验证集两者均 65.3955 Token，P95 均 213，≥128 比例由 21.0874% 上升至 21.1338%。事件距离改善来自现有 TLS，严格基线的额外引用收益未达到 CPU 门槛。

图等价和原 C2 共 20,907/20,907 通过。真实 CIF 回环 230/238 双向匹配，6 组共同成功但不等价，2 组单侧重构失败。完整证据、失败日志及输入输出哈希均保存。历史 P66 STOP 沿用，P67 不进入 Pilot。

- [最终决定与 25 项回答](reports/P67_final_decision.md) · [CPU 门](reports/P67_cpu_gate_decision.md)
- [引用距离及事件距离表](reports/P67_cpu_algorithm_comparison.md) · [配对统计](reports/P67_reference_distance_results.md) · [理论推导](reports/P67_reference_distance_objective.md)
- [周期图合同](reports/P67_graph_equivalence_contract.md) · [Parser / C2](reports/P67_C2_compatibility.md) · [CIF 配对](reports/P67_cif_reconstruction_equivalence.md)
- [冻结计划](reports/P67_preregistered_analysis.md) · [计算成本](reports/P67_compute_efficiency.md) · [实验汇总 CSV](reports/P67_experiment_summary.csv) · [交付哈希](SHA256SUMS)
""")

def main():
    cpu()
    r=read('metrics/experimental_results.json')
    c=read('metrics/cif_receipt.json')
    assert c['attempts']==476
    assert (H/'logs/unit_tests.log').read_text().rstrip().endswith('OK')
    method_reports(r,read('manifests/input_lock.json'))
    val,d=cpu_reports(r,c)
    gated_reports(r,c,d)
    final_report(r,c,d)
    print('P67 STOP deliverables',len(list((H/'reports').iterdir())),flush=True)

if __name__=='__main__':main()
