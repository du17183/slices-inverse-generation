"""Render the P65 reports from auditable CPU artefacts."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from p65 import *

NAMES=('Frozen','原序 MLE','K2 Step2000','K2 Step1000','Frozen T=1.08','WiSE-FT α=.25')
OLD='../..'
PROXY=read('p0_validation/proxy_summary.json')
END=rows('statistics/formal_endpoints.csv')
PAIR=read('statistics/paired_reaudit.json')
COM=read('composition_analysis/detail.json')
REF=read('reference_library/exposure_summary.json')
GRAPH=read('reference_library/graph_audit_summary.json')
TEMP=rows('temperature_analysis/prefix_temperature_reweighting.csv')
COHORTS={'project_validation':'项目 Validation','project_test':'项目 Test',
         'official_MP20_repeated_formula':'MP-20 官方 Val/Test 同组成库',
         'project_train_same_formula_diagnostic':'项目训练内同组成诊断'}
Q='【已直接核查】'
D='【由数据推断】'
U='【未核查】'

def tab(headers,data):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(map(str,r))+' |' for r in data]])+'\n'

def f(v,d=4):
    return '—' if v is None else f'{float(v):.{d}f}'

def b(v,d=2):
    return '—' if v is None else '['+', '.join(f(x,d) for x in v)+']'

def pc(x):
    return f(100*x,2)+'%' if x is not None else '—'

def fl(arm,de):
    return [r for r in END if r['arm']==arm and r['dec']==de]

def summary(a,d,k):
    x=fl(a,d)
    return mean(float(r[k]) for r in x)

def result(a,d,k):
    return f(summary(a,d,k)/5,2)

def name(s):
    return NAMES[int(s[1])]

def md(file,text):
    path=H/'reports'/f'P65_{file}.md'
    path.write_text(text.strip()+'\n')

def source(path,label=None):
    return f'[{label or path.name}](../../{path.relative_to(E)})'

def out(link,label=None):
    return f'[{label or Path(link).name}](../{link})'

def report_history():
    h=[]
    fields=['novel','hits','joint']
    for a in ARMS:
        h.append([name(a),result(a,'C0','novel'),*[result(a,'C2',k) for k in fields],
            result(a,'C2','unique'),f(summary(a,'C2','mae')),result(a,'C2','union_novel'),result(a,'C2','union_joint')])
    md('historical_result_audit',f"""
# P64 原始请求和结构结果复核

{Q} 3 个来源 × 6 臂 × 2 解码 × 500 个请求 = 18,000 条。每条核对 request ID、Sampling Seed、候选编号、Crystal Group、晶系请求、目标、推理身份、Decoder、原始 Token、SLICES、重建 RNG、首次 EOS 和历史状态。合理结构 JSON 从原证据目录读取并重新匹配，属性值用历史能量减去同组成元素参考能复算。每格选一组 CIF 与 JSON 双向匹配，并对全部存在的 CIF 记 SHA。历史合理唯一、库外唯一、命中、联合产出和合理率 36 格逐项对齐。百分比的分母均为全部请求。{out('statistics/cells','逐请求关联、原文件路径和 SHA')} · {out('statistics/formal_endpoints.csv','36 格统计')} · {source(P64/'manifests/formal_jobs.json','冻结运行规格')}

{tab(['方法','C0 旧库外 %','C2 旧库外 %','C2 命中 %','C2 旧库联合 %','C2 合理唯一 %','C2 可评 MAE','C2 扩展库外 %','C2 扩展库联合 %'],h)}
{Q} P64 封存前后核对通过。原比较仍以 1,903 结构为准。扩展库的作用是检验结论对更多已知结构的敏感性。{out('logs/p64_sha256_before.txt')} · {out('logs/p64_sha256_after.txt')}
""")
    md('evidence_boundary',f"""
# 证据边界与统一指标

| 概念 | 口径与分母 |
| --- | --- |
| 语法、解析、C2 回放、完整 CIF 重建、合理率 | 分别按所有请求统计。完整重建读取原生 SLI2Cry 第三阶段输出。合理性还校验元素计量、有限坐标、周期碰撞、体积与晶格条件数。 |
| 合理唯一、库外合理唯一 | 双向冻结 StructureMatcher，按请求序号首次匹配，同一结构类最多计一次。库外需无已知匹配且该项可判定。 |
| 已知训练库外与扩展库外 | 局部模型可核实训练范围与跨模型的已知库范围分别报告。完整公开上游语料的分母未知。 |
| 组成新颖性、周期图新颖性 | 前者用约分组成，后者以已解析的固定商胞周期电压图作有限定义。二者与三维结构新颖性分别计数。 |
| 几何多样性 | 沿用 P64 等样本结构指纹两两距离、最近邻、独立角度指纹、簇数。组成分布另报。 |
| 有效属性命中、联合产出 | 目标 −1.0、半宽 0.35 eV/atom。失败保留全请求分母。库外合理结构类只要至少一个可评成员命中即计一次。可评子集的命中率和 MAE 另列。 |
| 条件响应 | Pearson、Spearman、拟合斜率及低高目标对比。精确组成重加权后另报支持域及覆盖率。 |
| 效率 | 历史 CUDA Event、物理前向、CPU 重建及匹配耗时分记。端到端采用实际流水线墙钟，跨设备吞吐不直接合并。库外唯一/GPU·h 分母应声明是推理事件时间还是持卡。 |

{D} 两个终点并列报告，分别为每请求库外合理唯一产出和每请求库外合理唯一代理命中产出。标签任务溯源虽有材料 ID 与快照身份，DFT 计算同口径和 P0 训练独立性无法在现有档案认证。可描述解析、重建、输出分布、相对已审计库的新颖性及代理命中。真实 DFT 条件控制、物理稳定性和相对于完整上游训练集的首创性均待独立证据。{source(P64/'reports/P64_preregistered_analysis.md')} · {out('p0_validation/model_identity.json')}
""")

def report_proxy():
    md('P0_architecture_audit',f"""
# P0 架构、输入与身份

{Q} P0 是冻结的 NequIP-OAM-L v0.1 编译 TorchScript 势，SHA256 `{read('p0_validation/model_identity.json')['checkpoint_sha']}`。项目包装器用 ASE 传原子种类、笛卡尔位置、周期晶胞，经邻居图和周期边位移输入等变势。元素映射和几何消息参与总势能计算。部署包可核实这是预训练的原子能量模型。配位通过邻居关系间接进入，空间群未作为显式条件传入。形成能使用
\[
\widehat E_{{f}}(R,L,Z)=[E_{{\mathrm{{NequIP-L}}}}(R,L,Z)-\sum_Z n_Z\mu_Z^{{\mathrm{{MP}}}}]/N.
\]
项目没有再拟合 P0，也没有对输入能量标签做 z-score。P64 通过 NequIP-S 弛豫后的端点使用 L 能量，本轮在已存数据库 CIF 上只做 L CPU 单点，输入分布有差别。原始 EOS 和结构判定未动。{out('p0_validation/model_identity.json','权重和来源 SHA')} · [CPU 形成能计算](../../../scripts/property_proxy.py#L37) · [端点评估](../../../scripts/evaluate.py#L35) · [S/L 后端](../../../repositories/SLICES-v4.0.2/src/slices/relax_backends.py#L396)

{Q} 官方发布披露 OMat24、sAlex、MPtrj。{U} 本地部署权重未附可逐结构比对的上游训练/验证/测试清单、训练曲线或精确 release loss 权重。上游快照、弛豫轨迹与本地 MP-20 可能重叠，无法给出排除证书。项目报告中的留出划分仅证明相对可恢复的本地训练范围隔离。是否主要利用组成由误差和同组成比较解释。 [NequIP OAM-L 模型卡](https://www.nequip.net/models/mir-group/NequIP-OAM-L%3A0.1) · [v0.1 发布归档](https://zenodo.org/records/18775904)
""")
    md('formation_energy_provenance',f"""
# 形成能标签来源

| 字段 | 可认证内容 |
| --- | --- |
| 数据库、版本 | P26 mini 和 SLICES MP-20 固定 Git 快照，另保留原始 MP 材料 ID、源行、CIF SHA 和已归档形成能标量。外部重复组成来自固定 MP-20 Val/Test。 |
| 原始 source revisions | SLICES MP-20 `fe955afc2f5e782dcdff7ae47781ad3fd2a2b3ce`，v4.0.2 mini `94ef8e079b69c37138159805e3c701b8df87a5d7`。 |
| 每原子归一化与晶胞 | 快照字段为 formation_energy_per_atom 或 formation_energy（归档字段单位 eV/atom），CIF SHA、原子数量和约分组逐行保留。P0 重算除以实际晶胞原子数。 |
| 能量零点 | P0 明确使用封存 chemPotMP.json。快照标签的逐任务元素参考能、修正项未核查。 |
| DFT Task ID、计算程序、泛函、赝势、+U、修正 | 未核查，材料 ID 可定位材料，但任务 ID 与最终计算结构的对应未闭合。 |
| 优化阶段 | 快照 CIF 对应存档标签。P64 是 S 后端生成端点，L 给出代理值。外部与项目快照分开报告，未认证 DFT 方法等同。 |

{Q} 逐条记录来源和 `TASK_METHOD_UNVERIFIED`。P42 曾按 CIF SHA 与材料 ID 对账 2,085 行；其任务级方法闭合数为 0。已按同组成三维等价剔除可识别的结构重复，同行标签跨度仍欠可靠计算任务来源。Alex 带隙旧冲突没有并入本形成能分析。{out('p0_validation/holdout_admission.csv')} · {out('p0_validation/proxy_and_baselines.csv')} · {source(P42/'reports/P42_data_provenance_audit.md')} · {source(P26/'reports/P26_data_provenance.csv')}
""")
    perf=[]; bases=[]; rank=[]; hits=[]; bias=[]
    for k,z in PROXY['performance'].items():
        lab=COHORTS[k]
        pp=z['models']['value']
        perf.append([lab,pp['n'],f(pp['mae']),f(pp['rmse']),f(pp['r2']),f(pp['spearman']),f(pp['pearson']),
               b(pp['error_p50_p90_p95'],4),f(pp['bias']),'/'.join(f(z['coverage'][x],3) for x in ('0.5','0.8','0.9'))])
        v=z['structure_gain']
        bases.append([lab,pp['n'],*[f(z['models'][j]['mae']) for j in ('B0','B1','value','B3')],f(v['mean']), b(v['ci'],4)])
        for th,v in PROXY['within'][k].items():
            if v['n_pairs'] or th=='0.1':
                rk=v.get('ranking',{})
                rank.append([lab,th,v['n_groups'],v['n_pairs'],pc(rk.get('mean')),b(rk.get('ci'),3),f(v.get('tau')),f(v.get('spearman')),
                    f(v.get('group_mae',{}).get('P0_center_mae')),f(v.get('pair_abs_gap_error')),f(v.get('composition_only_abs_gap_error')),
                    f(v.get('volume_distance_spearman_pred')),f(v.get('neighbor_min_difference_spearman_pred')),
                    f(v.get('radial_composite_spearman_pred')),f(v.get('angular_spearman_pred'))])
        for v in PROXY['evaluation'][k]:
            if v['target']==-1.0 or v['half']==.35:
                hits.append([lab, f(v['target'],2),f(v['half'],2),v['n'],v.get('fail',0),pc(v['pred_hit']),pc(v['true_hit']),
                  pc(v['precision']),pc(v['recall']),f(v['f1'],3),f"{v['boundary_flip']}/{v['boundary_predicted']}"])
    for r in rows('p0_validation/proxy_subgroups.csv'):
        if r['panel']=='project_test':
            bias.append([r['dimension'],r['stratum'],r['n'],f(r['mae']),f(r['bias'])])
    md('P0_holdout_performance',f"""
# 冻结 P0 在已知本地训练结构隔离后的误差

{Q} 项目验证 238 复用逐行 P28 已保存预测，项目 Test 238 在 CPU 上用冻结 P0 单点。MP-20 官方 Val/Test 联合归档共 18,093 行，按设计只审计有同组成伙伴的组，准入外部 2,502 行，另保留训练内诊断 55 行。本轮 CPU 新计算 2,795 行，准入行 2,978/2,978 都有有限预测。去重与泄漏核对使用 CIF SHA、材料身份、SLICES SHA 与同组成双向几何匹配。准入记录保留 253 重叠或重复、9 单向歧义、143 无可比伙伴，无法推断上游势训练是否从未见过。{out('p0_validation/admission_summary.json')} · {out('p0_validation/local_training_and_calibration_manifest.csv')}

{tab(['队列','n','MAE','RMSE','R²','Spearman','Pearson','绝差 P50/P90/P95','偏差','50/80/90% 实际覆盖'],perf)}
所有误差单位 eV/atom。以 {PROXY['conformal_n']} 行 P28 校准集的绝差构造 50/80/90% 对称分位带。对应半径为 {' / '.join(f(v) for v in PROXY['conformal_radius'].values())}。覆盖与名义比例的差是校准偏差。分位带只在可交换分布中解释。{out('p0_validation/proxy_summary.json')}

## Test 分层
元素在训练折出现比例低于 1% 标记稀有。化学体系按元素集合精确匹配训练折，低 n 只作描述。外部无认证晶系时统计文件保留未知组。验证集和外部的所有分层另存。
{tab(['维度','层','n','MAE','有符号偏差'],bias)}
{out('p0_validation/proxy_subgroups.csv')}
""")
    md('composition_shortcut_analysis',f"""
# 组成捷径与几何增量

{Q} B0 是元素是否出现的 118 维 ExtraTrees，B1 为 118 维元素分数，二者各 256 树、最小叶 2、RNG 25265。B3 优先训练折同组成均值，缺同组成时取 L1 原子分数最近 5 项的均值。P0 使用冻结完整几何。只用 P28 的 {PROXY['model_fit_n']} 个 fit 组拟合传统基线，未用验证或测试选参。采用同一可评行计算 B1−P0 的 MAE，4000 次配对 Cluster Bootstrap，在外部重复组成队列按组成抽样。单位 eV/atom，正差代表 P0 更低误差。

{tab(['队列','n','B0','B1','P0','B3','Δ结构','配对 95% CI'],bases)}
{D} 项目两个本地留出队列支持总体误差增量，外部刻意纳入多晶型的验证子集不支持 P0 绝对 MAE 的优势。P0 在固定组成的相对排序仍有信息，详见排序报告。这两点可同时成立，因为组内相对差抵消了元素参考和绝对零点偏差。外部化学覆盖、标签方法和上游训练均有限制，无法据此量化代理对组成依赖的比例。{out('p0_validation/proxy_and_baselines.csv')} · {out('p0_validation/proxy_summary.json')}
""".replace('煤化学','化学'))
    md('same_composition_ranking',f"""
# 同组成结构排序

{Q} 先排除双向几何等价和单向歧义，再按精确约分组成分组。排序按组等权，临界平局计半，区间由 4000 次组重抽计算。Kendall τ、Spearman 是可定义组的平均，P0 组内 MAE 对每组去均值。另沿用 P38 径向复合指纹和角度指纹比较几何差与能差。B0/B1/B3 组内排序只能并列，组内差预测为 0。下表同时比较体积/原子和最近邻距离变化与 |ΔP0| 的 Spearman。组重抽在全部方向一致时会退化到 100% 的经验区间，不能解释成未来总体无误差。

{tab(['队列','绝差下限','组成组','对数','排序准确率','组重抽 CI','Kendall','Spearman','P0 组中心 MAE','P0 对差 MAE','组成基线对差 MAE','体积关联','邻距关联','径向关联','角度关联'],rank)}
{D} 外部宽域在小标签差上有真实的固定组成排序信号；例如 >0.01 eV/atom 的组等权正确率 95.69%。本地 Val/Test 各自没有同组复本，外部和 P42 诊断合计也没有 >0.10 的对。这里不支持 DFT 方法同口径、对上游的真正独立性和大能差泛化。{out('p0_validation/same_composition_pairs.csv')} · {out('p0_validation/proxy_summary.json')}
""")
    md('proxy_target_hit_reliability',f"""
# P0 窗口命中可靠性

{Q} eV/atom，所有准入结构保留在命中分母。最后一列为预测距窗口边界 ≤0.10 的样本中与快照标签分类不一致的数量。P0 输出点预测，无概率事件合同，Brier 未定义。命中混淆矩阵按队列及 12 个预设目标窗口齐备。{out('p0_validation/proxy_summary.json')}

{tab(['队列','目标','半宽','n','预测失败','代理命中','快照命中','Precision','Recall','F1','边界翻转'],hits)}
{D} 正式半宽 .35 大于项目 MAE .185–.186 和外部 MAE .307，但低于 80% 校准半径 .393。实际上 .35 的边界误差仍不小。P64 低、中、高三目标各自匹配历史 gate 的评估样本为 14、18、46，低目标 MAE .23475，三目标历史门未过。生成候选没有独立 DFT 标签，因此 P64 属性差只能描述 P0。{source(P64/'metrics/proxy_gate.json')} · {source(P64/'reports/P64_property_control.md')}
""")

def report_reference():
    c=REF['counts']; s=REF['model_known']
    rr=[[k,z['source_rows'],z['unique_structure_classes'],z['covered_structure_classes'],pc(z['coverage']),z['unknown']] for k,z in c.items()]
    overlaps=[[k,z['row_intersection'],z['class_intersection']] for k,z in REF['intersections'].items()]
    source_links=' · '.join(source(p) for p in (CA,P27/'data_manifest/B_external_train.csv',P62/'equivalent_views/train.json',P64/'manifests/input_lock.json'))
    md('reference_library_audit',f"""
# 1,903 条参考结构与可恢复训练库

{Q} 按原材料 ID、源行和 CIF SHA 回配，按同约分组成重新完成结构级并集去重。1,903 个监督结构和 21,680 个外部训练结构在此固定匹配口径下无合并重叠。P29/P62/P63/P60 条件阶段的 1,847 是 1,903 的子集，P27/P60 的外部组相同。21,680 行外部构成来自原 MP-20 官方训练快照的可用分组，无标签训练指未以形成能为训练目标。{source_links}

{tab(['档案键','原行','结构类','旧库覆盖结构类','覆盖','未判定'],rr)}
## 交集

{tab(['档案对','身份交集','结构类交集'],overlaps)}
{out('reference_library/reference_manifest.csv')} · {out('reference_library/exposure_summary.json')}
""")
    md('training_exposure_coverage',f"""
# 实际接触范围

{Q} 本地 Frozen 起点是本项目训练的 P14 v4.0.2 eform Seed42 至 P17 M1。P17 配置与 P14 来源记录的 base weight SHA 和 split SHA 一致。P63/P64 核对到 P17 权重身份并复用 P27 锁定的监督子集。覆盖指旧库与相应可核实训练结构的结构类交集，计算仅涵盖能复查的组成和 CIF。{source(E/'baseline_eform_seed42/provenance.json')} · {source(E/'P17_cross_attention/runs/eform/42/M1/config.json')} · {source(P63/'manifests/input_lock.json')}

{tab(['谱系','可核实结构','旧库覆盖','覆盖率'],[[k,v['unique_structure_classes'],v['covered_structure_classes'],pc(v['coverage'])] for k,v in s.items()])}
{U} 公开作者 MatterGPT 完整预训练语料的规模和逐结构清单未得到认证，完整覆盖比例 UNKNOWN。23,583 是项目跨谱系可核实并集。对 P64 比较这属于更广历史库敏感性，不作为其实际训练暴露范围。{out('reference_library/exposure_summary.json')}
""")
    geo=sum(len(x['geometry']) for x in GRAPH['fixtures'])
    ok=sum(sum(x['geometry'].values()) for x in GRAPH['fixtures'])
    pg=sum(len(x['graph']) for x in GRAPH['fixtures'])
    passed=sum(sum(v=='EQUAL' for v in x['graph'].values()) for x in GRAPH['fixtures'])
    md('novelty_definition_audit',f"""
# 字符串、周期图、三维结构的等价与局限

- {Q} 字符串 SHA 统一空白，保留原字符串身份。另记固定节点顺序下原子标签、周期边方向归一后的边多重集。排序可以吸收部分不同序列化。
- {Q} P10 的带色电压图判定分开处理节点置换、边翻转、节点代表整数平移和 GL(3,Z) 晶格变换。对有向 u→v，变换可写成 t′=U t+s_v−s_u；边反向翻转整数向量。WL Hash 只定位候选，然后解节点映射与周期电压一致性。固定商胞、折叠重复边，算法上限无法裁决时保留未知。
- {Q} 三维主判保持原双向 StructureMatcher，ltol=.2、stol=.3、angle_tol=5°，primitive=True、scale=True、attempt_supercell=False，限制同约分组成。CIF 格基、晶胞镜像、平移和原子置换探针通过 {ok}/{geo}，电压图探针通过 {passed}/{pg}。同一电压图可对应不同三维结构，几何等价也可能对应邻居组图差异。
- {Q} 图库解析计数 `{GRAPH['reference_parser']}`，生成图结果 `{GRAPH['results']}`。这个图级口径排除未解析请求和不同商胞表示，未解析不得计作拓扑新颖。

{out('reference_library/graph_lookup.csv')} · {out('reference_library/graph_audit_summary.json','证书、SHA 与探针')} · {source(P62/'reports/P62A_periodic_graph_equivalence.md')} · {source(E/'P30_constrained_curriculum/reports/P30_decoding_novelty_analysis.md')}
""")
    x=[]
    for arm in ARMS:
        for dec in DECS:
            x.append([name(arm),dec,*[result(arm,dec,k) for k in ('unique','novel','eligible_novel','external_novel','union_novel',
                  'supervised_formula_novel','supervised_matched_reqs','external_matched_reqs')]])
    md('novelty_recalculation',f"""
# 18,000 请求的库外产出复算

{Q} 下表率均按 1,500 请求/臂/解码汇总。监督 1,903 与旧库是同一实体，监督可用子集 1,847 另列。外部 21,680 独立列，扩展用其与原库的并集。匹配请求百分比包含重复请求。完整语料未知，该结论严格称“相对已审计库”。各臂绝对数及重配对区间可从机器可读结果复核。

{tab(['方法','解码','合理唯一 %','旧/监督库外 %','1,847 库外 %','外部库外 %','并集库外 %','旧库外组成 %','监督匹配 %','外部匹配 %'],x)}
{D} P64 在更广的数据库中存在确实被匹配的同组成几何等价结构。相同 SLICES、周期图和三维匹配的重叠证据分别保留。扩展不等于证明训练记忆，因为外部队列主要确证的是 P27/P60 训练输入。公开作者语料中是否还有未知等价表示仍未核查。{out('statistics/formal_endpoints.csv')} · {out('statistics/cells','逐请求关系')} · {out('reference_library/graph_lookup.csv')}
""")

def report_effects():
    vals=[]
    for r in TEMP:
        if r['model']=='Frozen' and r['mode'] in ('raw','C0','C2'):
            vals.append([r['mode'],r['prefix_phase'],r['T'],r['n'],*[f(r[k]) for k in ('entropy','top1','EOS','endpoint',
                'periodic_label','support','support_turnover','JS_from_T09')]])
    temp=[]
    for a in ('A0','A4','A2','A3','A5'):
        t=[r for r in rows(P64/'reports/P64_experiment_summary.csv') if r['arm']==a and r['stage']=='formal' and r['decoder']=='C2']
        tt=read('temperature_analysis/logit_sources.json')
        temp.append([name(a),result(a,'C2','reasonable'),result(a,'C2','unique'),result(a,'C2','novel'),
                     result(a,'C2','supervised_matched_reqs'),result(a,'C2','hits'),result(a,'C2','joint'),
                     f(summary(a,'C2','mae')),f(summary(a,'C2','geometry')),f(mean(float(r['tokens'])/500 for r in t),1)])
    md('temperature_effect_attribution',f"""
# Temperature 1.08 的概率改变与生成结果

{Q} 同权重与同冻结请求下，T .90 和 1.08 在 logits/T 后执行相同 C2 掩码及 top-k 50、top-p .90。分析 24 个历史验证上下文、各两份相同 canonical views，预测标签逐位对齐，共 6,066 个 token 位置（含重复）。仅使用原 P63 档案张量，0 次新模型前向。数值为各位置平均，JS 单位 nats。K2 固定前缀反事实也已复算，见全表。{out('temperature_analysis/prefix_temperature_reweighting.csv')} · {out('temperature_analysis/logit_sources.json')}

{tab(['后处理','前缀阶段','T','n','熵','Top-1','EOS','端点概率','周期标签概率','支持数','支持变更','JS'],vals)}
{Q} C2 正式生成，每行 1,500 次原请求，Token 为历史实际消费总数/请求。Frozen 两个温度有正式输出；K2 T1.08 和 WiSE-FT T1.08 缺正式匹配臂，交互 NOT VERIFIED；不同目标的 T1.08 也缺省，无法判断斜率差。

{tab(['方法','合理 %','合理唯一 %','旧库外 %','监督匹配 %','代理命中 %','联合 %','MAE','几何距离','Token/请求'],temp)}
{D} 冻结权重下温度使 C2 新颖产出 +2.60 pp，扩展库仍 +2.53 pp。机制证据支持概率展宽、重复减少和三维合理产出改变，不能归因于模型学习或熵这一个标量。总体代理命中 −1.53 pp、联合 −0.53 pp、MAE +.0220，三个 Seed 置信区间包含零的命中差只构成可能的属性取舍。C0 库外则 −.33 pp。原开发 T0.72/0.90/1.08 另有 300 请求/臂，只可描述，不可并到正式确认。{source(P64/'reports/P64_temperature_control.md')} · {out('statistics/paired_reaudit.json')} · {out('composition_analysis/detail.json','组成分布')}
""")
    v=[]
    for k,z in COM['distribution'].items():
        seed_id,phase,arm,dec=k.split(':')
        if dec!='C2': continue
        top=', '.join(f'{n}:{i}' for n,i in Counter(z['formula']).most_common(3))
        els=', '.join(f'{n}:{i}' for n,i in Counter(z['elements']).most_common(5))
        v.append([seed_id,phase,arm,z['n'],z['n_distinct_formula'], pc(z['frequent_formula']),
                  pc(z['training_formula']),pc(z['matched']),pc(z['geometric_repeats']),top,els])
    md('K2_composition_bias',f"""
# 元素、化学计量、组成记忆及训练复现

{Q} 频繁组成预先以训练库 ≥3 次定义。按已重建且有 P0 的结构行，约分公式、元素出现率、原子总比例和化学体系分别保存。训练匹配使用三维结构身份，重复列是同臂生成结构的匹配，组成一致但结构不同不算训练复现。三种目标的历史档案分开。
{tab(['Seed','队列','臂','可评','不同公式','训练高频组成','训练已见组成','几何训练复现','臂内重复','前三组成','前五元素'],v)}
{D} C2 K2 对 Frozen 的组成分布 JS（自然对数）约 0.620–0.626。K2 训练匹配请求率 6.33%，Frozen 2.73%，MLE 18.27%。这个差异支持组成选择和复现倾向，不能从重复或近重复的出现单独反推模型机制。{out('composition_analysis/detail.json','全部公式/原子比例/元素数量分布')} · {out('reference_library/graph_lookup.csv','图复现')} · {out('statistics/cells','结构复现匹配')}
""")
    rr=[]
    for z in COM['response']:
        rr.append([z['seed'],z['arm'],z['valid_n'], f(z['slope']),f(z['pearson']),f(z['spearman']),
            ' / '.join(pc(x) for x in z['all_hit']),' / '.join(pc(x) for x in z['B1_all_hit']),
            f(z['low_high_formula_JS']),z['n_formula'],f(z['high_minus_low'])])
    md('conditional_generation_audit',f"""
# 三目标条件响应

{Q} 低/中/高目标 −1.35/−1.0/−.65 eV/atom，冻结开发队列各 100 条/臂/Seed。通过同一目标组原始请求配对。有效命中以全部请求为分母，相关和线性斜率限代理可评结构。最后两列为跨三个目标的精确共同组成及同组成内高减低代理差。B1 是同一生成结构只看组成的预测，两个代理各有偏差，绝对命中数不直接解释为同标签准确率。

{tab(['Seed','方法','可评 n','斜率','Pearson','Spearman','P0 命中','B1 命中','低高公式 JS','共同公式','同组成高−低'],rr)}
{D} K2 斜率随 Seed 为 .6431/.5473/.8852，Frozen .7660/.5677/.6975。目标变量改变组成很明显，三目标共同公式极少。P0 同组排序的离线结果无法认证生成端点的条件驱动。T1.08 与 WiSE 没有这三个目标下的可比档案。{out('composition_analysis/condition_response.csv')} · {source(P64/'metrics/condition_response.json','历史代理响应')}
""")
    r=[]
    for z in COM['matched']:
        if z['dec']=='C2':
            r.append([z['seed'],z['contrast'],'结构类' if z['unique'] else '请求',z['n_formula'],z['mass'],pc(z['coverage_left']),pc(z['coverage_right']),
               pc(z['raw_hit_left']-z['raw_hit_right']),pc(z['hit_delta']),b([100*x for x in z['hit_delta_ci']],2) if z['hit_delta_ci'] else '—',
               f(z['P0_value_delta']),f(z['formula'])])
    md('composition_matched_analysis',f"""
# 固定组成的可评价范围

{Q} 同 Seed、同目标、同解码，对精确组成组按 min(n左,n右) 加权。B1 在相同组成对上相减恒为零。组 Bootstrap 4000 次，区间为同组成支持域的敏感性比较。两臂结构类单独去重。命中率这里以各可评子集为分母。
{tab(['Seed','左−右','单位','共有公式','匹配质量','左覆盖','右覆盖','原始差','匹配差','匹配 95% CI pp','P0 值差','公式 JS'],r)}
{D} K2−Frozen 的请求级共同组成仅覆盖两臂约 8–9%，三 Seed 的匹配命中差 −4.27/+3.02/+3.48 pp，区间全包含零。可以怀疑整体命中优势与组成改变有关，缺乏证据断言“主要由组成造成”。生成组成是条件与解码之后的变量，精确匹配改变了估计对象。{out('composition_analysis/composition_matched_effects.csv')} · {out('composition_analysis/formula_matched_pairs.csv')}
""")
    wr=[]
    write('wiseft_analysis/paired_effects.json',{k:v for k,v in PAIR['combined'].items() if k.startswith('A5-')})
    for dec in DECS:
        for a in ('A0','A4','A3','A2','A1'):
            z=PAIR['combined'][f'A5-{a}:{dec}']
            q=z['supervised']
            v=z['union']
            wr.append([dec,name(a),f(q['novel']['delta'],2),b(q['novel']['centered95']),f(q['joint']['delta'],2),
                    b(q['joint']['centered95']),f(q['hits']['delta'],2),f(v['novel']['delta'],2),f(v['joint']['delta'],2),
                    f(summary('A5',dec,'mae')-summary(a,dec,'mae'))])
    md('wiseft_effect_audit',f"""
# WiSE-FT 的独立效应

{Q} A5 与原始权重、提前停止及 T=1.08 在相同请求、冻结解码与参考库下比较。差异均为 A5 减对照，率用 pp，中心化 95% 区间基于三个来源的配对请求组，MAE 点差按各臂可评子集计算。共同可评请求配对误差见 P64。
{tab(['解码','对照','旧库外 Δ','CI','旧联合 Δ','CI','命中 Δ','并集库外 Δ','并集联合 Δ','MAE Δ'],wr)}
{D} 同温度相对冻结的变化可归于改变权重配置，代理联合 +0.27 pp 且区间跨零，扩展库为 −0.07 pp。A5 恢复 K2 后期一部分新颖产出并损失部分联合命中。与升温对照相比 C2 代理命中 +2.40 pp，旧库外 −1.73 pp，联合差不确定。与早停相比联合 −1.13 pp。没有跨终点 Pareto 优势，也没有“权重与温度”的完整因子交叉。保留 P64 条件放行仅用于评价审计的原记录。{source(P64/'reports/P64_property_control.md')} · {out('statistics/paired_reaudit.json')} · {out('composition_analysis/composition_matched_effects.csv')} · {source(P64/'metrics/prefix_distribution.json')}
""")

def report_statistics():
    focus=['A4-A0:C2','A2-A0:C2','A5-A0:C2','A5-A4:C2','A5-A3:C2','A5-A2:C2','A5-A0:C0']
    dat=[]
    for comp in focus:
        for scope in ('supervised','union'):
            for k in ('novel','joint'):
                z=PAIR['combined'][comp][scope][k]
                dat.append([comp,scope,k,f(z['delta'],2),b(z['seeds']),b(z['raw95']),b(z['centered95']),
                  b(z['centered975']),b(z['fixed_catalogue95']),b(z['seed95'])])
    boot_tests=out('logs/resample_regression.log','重传代表/失败分母测试')
    md('statistical_reaudit',f"""
# 请求组配对、集合级去重与三 Seed 区间

{Q} 每 Seed 125 个 Crystal Group、每组四请求。与冻结 bootstrap 完全相同的 RNG、分组顺序和 4,000 次 multinomial 数组。在每次抽样先取诱导结构集，再按请求顺序重建贪心代表：使用事先完整计算的双向匹配关系作为精确缓存。此方法保留非传递性，原代表离开时会重新配对。请求级命中按组抽样重数计，唯一计数每个有效类别只记一次，分母为 500。重算原 36 格点计数和 A5 五组比较×2 解码×3 Seed 的历史 bootstrap 向量。近重复仍按冻结阈值，不以连通分量替代原规则。{out('src/resample65.py','代码')} · {boot_tests}

{Q} 原始百分位区间不居中。新颖唯一抽样会因重复抽取而改变分布，故再报告平移至原观测差的中心化区间及固定目录区间。248/376 请求的无放回等规模辅助区间保留。三 Seed 之间平均点差的双侧 t(2) 区间单列。冻结模型在三个面板共享，所以这并非三个独立冻结模型训练。请求组区间只针对这三组权重。{out('statistics/paired_reaudit.json')}

{tab(['对照','参考范围','终点','点差 pp','逐 Seed pp','重匹配原 95%','重匹配中心 95%','主终点 97.5%','固定目录中心95%','Seed t 95%'],dat)}
{Q} P64 两路主要效果门 +3 pp，双侧族 97.5% 区间下界 >0，另有几何、合理、代理的原冻结护栏。其他模型/温度比较保留为描述性，不从众多路径选显著。{D} 复算支持固定模型上的请求区间。外推至新训练权重时，只有三个 K2 来源且差异远大于请求均值误差。以下所有未额外声明的比较均为探索性。{source(P64/'reports/P64_preregistered_analysis.md')} · {out('statistics/formal_endpoints.csv')}
""")
    data=[]
    for a in ARMS:
        for dec in DECS:
            v=[r for r in rows(P64/'reports/P64_experiment_summary.csv') if r['stage']=='formal' and r['arm']==a and r['decoder']==dec]
            gen=sum(float(r['gpu_event']) for r in v); stream=sum(float(r['stream_wall']) for r in v)
            u=sum(int(r['unique']) for r in v)
            n=sum(int(r['novel']) for r in v)
            data.append([name(a),dec,f(gen,1),f(sum(float(r['recon_cpu']) for r in v),1),f(sum(float(r['matching_s']) for r in v),1),
              sum(int(r['gpu_physical']) for r in v),f(u*60/stream,1),f(n*3600/gen,1),
              f(mean(float(r['geom_pair']) for r in v)),f(mean(float(r['geom_near']) for r in v)),
              f(mean(float(r['geom_angle']) for r in v)),f(mean(float(r['geom_clusters']) for r in v),1)])
    md('effect_size_analysis',f"""
# 实际量级、几何与效率

{Q} P64 NequIP CPU 重建和生成 CUDA Event 源计。匹配耗时为历史条件；本轮重算时间独立记录。GPU 事件秒不等于物理卡总持卡。每分钟唯一用三个面板各自历史流水线秒合计；每 GPU 小时库外唯一只以推理 Event 时间换算，适合这个历史执行设置的描述。几何量是原等规模指纹统计，越大通常越分散，结构簇不是形成能或稳定性。

{tab(['方法','解码','推理GPU秒','重建 CPU秒','匹配秒','物理前向','唯一/分钟','库外唯一/推理GPU·h','几何成对','最近邻','角度','簇数'],data)}
{D} 相对 F，K2 提高代理命中 +7.80 pp、联合 +2.67 pp，同时旧库外 −1.87 pp、几何点估计下降，且 C0 与 C2 方向不同。WiSE 相对 F 的联合 +0.27 pp、新颖 +0.87 pp，均未达到 +3 pp 的实际门槛。Temperature 在冻结模型 C2 增加旧库外 +2.60 pp，同权重下的吞吐或结构收益可进论文作为推理对照。代理结果需保持“代理”限定。{source(P64/'reports/P64_experiment_summary.csv')} · {source(P64/'metrics/resource_ledger.json','原运行持卡单列')} · {out('statistics/paired_reaudit.json')}
""")

def report_decisions():
    md('next_research_ranking',f"""
# 路线排序

| 顺序 | 方向 | 依据与下一道门 |
| --- | --- | --- |
| 1 | TLS 图序列化顺序 | 计算机算法方向，优先申请独立三训练 Seed。P62 C2 TLS/BFS/多视图 MLE = 392/377/371（各 500），BFS 差 +3.00 pp、95% CI [−0.20,3.80]，还未证明比简单 BFS 稳定更好。 |
| 2 | 条件评价合同 | 在独立且任务级同口径标签上验证窗口命中与同组成排序，设计可先做。缺此证据时代理只作辅助，禁止以代理改进决定新网络放行。 |
| 3 | 分布保持式训练 | 仅保留机制和调参对照。没有证明融合可靠胜过固定温度/早停，未来若有微调退化因果证据才考虑 Replay/L2-SP/分层。 |
| 4 | Conditional Transformer VAE | INCONCLUSIVE。需先证明组成与几何可辨识、条件评价可信，以及不同潜变量的独立效应。当前不启动。 |
| 5 | EML、EML+K2 | 保留 P63 STOP，本轮无新证据重启。 |

{D} 若 TLS 获新授权，仅作为第二算法候选复验。相同初始化、数据/视图和相等训练预算，保留 BFS、多视图 MLE 和 K2 强训练对照，以及冻结权重参照，分别用 C0/C2。按后续三级方案，至少三个训练 Seed，每臂每种解码每 Seed 300 请求，优先 500。先写效应和结构 / 吞吐护栏，再锁最大 n。独立重构、双向固定去重、对完整已知参考库的敏感性和组成分布都预注册。TLS 既不由条件代理背书，也不由单 Seed 的 GO 认定。{source(P62/'reports/P62A_decision.md')} · {source(P63/'reports/P63_final_decision.md')} · {source(E/'P46_mtp_k2_replication/reports/P46_decision.md')}
""")
    md('research_decision',f"""
# P65 研究决策｜评价证据 INCONCLUSIVE，TLS 优先申请复验

{D} **真实属性条件控制未确认。** P0 确有几何信息与同组成排序信号。外部绝对误差、窗口误判和上游训练及 DFT 任务身份缺口，限制其为代理。P64 历史结果保留，WiSE-FT 不升级为独立算法，Temperature 留作成熟推理对照。第二个算法候选的最小下一步是 TLS 三训练 Seed 独立复验，BFS 为必须项。当前无训练与生成授权。

## 24 个问题

1. {Q} P0 结构敏感，输入几何、周期图与原子种类，在同组成结构上输出非零差。
2. {D} 不能说主要依赖组成。外部 B1 绝对 MAE 优于 P0 点估计，区间含零，而固定组的相对排序远离随机。
3. {Q} MP-20 同组成的 1,013 组、2,575 对中，小差值排序有可测信号。>0.10 eV/atom 的对为 0。
4. {Q} 项目去重后的 Val/Test MAE .18462/.18608 eV/atom。外部 2,502 行 .30661。相对 P0 上游全训练语料的严格未见 MAE 未核查。
5. {Q} 误差异质，原子数、能量分层及化学体系结果不同。小样本层不作普遍规律。
6. {U} 快照字段与 CIF/MP ID 可追溯。逐任务的泛函、赝势、参考能、修正、弛豫阶段未认证。
7. {Q} P64 半宽 .35 大于三个总体 MAE，低于经验 80% 校准半径 .393。
8. {D} 可做辅助代理。项目 Test precision .703、recall .900，外部 .546/.655，生成端点无独立 DFT 标签。
9. {Q} 覆盖本地冻结监督谱系的 1,903/1,903。对跨谱系 23,583 并集覆盖 8.07%。
10. {U} 公开 MatterGPT 完整上游训练语料及分母 UNKNOWN。
11. {Q} 存在旧库外、扩展库内的结构匹配。对未知上游材料的等价表示仍未知。
12. {D} 温度固定权重改变熵、支持和 EOS 等多个量。C2 增益为采样变化，单一熵指标的因果归因不充分。
13. {D} C2 命中 −1.53 pp、联合 −.53 pp、MAE +.0220，前两项请求区间跨零。其他目标缺运行。
14. {Q} K2 相对 F 的组成 JS 大且训练几何复现更多，组成偏好可测。
15. {D} 组成调整后代理优势未稳定复现。共同组成覆盖 8–9%，不能确定全队列的主要驱动。
16. {Q} 相对 T1.08，WiSE C2 命中高 2.40 pp，旧库外低 1.73 pp，联合差区间跨零。
17. {Q} 相对早停，WiSE C2 旧库外差 −.33 pp，联合 −1.13 pp，未见稳定优势。
18. {D} 默认温度下可识别融合权重改变的净效应，未支持有实际价值的独立收益，融合×温度交互未核查。
19. {Q} 对这组权重，冻结计数及全部历史 A5 bootstrap 向量复现。重匹配区间与固定目录总体接近。新 Seed 泛化只用三个训练来源，置信区间明显更宽。
20. {D} TLS 图序列化顺序，作为尚需独立验证的候选。
21. {D} 是，优先申请三 Seed，需过 BFS 的专项对照和结构护栏。
22. {D} 当前证据不足以启动 Conditional Transformer VAE。
23. {D} 可以继续核对条件响应机制和独立标签。现阶段不新增训练，先查证固定组成是否有可辨识属性变化。
24. {D} 论文可用语法/解析/C2 回放、完整重构、合理唯一、相对审计库的结构/组成/图新颖性、多样性、吞吐和清楚限定的代理变量。独立 DFT 命中、完整预训练语料外新颖性和跨模型泛化未认证。

{out('statistics/paired_reaudit.json')} · {out('p0_validation/proxy_summary.json')} · [路线排序](P65_next_research_ranking.md)
""")

def main():
    cpu()
    report_history()
    report_proxy()
    report_reference()
    report_effects()
    report_statistics()
    report_decisions()
    orig={(r['seed'],r['arm'],r['decoder']):r for r in rows(P64/'reports/P64_experiment_summary.csv') if r['stage']=='formal'}
    merged=[]
    for r in END:
        k=(r['seed'],r['arm'],r['dec'])
        merged.append(r|{x:orig[k][x] for x in ('temperature','target','identity','geom_pair','geom_near','geom_angle','geom_clusters',
            'wall_generation','gpu_event','gpu_physical','tokens','recon_wall','recon_cpu','matching_s','stream_wall')})
    table('reports/P65_experiment_summary.csv',merged)
    print('P65 reports emitted',len(list((H/'reports').iterdir())),flush=True)

if __name__=='__main__':main()
