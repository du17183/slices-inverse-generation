"""Assemble the 31 required P70 deliverables from immutable computational receipts."""
from collections import Counter
import json
from p70 import *


def report(name,title,*paragraphs):
    (H/f'reports/P70_{name}.md').write_text('# '+title+'\n\n'+'\n\n'.join(paragraphs)+'\n')


def grid(names,z):
    return '\n'.join(['| '+' | '.join(names)+' |','| '+' | '.join(['---']*len(names))+' |']
                    +['| '+' | '.join(str(t) for t in a)+' |' for a in z])


def val(x,n=4):
    return '不可估' if x is None else f'{x:.{n}f}'


def ci(d,n=4):
    return '不可估' if d is None else f"[{val(d['p025'],n)}, {val(d['p975'],n)}]"


def pair_table(xs,names,take=0):
    z=xs[:take] if take else xs
    return grid(names,z)


def main():
    res=read('statistics/P30_analysis.json')
    att=read('statistics/admission_decomposition.json')
    leg=read('source_audit/constraint_analysis.json')
    ids=read('source_audit/protocol_identity.json')
    known=read('source_audit/runtime_chain.json')
    proc=read('logs/ingest_receipt.json')
    aux=read('statistics/P66_P68_supporting_evidence.json')
    st=read('statistics/P69_independent_audit.json')
    p69=read(P69/'metrics/statistics.json')
    names=('C0','C2')
    a,b=[res['arms'][x] for x in names]
    s,t=res['point']['C0'],res['point']['C2']
    bdiff=res['boot']['pair']
    crop=res['standardized_cell_size']
    cov=res['exact']
    n=res['matched_n']
    co={x:res['arms'][x]['composition'] for x in names}
    ek=att['exact_success_delta']
    pct=(t['pair']/s['pair']-1)*100
    p0,p1=[next(r for r in read('source_audit/P16_summary.json') if r.get('arm')==x) for x in names]
    docs='[主统计 JSON](../statistics/P30_analysis.json) · [冻结请求与输入哈希](../manifests/input_manifest.json)'
    score=grid(['口径','C0','C2','差值 C2−C0','说明'],
        [('P16仅成功计数',p0['reasonable'],p1['reasonable'],p1['reasonable']-p0['reasonable'],'300 请求/臂，先前队列'),
         ('P30-A合理',a['counts']['reasonable'],b['counts']['reasonable'],b['counts']['reasonable']-a['counts']['reasonable'],'300 请求/臂，重新读出'),
         ('P30-A合理唯一',a['n'],b['n'],b['n']-a['n'],'双向 StructureMatcher'),
         ('P30-A复合距离',val(a['pair']),val(b['pair']),val(b['pair']-a['pair']),'原尺寸再现')])
    report('historical_data_audit','历史证据与口径核对',
        '【已直接核查】101/244 来自 P16，而 0.4512/0.3508 来自 P30-A。两组不能合成一个效应。P30-A 的 600 条完整原始请求和 330 个合理端点在本轮恢复。',
        score,
        'P30-B 是课程训练的独立队列。P66 的 BFS/TLS、P68 的全局 CVAE 和 P69 的固定候选池均保留各自定义。P65 参考库分为监督 1,903 和外部 21,680。',
        '[P16 原结果](../../P16_constraint_validation/reports/P16_independent_validation.md) · [P30-A 原结果](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P30-B](../../P30_constrained_curriculum/reports/P30_C0_C2_generation_results.md)')
    report('protocol_compatibility','P30-A 配对、模型与评价口径',
        f"【已直接核查】{ids['pairs']} 个请求对，三任务各 100。{ids['batches']} 个同 RNG 批，{known['n_checkpoints']} 个 Checkpoint 实际 SHA 对齐，600 个原始 tape 与配置逐条核对。"
        f"字段无不匹配。共同温度 {ids['t']}、top-k {ids['k']}、top-p {ids['p']}、时间窗 {ids['horizon']}，相同目标属性与晶系、Tokenizer、CIF 和 E3 匹配器。",
        'C2 可以改变同一个随机流下生成的轨迹和通过验证的样本构成。只能把效果归于这一整个解码对照。配对本身不固定终态材料。',
        '[配对表](../manifests/P30_request_pairing.csv) · [权重与批次身份](../source_audit/runtime_checkpoint_identity.csv)')
    report('evidence_boundary','数据来源与科学边界',
        score,
        '【已直接核查】P30 合理性沿用原档，不重新生成、不重新优化结构。合理率是全请求口径，距离只在可匹配结构子集上定义。匹配未知、无输出和参考覆盖单列。',
        '【由数据推断】同一组 checkpoint 的请求级区间可以描述提取的历史差异，不能取代跨训练种子确认。P69 成熟策略是在既有池里选取，独立于 P30。P68 的换 z 结果只证明结构可变动。P0 代理不参与本轮根因判定。',
        '[P65 参考谱系](../../P65_evaluation_reliability_audit/reports/P65_reference_library_audit.md)')
    mnames={'pair':'平均两两距离','nearest':'最近邻','angle':'角度平均距离','angle_patterns':'有效角指纹数',
            'graph_classes':'周期图唯一类','cluster_effective':'有效几何簇数','strict':'已知训练库外唯一','near_fraction':'近邻≤0.05'}
    c0,c2=res['clusters']['C0'],res['clusters']['C2']
    tbl=[]
    for k,nm in mnames.items():
        u,v=(c0['effective'],c2['effective']) if k=='cluster_effective' else (a[k],b[k])
        boot=res['boot'][k]
        tbl.append([nm,val(u),val(v),val(v-u),val(boot['point_delta']),ci(boot['centered'])])
    eqgrid=grid(['指标','C0 原尺寸','C2 原尺寸','原始差','等量 C2−C0','配对95%'],tbl)
    report('equal_sample_analysis','样本数量校正',
        f"【由数据推断】每臂 {n} 个合理唯一结构，任务×训练 Seed 配额相同，2000 次条件抽样。"
        f"均值 {s['pair']:.6f}→{t['pair']:.6f}，相对 {pct:+.2f}%。原差在等量后保留。",
        eqgrid,
        f"所有合理端点不去重时两臂 {a['all_reasonable']['n']}／{b['all_reasonable']['n']}，均值 "
        f"{a['all_reasonable']['pair']:.5f}／{b['all_reasonable']['pair']:.5f}。角指纹种类增加与角距离减少可同时发生。"
        '计数和连续簇形状采取不同统计。',
        docs)
    report('sample_size_sensitivity','样本量敏感性',
        grid(['每臂 n','C0中位数','C2中位数','C0条件抽样范围','C2条件抽样范围'],
            [[r['n'],val(r['C0_pair']['median']),val(r['C2_pair']['median']),ci(r['C0_pair']),ci(r['C2_pair'])]
             for r in res['curves']]),
        '【由数据推断】2,000 次全局无放回结果的中位数在可比规模上保持同方向。100/150/200 超出 C0 目录上限，明确不可估。条件于观察目录的抽样范围不能与请求组 bootstrap 置信区间互换。',
        '[科研图与源数据](../figures/sample_size.pdf) · [全部抽样](../statistics/sample_size_sensitivity.csv)')
    report('geometry_statistical_analysis','几何、角度与距离分位',
        grid(['解码','均值','中位','P10','P90','角均距','角指纹种类','近邻中位'],
            [[q,val(v['pair']),val(v['median']),val(v['p10']),val(v['p90']),val(v['angle']),v['angle_patterns'],
                   val(v['nn_median'])] for q,v in zip(names,(a,b),strict=True)]),
        f"【由数据推断】等量差 {bdiff['point_delta']:.6f}，中心化配对 95% {ci(bdiff['centered'])}。"
        f"原始 pair 距离差 {b['pair']-a['pair']:.6f}。同目标属性、晶系和原子数再标准化时，差均值 {crop['delta']['mean']:.6f}，"
        f"条件抽样经验范围 {ci(crop['delta'])}。对实际共同支持作标准化会改变取样对象，范围不可解读为原子数的因果检验。",
        'RDF、元素、每原子体积使用原冻结相似度，见 [距离矩阵](../geometry/frozen_distances.npz) 和 [实体索引](../geometry/catalogue_index.json)。')
    grid_comp=grid(['指标','C0','C2','C2−C0'],
       [[title,val(co['C0'][k]),val(co['C2'][k]),val(co['C2'][k]-co['C0'][k])] for k,title in
        [('types','约分式数'),('entropy','自然对数组成熵'),('effective','有效组成数'),
         ('top10','Top10 占比'),('top20','Top20 占比'),('hhi','组成 HHI'),
         ('rare_coverage','监督库频数为1的已覆盖组成'),('unknown_formula','监督库未见组成'),
         ('repeat_fraction','组成重复率'),('n_atoms_median','晶胞原子数中位')]])
    report('composition_distribution','组成分布与规模',
        grid_comp,
        '【由数据推断】原始成功样本的组成类型数增长，组成集中指标未显示向少数高频式收缩。由于目录规模不同，绝对组成覆盖与 HHI 一并参照等量资源表现。C2 捞回的结构总体原子数更高。约分式不用于抹去晶胞大小。',
        '[目录含元素计量、比例、总原子数与晶胞体积](../geometry/catalogue_index.json)')
    report('same_composition_diversity','严格相同组成内的几何多样性',
        f"【已直接核查】同约分式、条件、目标晶系、晶胞原子数的共有层 {cov['shared']}，"
        f"有资格计算组内距离的共有层 {cov['both_ge2']}。这些共有层共覆盖 C0 {cov['source_structs_C0']}、C2 {cov['source_structs_C2']} 个合理唯一请求。"
        '在现有层内无法估计两臂均包含独立结构对时的效应。',
        grid(['分层','共有层','双方≥2','共同 n','组等权差','组数量加权差'],
            [[nm,w['shared'],w['both_ge2'],w['n_each'],val(w['delta_equal']),val(w['delta_weighted'])]
            for nm,w in [('严格晶胞规模',cov),('仅约分式+条件+晶系',res['formula_only'])]]),
        '【结论】INCONCLUSIVE。没有把公开条件下跨组成的平均 RDF 改变当作同组成几何模式坍塌。',
        '[全部组、成员数与周期图](../composition/strict_strata.json) · [弱口径](../composition/formula_only_strata.json)')
    report('composition_matched_comparison','同组成逐层证据',
        grid(['任务','条件','晶系','约分式','原子数','C0 n','C2 n','C0均距','C2均距','差值','覆盖合格','C0 E2','C2 E2','C0 监督库外','C2 监督库外'],
            [[*q['key'],q['n_C0'],q['n_C2'],val(q.get('C0')),val(q.get('C2')),
              val(q['C2']-q['C0']) if q.get('C0') is not None and q.get('C2') is not None else '不可估',
              q['n_C0']>=2 and q['n_C2']>=2,q['C0_graph_classes'],q['C2_graph_classes'],
              q['C0_out_of_train'],q['C2_out_of_train']] for q in cov['strata']]),
        f"留存请求严格按目标、晶系和原子数标准化，C0/C2 每臂 {int(crop['n']['median'])}。"
        f"这一受限集合的距离差 {crop['delta']['mean']:.6f}，范围 {ci(crop['delta'])}。严格层内对比仍不具共同结构支持。")
    decomposition=grid(['算术分量','C2−C0'],
         [(x,val(y,7)) for x,y in att['mixture'].items()]+[(x,val(y,7)) for x,y in att['component_diff'].items()])
    report('composition_decomposition','整体距离：组成对与录取分层',
        '【由数据推断】先用同约分式对与异组成对重构总距离。midpoint 算术分解拆开配对权重和各组均值变化。'
        '绝大多数是异组成对，平均变化不代表组成效应被单独识别。再将同一个冻结复合指标按 RDF、元素和体积分量拆开。',
        decomposition,
        f"【已直接核查】共同成功 {att['retained']} 对，原 request 层 {att['same_formula']} 对同约分式，"
        f"{att['same_n']} 对同原子数，{att['identical_tapes']} 对完整 Token 一样。共同成功目录差 {ek:.6f}。"
        f"C0 对应失败途径（每个新增 E3 代表对应请求）{att['C0_counterpart_failure']}。"
        f"C2 独有成功 {att['optional_all_reasonable_added']} 条，形成 {att['C2_only_unique']} 个额外合理唯一。"
        '有一条全目录中代表来自另一请求，按实际 E3 归属将代表纳入保留组。混合分解按全目录代表，直接双方成功比较保留各自请求身份。',
        grid(['C2成对分组','对数','比例','平均复合距离','RDF距离'],
           [[r['part'],r['pairs'],val(r['fraction']),val(r['mean']),val(r['rdf'])] for r in att['pairs']]),
        '这项分解诊断直接针对本历史队列的整体差。受限于成功集合选择，不能将组成、尺寸与拓扑分开归因为因果比例。',
        '[配对成功逐条](../geometry/paired_success_endpoints.csv) · [混合与证据](../statistics/admission_decomposition.json)')

    g0,g1=a['graph'],b['graph']
    gt=grid(['图类别/多样性','C0','C2'],[[x,val(g0[x]),val(g1[x])] for x in
            ('n','types','entropy','effective','largest','singleton_share','hhi','top10','top20')])
    report('periodic_graph_diversity','周期电压图覆盖',
        gt,
        f"同口径等量点估计每臂 {n} 个，认证 E2 类为 {s['graph_classes']:.2f}/{t['graph_classes']:.2f}。"
        f"原始请求中完整重复边的合理端点数 C0/C2 {a['normalized_repeat_records']}/{b['normalized_repeat_records']}。"
        '保留原始边多重性清单。TobASCCo/SLICES 的原生重复边去除与固定商胞的 P10 等价测试分开记。不同位移的平行边与自环保留。对节点换序、位移规范和 GL(3,Z) 例证的核验见下。',
        '【已直接核查】P53/P54 原生多重边解析对 330 个端点独立交叉读取，节点标签及有向原始边均一致。P66/P67 的电压图见证用于核对表示约定。',
        '[精确 E2 见证与未知](../periodic_graph/equivalence_pairs.json) · [变换夹具](../periodic_graph/invariance.json) · [P53/P54 交叉核对](../periodic_graph/P53_P54_native_crosscheck.csv)')
    gtkeys=('same_formula_same_graph','same_formula_different_graph','same_formula_unknown_graph','different_formula')
    partitions=grid(['结构对类别','C0对数','C2对数','C0不同结构数','C2不同结构数','C0几何平均','C2几何平均',
                      'C0图距离','C2图距离','C0 E3训练匹配/结构','C2 E3训练匹配/结构'],
        [[k,a['d_geometry'][k]['pair_count'],b['d_geometry'][k]['pair_count'],a['d_geometry'][k]['n_structures'],
          b['d_geometry'][k]['n_structures'],val(a['d_geometry'][k]['mean']),val(b['d_geometry'][k]['mean']),
          val(a['d_geometry'][k]['graph_distance']),val(b['d_geometry'][k]['graph_distance']),
          *[f"{z['matched_training']}/{z['n_structures']}" if z['n_structures'] else '不可估'
            for z in (a['d_geometry'][k],b['d_geometry'][k])]] for k in gtkeys])
    report('topology_geometry_decomposition','周期拓扑与三维几何分层',
        partitions,
        'E2 距离为经认证的二元差异，未知不作为拓扑相异。所有成对结构有共享实体依赖。表格是分层描述。'
        '两臂均缺少支持同拓扑几何比较的结构对。相同组成且 E2 不同的每臂结构太少，且不是同一组组成。',
        docs)
    paired=rows('geometry/paired_success_endpoints.csv')
    same_e2_diff_e3=[q for q in paired if q['e2']=='1' and q['e3']=='False' and q['e3_unknown']=='False']
    report('same_graph_geometry_variation','同图三维构型变化',
        f"【已直接核查】合理唯一目录内，同组成同 E2 的不同 E3 对数 C0/C2 "
        f"{a['d_geometry']['same_graph_different_E3']['pair_count']}/{b['d_geometry']['same_graph_different_E3']['pair_count']}。"
        f"配对请求双成功的跨臂比较中，认证 E2 相同 {att['E2']}，认证 E3 相同 {att['E3']}，"
        f"同 E2 但不同 E3 {len(same_e2_diff_e3)}。"
        '现有两臂都无同一拓扑内反复产生独立几何的样本，不能判定同拓扑几何是否收缩。',
        '[P67 既有同图不同重构边界](../../P67_node_reference_aware_serialization/reports/P67_cif_reconstruction_equivalence.md)')
    report('graph_novelty_analysis','E2 匹配与三维库外',
        grid(['口径','C0','C2'],
           [['已知监督 E2 命中',a['graph_ref_matches'].get('supervised',0),b['graph_ref_matches'].get('supervised',0)],
            ['外部谱系 E2 命中',a['graph_ref_matches'].get('external',0),b['graph_ref_matches'].get('external',0)],
            ['合理且唯一 E3',a['n'],b['n']],['相对旧监督库 E3 库外唯一',a['strict'],b['strict']],
            ['相对 23,583 扩展档案 E3 库外唯一',a['expanded'],b['expanded']]]),
        '【已直接核查】1,903 个已知监督暴露与 21,680 个外部数据谱系引用分开。E2 层依赖可解析的参考图、相同商胞及完整认证，候选参考的解析异常在实体详情中保留。'
        '没有检索到图匹配仅指所查固定表示及档案范围。扩展库不是完整历史训练集。',
        f"合理唯一目录中参考 E3 匹配未决数为 {a['reference_unresolved']}/{b['reference_unresolved']}。每条 E2/E3 参考和未知状态均保留。",
        '[端点逐条参考匹配状态](../geometry/catalogue_index.json)')
    compkl=['types','largest','entropy','effective','singleton_share','rare_clusters','gini','hhi','nearest_other_cluster']
    cr=grid(['范围','指标','C0','C2'],[[tag,k,val(res[tag]['C0'][k]),val(res[tag]['C2'][k])]
       for tag in ('clusters','clusters_equal') for k in compkl])
    report('structure_cluster_analysis','共同指纹空间内的几何簇',
        cr,
        f"统一完整链接阈值 .20 的代表性等量抽样中，共有 {res['clusters_equal']['shared']} 簇，"
        f"C0 独有 {res['clusters_equal']['C0_only']}，C2 独有 {res['clusters_equal']['C2_only']}。"
        '阈值敏感性 .15/.25、合并占据向量、固定原子组成与认证拓扑类别分开保留。',
        '[簇分配](../clustering/partitions.json) · [全部重抽簇统计](../statistics/paired_bootstrap.csv)')
    report('distribution_concentration','分布集中与模式覆盖',
        f"等量有效几何簇 {s['cluster_effective']:.2f}→{t['cluster_effective']:.2f}，差的 95% "
        f"{ci(res['boot']['cluster_effective']['centered'],2)}。此结果支持冻结指纹空间的几何集中，"
        '不能直接将几何簇解释为周期图同构或材料组成类。',
        grid(['阈值','C0簇','C2簇','共有','C0独有','C2独有'],
           [[t,r['C0']['types'],r['C2']['types'],r['shared'],r['C0_only'],r['C2_only']]
            for t,r in res['sensitivity'].items()]),
        grid(['覆盖指标（全目录）','C0','C2'],
           [['几何簇数',res['clusters']['C0']['types'],res['clusters']['C2']['types']],
            ['认证图类数',a['graph']['types'],b['graph']['types']],
            *[[k,val(res['clusters']['C0'][k]),val(res['clusters']['C2'][k])] for k in
             ('largest','entropy','effective','singleton_share')],
            ['最近邻距离',val(a['nearest']),val(b['nearest'])],
            ['合理结构严格重复率',val(a['duplicate_rate']),val(b['duplicate_rate'])]]),
        'P66 的 BFS/TLS 样本统计另列，每个生成单元用到的合理分母和 J ratio 与距离相关均可重建。',
        '[P66 三 seed 统计](../statistics/P66_BFS_TLS_description.csv)')
    report('nearest_neighbor_analysis','最近邻与近重复',
        grid(['指标','C0','C2'],
           [[k,val(a[k]),val(b[k])] for k in ('nearest','nn_median','nn_p10','nn_p90','near_fraction','duplicate_rate')]),
        f"等量后近邻距离差 {res['boot']['nearest']['point_delta']:.5f}，配对 95% "
        f"{ci(res['boot']['nearest']['centered'])}。阈值 .05 的近邻占比等量差 "
        f"{res['boot']['near_fraction']['point_delta']:.5f}，95% {ci(res['boot']['near_fraction']['centered'])}。"
        '【由数据推断】全量最近邻变小的一部分来自更密的检索目录，等量后未确立近重复率升高。以 StructureMatcher 计的真实重复仅一条 C2 请求。')
    legality_reports(leg)
    selector_reports(st,p69)
    report('equal_sample_bootstrap','请求组配对 Bootstrap',
        f"【已直接核查】任务×训练 Seed 层内从每层三批以放回抽样，共 2,000 次。每次以出现的原请求还原可读几何，"
        f"双向贪心去重，再两臂等量。每次共有 n 中位 {res['bootstrap_n']['median']:.0f}，经验范围 {ci(res['bootstrap_n'],0)}。"
        '在原目录取 2000 次任务×权重约束的抽样估计点值。raw 与 centered 区间同时保存。',
        grid(['指标','点差','原始95%','中心化95%'],
           [[k,val(v['point_delta']),ci(v['bootstrap']),ci(v['centered'])] for k,v in res['boot'].items()
            if 'point_delta' in v]),
        f"严格同组成达到覆盖的 draws 为 {res['boot']['composition_match_coverage']['eligible']}/2,000，"
        '没有构造该条件效应的 CI。结构对从未作为独立观测参与抽样。',
        '[完整分布](../statistics/paired_bootstrap.csv) · [配对组 RNG 轨迹](../statistics/bootstrap_blocks.json)')
    report('missing_data_analysis','缺失与失败留痕',
        grid(['阶段','C0','C2'],[['全请求',a['requests'],b['requests']],
            *[[k,a['counts'][k],b['counts'][k]] for k in a['counts']],
            ['可比几何（全部合理）',a['all_reasonable']['n'],b['all_reasonable']['n']],
            ['可比几何（双向唯一）',a['n'],b['n']]]),
        f"复核几何的覆盖以全部请求为分母：C0 {a['all_reasonable']['n']}/{a['requests']}，C2 {b['all_reasonable']['n']}/{b['requests']}。"
        f"未纳入几何的原状态 C0 {a['missing']}，C2 {b['missing']}。读取及指纹观察异常 {proc['errors']}。"
        'StructureMatcher 的未判定成对结果和参考匹配边界单列。P69 一个原重构超时沿用原分母，未经替代或重跑。',
        '[P30 逐请求目录](../structures/P30_response_records.json) · [E3 逐对](../structures/structure_matcher.csv)')
    report('causal_evidence_boundary','可识别和未识别的问题',
        f"C2 与 C0 的整体合理性、原路径和冻结距离对照可比。两臂使用同模型、请求组、条件和后端。"
        f"共同成功等价目录的点差 {ek:.5f}。这是按结果选出的子集，不能当作随机中介分析或所有请求的纯 C2 效应。",
        'P66 BFS/TLS 与结构局部性的相关是辅助，P68 换 z 仍可能得到不同 E3，且其同组成效应区间不支持提升。P69 只改同池选择，三队列不并入 P30。',
        '复合指纹中的 RDF 变化可直接核对。因果层面的组成、原子数、周期图、晶格与位置都可能协变。无法将 C2 内部约束分摊成单独因果百分比。')
    recommendations()
    final_report(res,att,leg,st,p69,pct)
    tab=[]
    for arm,z in res['arms'].items():
        tab.append(dict(cohort='P30-A',arm=arm,requests=z['requests'],reasonable=z['counts']['reasonable'],
          unique=z['n'],strict=z['strict'],expanded=z['expanded'],pair_original=z['pair'],
          pair_equal=res['point'][arm]['pair'],nearest_equal=res['point'][arm]['nearest'],
          comps=z['composition']['types'],E2=z['graph']['types'],matched_eligible_strata=cov['both_ge2']))
    for m,z in st['methods'].items():
        tab.append(dict(cohort='P69 separate',arm=m,requests=500,unique=z['unique'],strict=z['strict'],
                        expanded=z['expanded'],pair_original=z['geometry']['pair'],comps=z['comp']['types'],
                        cost_s=z['cost']['service_s']))
    table('reports/P70_experiment_summary.csv',tab)
    (H/'README.md').write_text(
      "# P70 C2 多样性回溯审计\n\n"
      f"**整体几何下降已复现，组成／拓扑／同拓扑几何归因仍为 INCONCLUSIVE。** "
      f"等量每臂 {n} 个时 P30-A 几何距离 {s['pair']:.6f}→{t['pair']:.6f}，"
      f"两臂共同成功的 83 个请求差 {ek:.6f}。C2 额外纳入 {att['C2_only_unique']} 个合理唯一结构，"
      "加入后使整体形状距离分布更集中。严格同组成没有两臂均≥2的层。\n\n"
      "在 compute-1 CPU 完成，GPU·h=0。P16 的 101/244 与 P30-A 的 83/247 分开。P69 固定候选池独立审计。\n\n"
      "CPU 复算入口为 `bash configs/reproduce_cpu.sh`，仅在新实验目录写入派生结果。\n\n"
      "[最终裁决和25项回答](reports/P70_final_decision.md) · [端点构成与数值分解](reports/P70_composition_decomposition.md) · "
      "[图](figures/sample_size.pdf) · [CSV](reports/P70_experiment_summary.csv) · [文件哈希](SHA256SUMS)\n")


def legality_reports(leg):
    calls=leg['fail_summary']
    failure_rows=[]
    for arm in ('C0','C2'):
        counts=Counter()
        for k,v in calls.items():
            if k.startswith(arm+':'):
                counts.update(v['violations'])
        failure_rows.extend([arm,k,v] for k,v in sorted(counts.items(),key=lambda x:-x[1]))
    report('constraint_activation_analysis','逐位置合法集合与触发位置',
        f"【已直接核查】以历史序列前缀重建 C2 的合法集合。P69 存档合法掩码与再计算逐位置一致，核对 {leg['verified_P69_tapes']} 条 draw 0 序列。"
        'C0 重放在首个不允许 token 处截断。C2 有 6 个合法前缀跑到末尾但缺 EOS。重放只读取 token 和已有日志。',
        grid(['臂','重放首次违规','请求数'],failure_rows),
        grid(['臂','任务','位置','前缀数','合法数中位','合法占比均值','剩余减闭合代理中位'],
             [[q['arm'],q['task'],q['phase'],q['count']['n'],val(q['count']['median'],0),
               val(q['mean_vocab_fraction']),val(q['remaining_minus_cover_proxy']['median'],0)] for q in leg['stages']]),
        '完整原始 logit 向量、blocked token 概率质量、反事实备选熵均为未核查。top-1 是否被屏蔽采用历史计数，不能替代概率和。',
        '[逐位置重放](../source_audit/P30_prefix_mask_replay.jsonl.gz) · [首个违规和 EOS](../source_audit/first_violation_per_request.csv)')
    report('legality_diversity_relationship','合法集合与几何覆盖的描述性关系',
        '【已直接核查】冻结 C2 合法集合大小按轨迹取均值，与达到合理性门后的全目录均距和最近邻距离做 Spearman 相关。'
        '【由数据推断】按任务及晶胞原子数分组后有异质性。边相位序列长度、剩余节点和合法集合存在机械关系，观测结果受终点成功条件及组成和晶胞大小影响。',
        grid(['任务','原子数','n','与全目录距离 ρ','与最近邻距离 ρ','与 E2 频数 ρ'],
          [[x['task'],x['atoms'],x['n'],val(x['rho_global_distance']),val(x['rho_nearest_distance']),
            val(x['rho_E2_family_frequency'])] for x in leg['associations']]),
        'E2 家族频率在此口径没有有效变异。保留不可估标记。',
        '[分层相关 CSV](../statistics/legal_size_association.csv)')
    report('constraint_stage_attribution','C2 组成约束的逐段归因边界',
        '【已直接核查】复读六臂历史输出。C1 约束提前 EOS，N1 限制 20 节点，N2 组合上限和覆盖预算，'
        'C2 另有前缀词类、实际端点可寻址、周期像与闭合条件，C3 在 C2 上增加原生图终止门。它们是历史政策组合。'
        'N2 到 C2 同时改变多个 token 的合法性，一次改动还会改变以后遇到的前缀。',
        grid(['臂','全请求','合理','唯一','提前EOS','EOS屏蔽次数','top-1 被拒次数','原尺度均距'],
           [[k,q['requests'],q['reasonable'],q['unique'],q['early'],q['eos_rejected'],q['n_blocked'],
             val(q['structural_distance'],5)] for k,q in leg['ablation'].items()]),
        '【由数据推断】覆盖和可寻址问题是重要工程入口。归因某一个约束必须有配对、独立干预并在同一终点门下检查结构层指标。'
        '现有六臂和 C0 首次违规位置不足以定位几何集中出现在词法、端点、周期像或结束阶段中的哪一个。',
        '[P30历史源索引](../source_audit/runtime_chain.json) · [阶段及六臂逐项统计](../source_audit/constraint_analysis.json)')


def interval_list(values):
    return '不可估' if values is None else f'[{values[0]:.5f}, {values[1]:.5f}]'


def selector_reports(st,p69):
    m=st['methods']
    comparisons=p69['contrasts']
    def g(k):
        x=comparisons[k]['geometry']
        return f"{x['delta']:+.5f}，95% {interval_list(x['centered95'])}"
    report('P69_selection_attribution','P69 固定池选择与生成分布',
        '【已直接核查】R0–R4 共同使用 C2 的 2,000 个已生成请求，合理结构池 E3 去重后为 1,727。'
        'R0 随机，R1 按似然，R2 MMR，R3 DPP，R4 FPS。A1 是同一池的 draw 0，每槽仅一个请求，无选择，按单请求部署成本比较。'
        '原证据的 4,000 次请求组区间照录。每种选择按已选 500 槽位统计。',
        f"全池合理 {st['pool']['reasonable']}/2,000，严格库外 {st['pool']['strict']}，扩展库外 {st['pool']['expanded']}。"
        f"全池 E3 去重后的原口径几何距离 {st['pool']['geometry']['pair']:.5f}，完整链接几何簇 {st['pool_measures']['types']}。",
        grid(['策略','E3唯一数','目录均距','选中平均 logp','未入选平均 logp','距固定池均值','固定池簇覆盖','最大簇比例'],
             [[k,x['unique'],val(x['geometry']['pair'],5),val(x['likelihood']['mean']),
               val(x['omitted_likelihood']['mean']),val(x['pool_distance']['mean']),
               x['pool_clusters']['types'],val(x['pool_clusters']['largest'])] for k,x in m.items()]),
        f"MMR 相对于只用似然 {g('R2/C2−R1/C2')}。DPP 相对于 MMR {g('R3/C2−R2/C2')}。"
        f"FPS 相对于随机 {g('R4/C2−R0/C2')}。"
        'MMR 选中者的似然均值低于 R1，但高于随机和本策略未选集合。DPP 和 MMR 都覆盖 313 个相同定义的簇数，DPP 最大簇占比 1.60%，MMR 为 1.20%。'
        'FPS 较随机选择离固定池更远的结构，覆盖最多的固定池几何簇。R1 固定池簇覆盖 260，低于三个多样性策略。'
        '【由数据推断】DPP 点差为正但证据不足以给出稳定优胜。集合几何结果直接受选择影响，冻结模型分布保持原样。',
        '[选中记录与未选分组](../statistics/P69_selected_structure_detail.csv) · [共同池标识及来源](../statistics/P69_independent_audit.json)')
    t=comparisons['R2/C2−R1/C2']['exact_composition']
    overlaps=rows('statistics/P69_selection_overlap.csv')
    report('selection_composition_analysis','P69 选择与组成、参考库覆盖',
        grid(['策略','组成种数','HHI','几何簇覆盖','监督库匹配','外库匹配','联合库匹配','严格库外','扩展库外'],
             [[k,x['comp']['types'],val(x['comp']['hhi'],6),x['pool_clusters']['types'],x['supervised_matches'],
               x['external_matches'],x['union_matches'],x['strict'],x['expanded']] for k,x in m.items()]),
        f"【已直接核查】MMR−似然的严格同组成仅 {t['count']} 层、每臂 {t['n_each']} 个，未达有效推断门槛。"
        '重合结构导致这些有限层的观测差为零，无法用它推断组成条件下仍有收益或无收益。'
        '历史 CADD 的 27 个严格配对来自独立请求对比，不能并入同池 MMR 的分层样本量。',
        grid(['两策略','共同池 E3 交集','共同选中请求','严格同条件/组成/大小的有效层','等量每臂总数'],
             [[f"{x['a']} / {x['b']}",x['overlap_pool_E3'],'无池选取' if x['b']=='A1' else x['selected_slot_matches'],x['eligible_strata'],x['n_each']]
              for x in overlaps]),
        '【由数据推断】随机扩展库外 490 的点优势可由联合参考库命中少解释。其唯一数 498，联合库内 8。'
        'MMR、DPP、FPS 命中的联合库数为 22、15、17。严格库外的 FPS 498 反而高于随机 495。'
        '新颖性取决于参考库，现有结果无法建立几何覆盖与新颖性的普遍负关系。',
        '[选取重叠明细](../statistics/P69_selection_overlap.csv) · [按条件和精确晶胞组成分层](../composition/P69_common_support.csv) · [各方法组成频数](../composition/P69_selected_exact_formula.csv) · [冻结参考库](../manifests/reference_library.csv)')
    report('selection_efficiency_analysis','P69 端到端成本与选择效率',
        '【已直接核查】均为读取 P69 已记账用时。固定池的候选生产及重构成本计入每个策略的完整部署价格。'
        '同一服务池成本只记一次。A1 抽用池内 draw 0，未额外生成。累计 worker CPU 时间另列，墙钟采用 P69 原标准化账本。',
        grid(['策略','请求','GPU墙秒','重构累计CPU秒','选择秒','端到端墙秒','严格库外/分钟','扩展库外/分钟'],
             [[k,x['cost']['raw_request_count'],val(x['cost']['gpu_wall_s'],2),val(x['cost']['workers_cpu_s'],1),
               val(x['cost']['selection_s'],4),val(x['cost']['service_s'],2),val(x['strict_per_min'],2),
               val(60*x['expanded']/x['cost']['service_s'],2)] for k,x in m.items()]),
        '历史 T1.08 无池后处理主基准为 106.74 严格库外/标准化服务分钟。'
        f"R4 历史约 {m['R4']['strict_per_min']:.2f}，池的 4 倍原请求是这组对照的成本差异。"
        '【由数据推断】几何点数较好无法推导等算力生产率更好。保留 MMR/DPP/FPS 为对照。',
        '[逐策略成本](../statistics/P69_independent_audit.json) · [draw 0 与预算定义](../../P69_constraint_aware_diverse_decoding/reports/P69_candidate_pool_protocol.md) · [P69原裁决](../../P69_constraint_aware_diverse_decoding/reports/P69_final_decision.md)')


def recommendations():
    report('next_research_ranking','多样性研究优先级与启动条件',
        grid(['顺序','方向','当前证据及下一道门','启动判断'],
             [['1','组成与晶胞大小标准化、C2 约束析因','共同成功分布接近，且新增端点更集中。按任务、目标、组成和晶胞大小建立可比覆盖，预先固定合法性门并补独立约束组合。','优先设计，当前数据的严格同组成效应未识别'],
              ['2','周期图模式覆盖','先在同组成、同晶胞大小且有重复结构的层验证 E2 家族数/占比下降，再比较周期图生成。','暂不启动图生成训练'],
              ['3','同 E2 三维几何生成','确认同拓扑多构型在固定 E2 类中有可测损失、并报告不同重构随机性和物理后端。','暂不启动等变生成训练'],
              ['4','质量多样性档案','固定候选预算和全部端到端成本，测试同一个池中合理唯一产量、参考库覆盖和选择稳定性。','可作基线，现有证据不足以将其定为主算法']]),
        '【由数据推断】先保留 C2 合法性收益，并完善用于比较生成分布的共同支持检查。'
        '精确 E2/三维 E3 标签和几何指纹建议沿用。候选方向需要不同干预，各自评估，不以单个复合距离选择网络。',
        '可在拓扑损失有独立证据后比较离散图扩散，几何损失有独立证据后比较晶体几何扩散。'
        '质量多样性方法可作为等预算固定池选择基准。'
        ' [DiGress](https://arxiv.org/abs/2209.14734) · [CDVAE](https://arxiv.org/abs/2110.06197) · [MAP-Elites](https://arxiv.org/abs/1504.04909)')
    report('second_innovation_recommendation','第二核心算法的准入判断',
        '**INCONCLUSIVE。当前差异不足以选择并训练第二核心架构。**',
        '【由数据推断】最有根据的计算机研究问题是识别合法约束让哪些历史失败前缀成为成功端点，'
        '以及在维持合法产率时能否扩展其结构模式覆盖。需要通过受控比较建立结构层证据，'
        '后续再决定研究组成控制、拓扑分布或等变几何。当前观察主要锁定到新增合理端点与几何簇集中。',
        '保留 C2 为第一候选，K2 Parallel MTP 为强训练基线，Frozen MatterGPT + C2 + T1.08 为强推理基线。'
        'MMR/DPP/FPS 作为成熟选择对照。现有证据没有新增第二创新点。')


def final_report(res,att,leg,st,p69,pct):
    a,b=[res['arms'][x] for x in ('C0','C2')]
    c=res['boot']['pair']['centered']
    r=res['standardized_cell_size']
    support=read('statistics/P66_P68_supporting_evidence.json')
    p68=support['P68']
    deltas=[]
    for method in ('BFS','TLS'):
        entries=[d for d in support['P66'] if d['method']==method]
        deltas.append([method,*[val(next(x['pair_distance'] for x in entries if x['seed']==seed and x['decoder']=='C2')-
                                next(x['pair_distance'] for x in entries if x['seed']==seed and x['decoder']=='C0'),5)
                               for seed in (201,202,203)]])
    ranks=grid(['候选根因','证据','是否支持','证据等级'],[
        ['样本数量效应',f"每臂 n={res['matched_n']} 仍有 {pct:.2f}%，95%差值 {ci(c)}。",'不足以解释主差','已直接核查'],
        ['组成分布集中',f"{a['composition']['types']}→{b['composition']['types']} 个经验组成，HHI 下降。严格同组成覆盖不足。",'全目录不支持；条件效应未知','已直接核查'],
        ['周期图拓扑集中',f"全目录 E2 {a['graph']['types']}→{b['graph']['types']}，等量 83/83。",'E2 减少不支持；细粒度模式未知','已直接核查'],
        ['同拓扑几何集中','每臂没有同一认证 E2 下不同且可比 E3 的重复样本。','不可识别','已直接核查'],
        ['结构簇集中','等量有效几何簇约 44.78→34.57。C2 新增合理端点之间平均距离 0.29689。','支持冻结指纹空间集中','已直接核查 / 由数据推断'],
        ['C2特定阶段限制','首个 C0 违规集中在覆盖 EOS、端点、节点上限。没有独立政策交叉及候选分数。','约束阶段可定位，几何效应不可独立归因','已直接核查 / 由数据推断'],
        ['统计口径影响','按同一任务、条件和原子数分层的点差约 −0.00255，最近邻等量区间跨零。','支持估计目标和统计量影响','由数据推断']])
    answers=[
        '是。P30-A 的 300 个槽位逐一配对，训练 checkpoint、采样种子/条件、服务链一致，9 个 checkpoint 的实际文件 SHA 已核对。',
        '101/244 来自 P16。P30-A 是 83/247 合理、83/246 唯一。P30 等量检验证实样本数本身不足以解释均距差，目录密度对最近邻有影响。P16 不套用 P30 的均距。',
        f'存在。每臂 83 个、按任务与训练 seed 等量后下降 {-pct:.2f}%，差 {res["boot"]["pair"]["point_delta"]:.5f}，分组 95% {ci(c)}。',
        f'经验目录从 {a["composition"]["types"]} 扩大到 {b["composition"]["types"]} 个组成。分布效应须结合各臂目录大小和共同支持。',
        '不可估。83 个严格配对层都是每臂 1 条，没有层内成对距离，也没有有效同组成 bootstrap draw。',
        f'全目录不支持。组成 HHI {a["composition"]["hhi"]:.5f}→{b["composition"]["hhi"]:.5f}，未见少数重复式垄断。',
        '认证 E2 全目录和等量覆盖不支持锁定少数精确拓扑。组成条件下的拓扑覆盖和近似拓扑族变化仍不可估。',
        '不可估。两臂各自 E2 类没有跨不同 E3 的同图重复，无法估计该条件几何分布。',
        '有。等量有效几何簇 44.78→34.57，差的 95% 区间 [−17.42, −2.90]。全目录簇 56→94，需同时报告样本量。',
        '没有可靠证据。0/83 与 1/247 是严格重复数量。等量后最近邻及距离≤0.05比例的区间均含零。',
        '没有。全目录 E2 类 83→246，等量 83/83。',
        '可定位历史约束触发的阶段，无法从轨迹回放识别哪个阶段产生了终点距离差。',
        '没有。历史组件组有联合改动，首个屏蔽位置、合法数与终点关系也受结构大小及序列相位影响。',
        '是。MMR、DPP、FPS 在已生成的同一 C2 固定池选择，改变被交付的目录。',
        '尚不能复现。MMR 对高似然同组成只有 3 层、每臂 6 个，无法给区间。',
        '未建立。DPP−MMR 几何点差 +0.00588，95% [−0.00122, 0.01320]。',
        '随机选中 E3 为 498，其中只有 8 个被联合库匹配，所以扩展库外 490。其外库命中 5 个，低于另外三种多样性选择。',
        '无法建立普遍冲突。FPS 的严格库外点数最高，随机扩展库外点数最高。结论随参考库和距离口径变化。',
        '不足。严格同组成和同 E2 的可估层均无。',
        f'可量化目录的近端来源。共同成功的 83 个请求差 {att["exact_success_delta"]:.5f}。C2 新增 163 个唯一结构，其内部距离 0.29689，'
        '带来几何集中。尚未识别产生该变化的具体结构机制。',
        '先验证共同组成和晶胞大小条件下的覆盖及限制因素，随后由 E2 与几何分解选择路线。',
        '不足。待同组成拓扑下降确认再考虑图生成。',
        '不足以将它列为主方法。目前只宜保留等预算固定池选择对照。',
        '不足。需要在 E2 固定时观测几何变化及足够重复结构。',
        '目前不定第二核心算法。优先研究合法性约束如何改变新增成功端点的结构模式覆盖，再做架构选型。']
    report('final_decision','P70 最终裁决及 25 项回答',
        '**按任务 H1–H6 的标准，结论归入 H6（INCONCLUSIVE）。整体等量几何差已复现，可以量化 C2 新增端点造成的目录集中，但还无法定位具体生成机制。**',
        f"【已直接核查】同一 P30-A 的 300 个配对请求，合理率 83/300 → 247/300（+54.67 pp），去重 83→246。"
        f"原目录距离 {a['pair']:.6f}→{b['pair']:.6f}。等量后相对 {pct:.2f}%。P16 计数 101/244 单列。",
        '【由数据推断】当前最强解释是目录成员发生变化：C2 把 C0 未通过的许多请求转成合格端点。'
        '共同成功端点的分布很接近，而新增端点彼此更近。结构大小标准化后点差接近零，'
        '该条件比较在成功端点中重新取样，无法证实大小、组成、图拓扑或三维坐标的独立因果份额。'
        '原冻结距离差的 96.8% 落在加权 RDF 分量，这是数值分解。',
        ranks,
        '### 独立辅助队列\n\n【已直接核查】下表为 P66 原目录均距差 C2−C0，BFS 和 TLS 均复读，跨训练 seed 的原目录差只作方向核对。'
        'E2 类数与合理唯一数一致。各臂目录规模不同，P66 不并入 P30 等量统计。',
        grid(['P66','201','202','203'],deltas),
        f"P68 固定条件交换潜码，{p68['latent_counterfactual']['e3']['DISTINCT']}/"
        f"{p68['latent_counterfactual']['pair_readout']} 个可比端点 E3 不同。严格同组成有 "
        f"{p68['paired_conditioned']['count']} 层、每臂 {p68['paired_conditioned']['n_each']} 个，"
        f"几何差 {p68['paired_conditioned']['delta']:.6f}，历史中心化 95% "
        f"{interval_list(p68['paired_conditioned']['centered95'])}。"
        '【由数据推断】潜码能改变生成结果，但未证明能提高同组成的几何覆盖。',
        '### 25 项回答\n\n'+'\n\n'.join(f'{i}. {x}' for i,x in enumerate(answers,1)),
        '### 资源边界\n\n在 compute-1 使用 CPU 读取、校验、匹配、计算和绘图，GPU·h=0，模型前向为 0。未生成、训练、重构或弛豫新端点。保留历史失败。'
        '全部新增结构文件是历史输入的校验拷贝。统计结果适用于已存固定 checkpoint 与请求，不形成新训练种子结论。',
        '[请求与输入身份](../manifests/input_manifest.json) · [六臂回溯](P70_constraint_stage_attribution.md) · '
        '[端点构成与数值分解](P70_composition_decomposition.md) · [P69 独立选择](P70_P69_selection_attribution.md) · [核验总表](P70_experiment_summary.csv)')


if __name__=='__main__':
    main()
