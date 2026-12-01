"""Assemble all named P72 reports from the verified archive computations."""
import json
from common72 import *


def fmt(x,d=4):
    if x is None:return '不可估'
    if isinstance(x,(str,int)):return str(x)
    return f'{x:.{d}f}'

def interval(x):
    if not x or x.get('low') is None:return '不可估'
    return f"[{fmt(x['low'])}, {fmt(x['high'])}]"

def ci(x):
    if x is None:return '不可估'
    return '['+', '.join(fmt(e) for e in x)+']'

def grid(names,records):
    all_=[names,['---']*len(names),*records]
    return '\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in all_)

def report(file,title,*body):
    (H/f'reports/P72_{file}.md').write_text('# '+title+'\n\n'+'\n\n'.join(body)+'\n')

def name(k):
    return dict(random='随机',request_group='配对请求组配额',condition='目标条件配额',nodes='节点数分档配额').get(k,k)

def historical():
    h=read('historical_audit/receipt.json')
    u=read('structure_identity/arms.json')
    labels={'COMPOSITION_UNSEEN_IN_C0':'未见组成','NEW_E2_GIVEN_COMPOSITION':'同组成新 E2',
            'SAME_E2_DIFFERENT_E3':'同 E2 新 E3','C0_E3_MATCH':'已有等效 E3'}
    show=[[v,*[h['archived_addition_sources'][k].get(a,0)
                          for k in ('all_observed_C0','same_task_condition_system_nodes')]] for a,v in labels.items()]
    report('historical_data_audit','自然生成历史档案复核',
        '【已直接核查】P71 和 P70 原 SHA256 清单逐文件通过。完整保存并复核 P71 自然两臂共 3,000 条原 Token 和原终端记录。'
        '1,752 个已有 CIF 的原路径和 SHA 逐个核对，1,747 个通过原合理性门。P69 和 P65 只提供独立对照和参考库。',
        grid(['P71自然','请求','完整CIF','合理','合理唯一','跨请求组 E3 别名'],
             [[a,h['accepted'][a]['requests'],h['status'][a+':FULL_ENDPOINT'],len(u[a]['reasonable']),
               len(u[a]['unique']),h['accepted'][a]['aliases_across_group']] for a in ARMS]),
        grid(['P71 C2 新增代表分类','相对全部 C0','相对严格匹配 C0'],show),
        '每列各用同一批 747 个 C2 代表。严格匹配加任务、属性、目标晶系、声明节点数和原胞原子数。'
        '747 是在共同成功目录之外的 C2 代表数。E2/E3 分类基于保存档案，另列全部 C2 代表及其相对 C0 成员关系。',
        '[原始生成请求](../historical_audit/P71_natural_generation.jsonl.gz) · [计算记录与失败](../historical_audit/P71_natural_outcomes.jsonl.gz) · [原始来源 SHA](../manifests/source_files.json)')
    report('E2_E3_definition_audit','E2 周期图与 E3 三维认证',
        '【已直接核查】E2 沿 P71 的固定商胞、带元素标签周期电压多重图。边反向时整数电压取反。 '
        '匹配保留多重边和自环，比较节点重编号、边重排、switching 和 GL(3,Z) 整数基变换等价的证书。'
        '同图哈希用于分桶，最终依精确周期电压验证。',
        'E3 为约分式过滤后的双向 StructureMatcher，ltol=.20、stol=.30、angle_tol=5、primitive_cell=True、scale=True、attempt_supercell=False。'
        '使用 P71 同一贪心代表顺序，原胞约简可识别其支持范围内的超胞。固定商胞 E2 不跨不同节点数认同超胞。未决超时状态单列。',
        f"自然证书表保留 {h['certificates']['periodic_graph/P71_natural_E2_certificates.json.gz']} 条显式 E2 比较、"
        f"{h['certificates']['structure_identity/P71_natural_E3_certificates.json.gz']} 条 E3 比较。"
        f"自然输出 E3 未决比较 {h['n_E3_unknown_pairs']} 对，双向不一致 {h['n_E3_one_way']} 对。"
        '原生全重复边与归一视角在结果中单列，结构别名依旧保留。',
        '[历史认证实现](../../P71_composition_topology_geometry_diagnosis/src/geometry71.py) · [E2 证书](../periodic_graph/P71_natural_E2_certificates.json.gz) · [E3 证书](../structure_identity/P71_natural_E3_certificates.json.gz)')
    report('request_traceability','原始请求、CIF 与失败账本',
        '【已直接核查】1,500 对请求来自 135 个固定自然请求组。每对共享同一 P71 任务、条件、权重、种子、设备和 415 Token 位置。135 个批种子分别对应 135 个请求组。'
        '程序逐条核对原采样与重构记录共有字段。C2 replay 在同一冻结许可集合上从 BOS 重放原 Token，完整通过指合法遇到首个 EOS。',
        grid(['臂','合法 EOS replay','去重别名','跨请求组别名','重构 watchguard 超时'],
             [[a,h['accepted'][a]['strict_replay'],h['accepted'][a]['aliases'],h['accepted'][a]['aliases_across_group'],
               h['status'].get(a+':WATCHDOG_TIMEOUT',0)] for a in ARMS]),
        grid(['终止状态','条数'],[[k,v] for k,v in h['status'].items()]),
        '[请求链](../structure_identity/request_lineage.csv) · [CIF 路径和 SHA](../structure_identity/CIF_index.csv) · [E3 结构别名](../structure_identity/E3_request_aliases.csv)')


def budget_reports(F,B):
    main={a:F['random',492,a] for a in (*ARMS,'C2-C0')}
    caps=read('fixed_budget/quotas.json')
    report('fixed_valid_budget_protocol','固定合理唯一结构预算',
        '主推断对象为 P71 两个已观测合理唯一目录。C0 全部 492 个，C2 从 1,237 个中无放回抽 492 个，共 2,000 次。'
        '各较小 B 两臂都抽样。分层以冻结 C0 目录分布定配额，统一使用相同配额和容量上限。',
        grid(['分层方案','B=492共同容量','实得状态'],[[name(z['mode']),z['capacity'],z['status']] for z in caps if z['B']==492]),
        '所有等量结果的物理代表先完成 E3 去重。每种方案的随机域固定，分层结果用于敏感性。'
        '目录无放回区间与请求组重抽区间单列。',
        '[冻结规则](P72_statistical_protocol.md) · [所有可用预算配额](../fixed_budget/quotas.json)')
    report('fixed_valid_budget_results','主预算及覆盖增长结果',
        grid(['预算 B','方法','组成平均数','E2唯一','E3唯一','有效E2数','E2熵','严格库外E2平均'],
            [[b,a,*[F['random',b,a][m]['mean'] for m in ('composition','E2','E3','eff_E2','H_E2','strict_E2')]]
             for b in BUDGETS for a in ARMS]),
        f"【已直接核查】B=492 两臂 E2/E3 都是 492，熵都为 ln(492)。"
        f"组成 {main['C0']['composition']['mean']:.0f}→{main['C2']['composition']['mean']:.3f}，"
        f"差均值 {main['C2-C0']['composition']['mean']:.3f}，有限目录 95% 抽样范围 {interval(main['C2-C0']['composition'])}。"
        '组成覆盖差跨零。对 E2 个数，每个已认证 E3 代表在本臂目录中占不同 E2，因而达到预算上限。',
        grid(['B=492敏感性','组成差','组成95%','E2差','粗族差','严格库外E2差','严格库外E2 95%'],
          [[name(m),z['composition']['mean'],interval(z['composition']),z['E2']['mean'],z['families']['mean'],
            z['strict_E2']['mean'],interval(z['strict_E2'])] for m in ('random','request_group','condition','nodes')
              for z in (F[m,492,'C2-C0'],)]),
        f"等量随机平均几何距离差 {main['C2-C0']['pair']['mean']:.5f}、范围 {interval(main['C2-C0']['pair'])}，"
        f"最近邻差 {main['C2-C0']['nearest']['mean']:.5f}、范围 {interval(main['C2-C0']['nearest'])}。"
        '几何指纹度量与精确 E2 类数对应不同覆盖性质。',
        '[全部 2,000 次/条件记录](../fixed_budget/finite_population_draws.csv)')
    report('coverage_curves','组成、E2 和 E3 预算曲线',
        grid(['B','C0组成','C2组成','差','有限抽样95%','两臂 E2/E3'],
             [[b,F['random',b,'C0']['composition']['mean'],F['random',b,'C2']['composition']['mean'],
               z['composition']['mean'],interval(z['composition']),b] for b in BUDGETS for z in (F['random',b,'C2-C0'],)]),
        '【由数据推断】所有预算在当前 E3 目录中饱和。较小预算出现的组成点差可以随着预算和抽取对象变化。'
        '按请求组、条件和节点规模提取的独立曲线也随表发布。',
        '[四联图](../figures/coverage.pdf) · [图表原数据](../fixed_budget/coverage_curves.csv)')
    f=B['full']
    q=B['fixed_request']
    keys=[('合理结构','reasonable'),('合理唯一结构','E3'),('约分组成','composition'),('E2唯一','E2'),('E3唯一','E3'),
          ('严格库外E2','strict_E2'),('严格库外E3','strict_E3'),('扩展库外E2','expanded_E2'),
          ('扩展库外E3','expanded_E3'),('组成熵','H_comp'),('E2熵','H_E2'),('E3熵','H_E3'),('最近邻','nearest')]
    def request_ci(key):
        if key == 'nearest':
            return '未计算'
        if key == 'H_E3':
            hierarchy = read('periodic_graph/hierarchy_summary.json')
            assert all(hierarchy['arms'][arm]['E3_max'] == 1 for arm in ARMS)
            key = 'H_E2'
        return ci(q[key]['centered95'])

    report('fixed_request_budget_results','固定 1,500 请求的产出',
        grid(['指标','C0','C2','C2−C0','配对请求组中心化95%'],
           [[n,f['C0'][k],f['C2'][k],f['C2'][k]-f['C0'][k],request_ci(k)] for n,k in keys]),
        grid(['单位请求产出','C0','C2'],[[n,f['C0'][k]/1500,f['C2'][k]/1500]
             for n,k in [('合理率','reasonable'),('合理唯一率','E3'),('E2/请求','E2'),('E3/请求','E3')]]),
        '两臂各自每个原始 E2 只连到一个 E3，因此每个请求组重抽的 E3 代表在 E2 与 E3 熵上取同值。最近邻报告档案点值。',
        '增加 745 个唯一 E2/E3 来自固定请求下的大幅合理产出增益。下节把去重留存、参考库和组成结构分开。',
        '[新增结构算术拆分](P72_composition_topology_decomposition.md) · [全部配对组区间](../statistics/bootstrap_summary.json)')


def topology(F,B):
    old=read('periodic_graph/receipt.json')
    rows0=rows('periodic_graph/descriptor_distribution.csv')
    T={a:F['random',492,a] for a in (*ARMS,'C2-C0')}
    def table_keys(ks):
        return grid(['B492指标','C0','C2','差','有限目录95%'],[[n,T['C0'][k]['mean'],T['C2'][k]['mean'],
             T['C2-C0'][k]['mean'],interval(T['C2-C0'][k])] for n,k in ks])
    major=sorted((z for z in rows0 if z['field']=='family'),key=lambda q:abs(float(q['delta'])),reverse=True)[:8]
    report('periodic_graph_distribution','原生多重电压图与粗族分布',
        '每个端点保留带元素标签的节点、原有三元整数电压、并行边实例、自环、各节点度和连通分量。'
        '描述性粗族用节点档、均度档、分量数、是否有自环、平行边强度和非零周期方向数的众数组合。'
        '局部签名另外保留一跳邻接的度、环和边实例，原基底描述允许随晶胞表示改变。',
        table_keys([('粗图族数','families'),('稀有粗族数（合并档案1–5次）','rare_families'),
                    ('粗族熵','H_families'),('粗族有效数','eff_families')]),
        '以下八个粗族按原目录绝对频率差排序。完整分布对所有描述符保存。范围为抽样变化，未执行探索性多重显著性判定。',
        grid(['粗族键','C0占比','C2占比','差','B492有限范围'],
             [[z['label'],float(z['freq_C0']),float(z['freq_C2']),float(z['delta']),
               f"[{float(z['finite_delta_low']):.4f}, {float(z['finite_delta_high']):.4f}]"] for z in major]),
        '[逐端点图特征与局部签名](../periodic_graph/native_graph_features.json) · [完整粗族/节点/度/平行边/周期标签表](../periodic_graph/descriptor_distribution.csv)')
    report('graph_entropy_analysis','精确 E2 熵与粗族熵',
        table_keys([('精确 E2 熵','H_E2'),('有效 E2','eff_E2'),('Top10 E2','top10_E2'),('Top20 E2','top20_E2'),
             ('最大 E2','max_E2'),('Graph HHI','HHI_E2'),('Graph Gini','gini_E2'),('Singleton E2','singleton_E2'),
             ('描述性粗族熵','H_families')]),
        '以合理唯一集合看，精确 E2 各出现一次，H=ln B，exp(H)=B，Top-k=k/B，HHI=1/B，Gini=0。'
        '粗族分布可以改变而不改变精确类饱和。当 C2 全目录 E2 熵增加时，增量由 1,237 vs 492 的目录规模决定。',
        '[固定预算全统计](../fixed_budget/summary.json)')
    report('topology_novelty','严格训练库外与扩展库外周期图',
        f"【已直接核查】P65 已知训练暴露 1,903，外部 21,680。"
        f"在能与观测端点同约分式的参考中，原生解析 {old['reference']['supervised']['parsed']} 条训练图与 "
        f"{old['reference']['external']['parsed']} 条外部图，按冻结 E2 的固定商胞多重图精确验证。"
        '已证实命中优先，否则对同式解析失败和可能等价的未决保持 UNKNOWN。旧 1,903 口径与本实验的严格库相同。',
        grid(['库与状态','C0全目录','C2全目录'],[[label,B['full']['C0'][key],B['full']['C2'][key]] for label,key in
             [('严格库外 E2','strict_E2'),('扩展库外 E2','expanded_E2'),('训练 E2 未决','unknown_E2'),
              ('严格库外 E3','strict_E3'),('扩展库外 E3','expanded_E3')]]),
        table_keys([('严格库外 E2','strict_E2'),('旧1903库外 E2','old_E2'),
             ('扩展23583库外 E2','expanded_E2'),('训练 E2 未决','unknown_E2'),
             ('严格库外 E3','strict_E3'),('扩展23583库外 E3','expanded_E3')]),
        '【由数据推断】随机预算 C2 的库外拓扑均值略高。精确目标条件配额后差减小，抽样范围触及零。'
        '库外判定限于已审计的参考及图表示，未推断整个未知训练语料。',
        '[参考 E2 逐类证书](../periodic_graph/reference_E2_witnesses.json) · [候选 CIF 信息与 E3 参考](../structure_identity/natural_catalogue.json)')


def composition(F):
    coverage=read('composition/coverage_summary.json')
    n=coverage['natural']
    mix=read('historical_audit/coverage_decomposition.json')
    t=read('fixed_budget/sources_summary.json')
    mapped={x['scope']:x['summary'] for x in t if (x['mode'],x['B'])==('random',492)}
    src=['COMPOSITION_UNSEEN_IN_C0','NEW_E2_GIVEN_COMPOSITION','SAME_E2_DIFFERENT_E3','C0_E3_MATCH','E3_UNRESOLVED']
    desc=['未见约分式','同组成新E2','同E2新E3','已有等效E3','未决']
    fg={a:F['random',492,a] for a in (*ARMS,'C2-C0')}
    report('composition_topology_decomposition','固定请求的增量与等量组成',
        f"【已直接核查】固定 1,500 请求，E2 新增 745。按 E2=request×合理率×E3留存率×E2/E3 的恒等式，"
        f"两臂 E2/E3=1。用中点权重拆出合理端点数量项 {mix['midpoint_valid_count']:.3f}，"
        f"去重留存项 {mix['midpoint_unique_retention']:.3f}，加和严格等于 745。"
        '这两个份额是描述性算术，机制因果需要新识别证据。',
        grid(['等量 B492 组成','C0','C2','差','有限95%'],
            [[k,fg['C0'][k]['mean'],fg['C2'][k]['mean'],fg['C2-C0'][k]['mean'],interval(fg['C2-C0'][k])]
             for k in ('composition','eff_comp','H_comp','top10_comp','HHI_comp','rare_composition')]),
        '【由数据推断】经验目录的新增主要落在 C0 未见组成。等量组成差有小正点估计，四种配额的方向区间均跨零。'
        'P65 训练档案的罕见组成和合并自然目录中的稀有图族口径不同。',
        '[逐族与配额来源](P72_incremental_structure_sources.md)')
    r=rows('composition/within_composition.csv')
    def choose(row):return row['mode']=='strict' and row['shared']=='True'
    show=[x for x in r if choose(x)]
    report('within_composition_graph_coverage','同组成 E2 数、熵与重复组',
        grid(['匹配口径','共有','各≥2 E3','各≥5 E3','同≥2可配结构每臂','≥5组覆盖每臂'],
          [[k,x['shared'],x['both2'],x['both5'],x['num_structures'],x['num_confirmatory']] for k,x in n.items()]),
        '以下所有严格共同组成层逐条保留，其它非同组结构和简约式见 CSV。'
        '请求数按原始头部可读的节点声明汇总，尚无终态原胞数时按声明计，出现于多个终态原胞层的预声明分母不可跨层累加。',
        grid(['严格组','C0/C2声明请求数','C0 E3','C2 E3','C0 E2','C2 E2','C0 E2熵','C2 E2熵','每臂≥5'],
             [[x['key'],f"{x['C0_declared_requests']}/{x['C2_declared_requests']}",x['C0_unique'],x['C2_unique'],
               x['C0_E2'],x['C2_E2'],x['C0_entropy'],x['C2_entropy'],x['confirmatory_eligible']] for x in show]),
        f"可按声明识别的请求数 C0/C2 为 {coverage['pre_outcome_declared']['C0']}/{coverage['pre_outcome_declared']['C2']}。"
        '严格组每个成员 E2/E3=1，数目差随组内结构数。P71 22 个前缀子组保持独立，不和自然组叠加。',
        '[所有组含原端点数和 E2/E3](../composition/within_composition.csv) · [组成组Bootstrap](P72_composition_group_statistics.md)')
    report('incremental_structure_sources','新增结构来源的三个分母',
        grid(['分类','历史 747 对所有 C0','历史 747 对严格 C0','全部1,237对所有 C0','全部1,237对严格 C0','B492对所有 C0 平均','B492严格平均'],
           [[nm,mix['P71_added']['all_observed_C0'].get(k,0),mix['P71_added']['same_task_condition_system_nodes'].get(k,0),
            mix['whole_C2']['all_observed_C0'].get(k,0),mix['whole_C2']['same_task_condition_system_nodes'].get(k,0),
            *(mapped[x].get(k,{}).get('mean',0.0) for x in ('all_observed_C0','same_task_condition_system_nodes'))]
             for k,nm in zip(src,desc,strict=True)]),
        '历史 747 是相对双臂共同成功的获准新增 E3，1,237 为整臂 E3，B492 从整臂抽样。表中严格 C0 支持限定目标、任务、晶系和节点/原胞数。'
        '在完整严格共同组成目录中，E2/合理唯一数为 1；稀少的严格重复层另外报告。',
        '[逐 E3 分类与对照范围](../structure_identity/C2_membership_vs_C0.csv) · [全部预算来源抽样](../fixed_budget/addition_source_draws.csv)')


def hierarchy():
    h=read('periodic_graph/hierarchy_summary.json')
    report('E2_E3_hierarchy','组成→E2→E3，原端点与 E3 目录',
        grid(['指标','C0','C2'],[[nm,h['arms']['C0'][k],h['arms']['C2'][k]] for nm,k in
             [('原始合理请求中的E2','E2_raw'),('E3贪心目录中的E2','E2_catalogue'),
              ('原始E2内只有一个E3','E2_one_E3'),('原始E2内有多个E3','E2_many_E3'),
              ('每E2平均E3','E3_mean'),('每E2最大E3','E3_max'),('E2原始重复率','E2_repeat'),
              ('E3原始重复率','E3_repeat')]]+
              [['可估同E2几何距离',None,None],['可估同E2最近邻距离',None,None]]),
        '原端点中同一个认证晶体可能来自不同周期多重边表示，导致原端点 E2 数为 493/1,240、E3 代表只有 492/1,237。'
        '在自然输入组可交叉出现，保留所有结构别名。E3 贪心目录里的 E2 精确数恰与 E3 相同。',
        '[全部层次映射](../periodic_graph/E2_E3_hierarchy.csv) · [结构别名](../structure_identity/E3_request_aliases.csv)')
    q=h['repeat_reconstruction']
    report('same_topology_geometry','同拓扑的几何比较及后端重构边界',
        f"【已直接核查】自然原端点两臂共有 {h['common']} 个 E2，不加任务条件时各有至少两个请求的 {h['raw_common_repeated']} 组；"
        f"冻结 P71 的逐条件严格重复门覆盖 {h['historical_strict']} 组。两臂均有多个不同 E3 的 {h['eligible_distinct']} 组。",
        grid(['E2类','C0请求','C2请求','C0 E3','C2 E3','可估双臂几何'],
             [[r['E2'],r['C0_requests'],r['C2_requests'],r['C0_E3'],r['C2_E3'],str(r['eligible'])] for r in h['repeated']]),
        f"独立历史复证中 {q['tapes']} 条固定 tape 各三个种子，{q['full']}/{q['n']} 完整重构，"
        f"{q['tapes_multiple_E3']} 条 tape 得到多个 E3。该入口测试保持历史初始化。"
        '不同 tape 及不同请求先保留 E2 图实例。当前同 E2 不同 E3 比较不可估，不用不同 E2 的距离补充。',
        '[P71历史几何/角指纹与原胞距离](../../P71_composition_topology_geometry_diagnosis/periodic_graph/same_E2_geometry.json) · [P71同 tape 重构](../../P71_composition_topology_geometry_diagnosis/reconstruction/randomness_summary.json)')


def compute():
    c=read('compute_budget/summary.json')
    a=c['arms']
    b=c['equal_synchronized_s']
    w=c['mixed_campaign']
    k=b['results']
    report('fixed_compute_budget','历史逐臂成本及固定同步秒数',
       grid(['方法','同步批 GPU h','CPU重构 worker累计壁秒','合理唯一/同步GPU h','E2/同步GPU h','E3/同步GPU h','端到端唯一/小时'],
            [[i,z['gpu_synchronized_h'],z['CPU_reconstruct_wall_sum_s'],z['unique_per_synced_gpu_h'],
              z['E2_per_synced_gpu_h'],z['E3_per_synced_gpu_h'],'NOT AVAILABLE'] for i,z in a.items()]),
       grid(['方法','批','模型 forward','计算位置','非填充内容Token','decode墙秒','同步批服务墙秒'],
            [[i,z['blocks'],z['physical_forwards'],z['rows'],z['native_tokens'],
              z['gpu_decode_wall_s'],z['gpu_sync_service_s']] for i,z in a.items()]),
       f"按档案提交顺序保留预算 {b['budget']:.3f} 同步批秒以内完整批。"
       '两卡执行后的批提交顺序用于这项回溯反事实前缀，不代表独立实测同墙钟实验。',
       grid(['方法','累计同步秒','实际请求','合理','E2','E3','严格库外E2'],
            [[a,r['sync_s'],r['requests'],r['reasonable'],r['E2'],r['E3'],r['strict_E2']] for a,r in k.items()]),
       'GPU kernel Active Time 缺硬件事件，记 NOT AVAILABLE。已记录的逐批同步壁秒来自 CUDA 同步包围的批处理并含主机开销。'
       '没有把整个 P71 的总 lease 按臂分摊。',
       '[逐批收据](../compute_budget/natural_batches.json) · [资源计算及原始前缀](../compute_budget/summary.json)')
    report('end_to_end_efficiency','CPU服务、重叠与端到端证据边界',
        grid(['方法','worker CPU秒小计','worker壁秒累计','解析累计秒','图验证累计秒','重构累计秒','未测CPU计时'],
          [[a,z['CPU_worker_process_s'],z['CPU_worker_wall_sum_s'],z['CPU_parse_wall_sum_s'],
            z['CPU_graph_wall_sum_s'],z['CPU_reconstruct_wall_sum_s'],z['CPU_worker_missing']] for a,z in a.items()]),
        f"P71 混合任务总持卡 {w['p71_total_lease_h']:.4f} GPU·h，GPU 调度墙时 {w['gpu_scheduler_wall_s']:.2f} 秒，"
        f"共享的 {w['CPU_workers']} worker CPU服务墙时 {w['CPU_campaign_wall_s']:.2f} 秒。"
        f"合并 E2/E3 鉴定用 {w['total_archive_E2_E3_evaluation_wall_s']:.2f} 秒。"
        '均覆盖阶段或方法不同的联合日志。CPU 与 GPU 并行，累计的 worker 秒数无需相加。',
        '【已直接核查】几何优化内嵌于 to_structures，单独长度缺失。逐臂去重、图规范化和 StructureMatcher 没独立计时。'
        'CPU-GPU 逐臂重叠、独立服务临界路径和单位端到端小时产出均 NOT AVAILABLE。',
        '【由数据推断】重构占已见请求级 CPU 计时主要份额，且 C2 的 CPU 工作量增加。'
        '仅凭共享流程收据无法断言 CPU 为端到端关键路径瓶颈，也不能推定端到端加速。',
        '[逐臂历史资源](../compute_budget/historical_compute_by_arm.csv) · [混跑 lease 来源](../../P71_composition_topology_geometry_diagnosis/logs/leases.json)')


def statistics(F,B):
    f=B['fixed_valid']
    report('fixed_budget_bootstrap','固定 B 和配对请求组不确定性',
        grid(['抽样 B','有效次数/2,000','组成差','请求组组成差95%','E2差','请求组E2 95%','严格库外E2区间'],
            [[k,v['draws'],v['stats']['composition']['mean'] if v['stats'] else None,
              interval(v['stats']['composition']) if v['stats'] else '不可估',
              v['stats']['E2']['mean'] if v['stats'] else None,
              interval(v['stats']['E2']) if v['stats'] else '不可估',
              interval(v['stats']['strict_E2']) if v['stats'] else '不可估'] for k,v in f.items()]),
        f"B=0 表按每次实际最小结构数，平均 {B['common_capacity']['mean']:.2f}，经验区间 {interval(B['common_capacity'])}。"
        'B=492 主结果来自原目录固定样本抽取。重抽请求组后按冻结 E3 物理去重，达不到 B=492，不能用较小共同 n 的区间替代。'
        '固定请求计数区间同时保存原始和中心化，口径区分原样本重数和物理去重后的目录。',
        '[配对组完整索引](../statistics/request_group_draws.json) · [可达 B 的统计](../statistics/paired_budget_bootstrap.csv)')
    v=read('composition/coverage_summary.json')
    c=v['natural']
    hist=v['anchor_reference']
    report('composition_group_statistics','组成组 Bootstrap 与既有前缀结果',
        grid(['队列','两臂各≥2组','配对结构数/臂','平均有效E2差','Bootstrap 95%'],
             [[n,v['both2'],v['num_structures'],v['intervals']['delta_effective']['mean'],
               interval(v['intervals']['delta_effective'])] for n,v in c.items()]),
        '严格自然层覆盖不达 P71 的 30 个组成×每臂≥5门槛。当前组内饱和导致 [0,0] 是有限样本经验分布，无法界定总体等价。'
        f"P71 的组成前缀实验 {hist['eligible']} 个等量成功子组，有效 E2 差 {hist['point']['difference_E2_effective']:.3f}。"
        '前缀可能继续生成元素，只能在成功保留相同节点的子集中描述。固定任务与成分组的依赖已经作为成组抽样保留。',
        '[组级报告与诊断](../composition/coverage_summary.json) · [严格组成 Bootstrap](../statistics/strict_composition_bootstrap.csv)')
    n=read('periodic_graph/hierarchy_summary.json')
    report('E2_group_statistics','同图组 Bootstrap 准入',
        f"【已直接核查】原始条件合并时 {n['raw_common_repeated']} 组两臂都有重复请求，严格输入条件下 {n['historical_strict']} 组。"
        f"两臂各有多个不同 E3 的有效图组 {n['eligible_distinct']}，95% 图组区间 NOT AVAILABLE。",
        '图组是统计单位，图边、字符串变换和重复 CIF 都不会增加覆盖组数。短期只能测后端重构的重复性，已有 24 次固定 tape 测试已与模型生成分开。',
        '[图组详情](../periodic_graph/hierarchy_summary.json) · [图组状态表](../statistics/E2_group_bootstrap.csv)')


def final(F,B):
    q=F['random',492,'C2-C0']
    t={a:F['random',492,a] for a in ARMS}
    d=B['full']
    cb=read('compute_budget/summary.json')
    c=cb['arms']
    v=read('periodic_graph/hierarchy_summary.json')
    s=read('composition/coverage_summary.json')['natural']
    ab=read('historical_audit/coverage_decomposition.json')
    p=read('fixed_budget/P69_independent_summary.json')
    shared=s['strict']['shared']
    gpu_gain=(c['C2']['E2_per_synced_gpu_h']/c['C0']['E2_per_synced_gpu_h']-1)*100
    report('next_research_ranking','后续方法优先级和现有证据',
        grid(['优先级','研究方向','准入依据'],
            [[1,'复用 C2 和等有效预算审计','固定请求与逐批同步 GPU 产出具有实测增益。报告 E2、描述性图族、新颖性和端到端资源口径。'],
             [2,'等算力选择基线（MMR/DPP/FPS）','几何覆盖可变。用合格唯一数、独立参考库和服务成本共同检验。'],
             [3,'Composition-aware Generation 作为假设','主预算的组成覆盖范围跨零；若后续有受控证据，需单独检验条件控制并避免训练代理带来的捷径。'],
             [4,'MAP-Elites / Novelty Search','可作固定预算成熟基线。现有饱和的精确E2计数不能做发现收益的唯一终点。'],
             [5,'Graph VAE / Graph Diffusion 或等变几何','没有可靠组内拓扑损失和同图几何覆盖，暂缓架构或训练。']]),
        '【由数据推断】更合适的计算机问题是不同策略如何在固定实际资源下以更高效率交付有效且多样的结果。'
        '任何第二算法需要先有超出 C2 和同预算随机选取的独立效果证据。')
    report('second_innovation_decision','第二核心算法的准入决定',
        '**H3 适用于精确 E2 覆盖。H4/H6 适用于同组成和同拓扑机制。H5 的 GPU 同步服务部分成立，端到端独立优势未核实。**',
        '保留 C2 为第一算法候选，K2 Parallel MTP / W3 作为训练参考，Frozen MatterGPT + C2 + T1.08 作为独立强推理基准。'
        '保持第二核心算法未定。固定请求、固定 E3、固定计算用三个并列表报告。',
        '【已直接核查】P69 在同一个候选池已选集合内再取 486 个 E3，所有策略均覆盖 486 个认证 E2。'
        'MMR/DPP/FPS 的几何距离点估计高于随机选择，扩展参考库外代表数并未同步增加。',
        grid(['P69策略','档案 E3','固定 E3','E2','平均几何距离','严格库外E3','扩展库外E3'],
             [[m['arm'],m['full'],m['B'],m['stats']['E2']['mean'],m['stats']['geometry']['mean'],
               m['stats']['strict']['mean'],m['stats']['expanded']['mean']] for m in p['methods']]),
        'P69 E2 使用已有的去完全重复边证书域，与 P72 P71 原始重边域分开。上述结果来自固定候选池选择，不能归到生成模型训练。',
        '[P69独立等量结果](../fixed_budget/P69_independent_summary.json)')
    answers=[
        '可以。3,000 个请求、1,752 个现有 CIF、1,747 个合理结构和 1,729 个贪心 E3 代表皆有可核验的身份。',
        '原始请求可有 E3 别名。按原始合理请求计 E2 为 493/1,240，去重后目录为 492/1,237；别名有时拥有不同原生重边图。',
        f"固定 B=492，组成 473→{t['C2']['composition']['mean']:.2f}。差 {q['composition']['mean']:+.2f}，有限范围 {interval(q['composition'])}。",
        '两个观察目录在 B=492 都是 492 个精确 E2，四种抽样方式以及较小预算结果也相同。',
        '两臂都是 492 个 E3，由取样的原合理唯一目录定义保障。每组若只数数量，处于上限。',
        f"全目录 C2 E2 熵 {d['C2']['H_E2']:.4f}，C0 {d['C0']['H_E2']:.4f}，随目录基数增加。等 B 时均 ln(492)={t['C0']['H_E2']['mean']:.4f}。",
        '等 B 均为 492。描述性粗族的有效数另有差异。',
        f"按冻结合并目录的稀有粗族定义，等量 {t['C0']['rare_families']['mean']:.0f}→"
        f"{t['C2']['rare_families']['mean']:.2f}，差范围 {interval(q['rare_families'])}。"
        '按目标配额后范围触及或跨过零。稀有粗族只是描述性类别。',
        f"固定请求 484→1,229。等量随机 {t['C0']['strict_E2']['mean']:.0f}→{t['C2']['strict_E2']['mean']:.2f}，"
        f"差范围 {interval(q['strict_E2'])}；固定目标条件后触及零。参考档案域有限。",
        '按历史 747 个新增代表，709 个来自全部 C0 目录未观察到的组成，38 个为同组成新 E2。等量主组成覆盖差仍不确定。',
        f"严格自然共有 {shared} 个层，只有 {s['strict']['both2']} 个有两臂至少2个结构，等量 E2 差为零，确认覆盖门未达。",
        '22 个历史前缀组均给出相同等量有效 E2；观测受可合法保留同节点的结果筛选和饱和限制。',
        '自然档案中每个 E2 在各臂内只观察到一个 E3。747 个历史新增代表中，同旧 E2 下新 E3 为零。',
        '仍 INCONCLUSIVE。严格重复有 5 组，两臂均有至少两个独立 E3 的图组为零。',
        '多 745 个合理唯一结构，492→1,237。合理端点数多 747。',
        f"精确 E2 数无差异。组成差有限范围 {interval(q['composition'])}。粗图族及库外拓扑指标有描述性变化。",
        f"同步批处理 GPU 小时内的 E2 产出约 {c['C0']['E2_per_synced_gpu_h']:.0f}→"
        f"{c['C2']['E2_per_synced_gpu_h']:.0f}（+{gpu_gain:.1f}%）。匹配原提交前缀的共同秒数时为 492→707。",
        '重构占可核实 CPU 工作的绝大部分。两臂与多个历史队列交错执行，逐臂端到端临界路径、硬件 active 时间与重叠未记录，无法确定调度瓶颈。',
        'P69 独立 B=486 下 E2 都是 486；几何距离更高的选法可比，但扩展库外覆盖量可能反向。候选池成本不隐藏。',
        '可在新的等预算对照中作为质量多样性基线。当前证据不足以把它选为第二主方法。',
        '可作对照。需验证对实际合格、唯一和库外产出有独立收益，精确 E2 计数已饱和。',
        '现有同组成图覆盖的证据不支持启动。需要先看到等量条件下确切的拓扑损失。',
        '可以作为有待证伪的候选。固定有效预算的组成优势尚不确定，先解决条件控制和评估共同支持。',
        '暂不选第二核心算法。优先保留可复现的 C2 效率收益，未来候选先通过等有效预算和等实际计算预算的双重对照。']
    report('final_decision','P72 最终裁决与 24 项回答',
        '**H3。C2 提高每次请求的有效结构产出，固定合理唯一结构预算下的精确周期图数达到相同上限。**',
        grid(['主结果','C0','C2'],[['固定请求合理端点',500,1247],['固定请求唯一E2/E3',492,1237],
              ['固定492个E3内组成均值',473,t['C2']['composition']['mean']],['固定492个E3内唯一E2',492,492],
              ['固定492个E3内严格库外E2',484,t['C2']['strict_E2']['mean']],
              ['E2/同步GPU h',c['C0']['E2_per_synced_gpu_h'],c['C2']['E2_per_synced_gpu_h']]]),
        'G2 请求组重建后 B=492 无可用抽样，主预算的不确定度为有限目录无放回范围。'
        '同组成与同 E2 的机制证据仍受共同支持限制。粗图族和新颖性不作为精确类数增加的替代结论。',
        '### 24 项回答\n\n'+'\n\n'.join(f'{i}. {z}' for i,z in enumerate(answers,1)),
        '### 执行范围\n\nh20-1 CPU，P72 GPU·h=0。只用已经冻结的权重产物、证书、历史资源收据和参考档案。'
        '历史数据 SHA、失败记录和统计输出均可核查。P69 选择的首次去重调试记录在日志保留，最终使用冻结双向 E3 关系。',
        '[全量表和文件索引](../README.md) · [分层机制](P72_composition_topology_decomposition.md)')
    all_=[]
    for key,z in sorted(F.items()):
        mode,b,arm=key
        all_.append(dict(scope='fixed_valid',mode=mode,B=b,arm=arm,
                         **{k:v['mean'] for k,v in z.items()}))
    for a,z in d.items():
        all_.append(dict(scope='fixed_request',mode='archive',B=1500,arm=a,**z))
    table('reports/P72_experiment_summary.csv',all_)
    (H/'README.md').write_text(
       '# P72 固定预算拓扑覆盖诊断\n\n'
       f'**H3。等量 492 个合理唯一结构下，两臂各有 492 个 E2。** 每臂 1,500 请求时 C2 多产 745 个 E3。'
       f'固定 B 的组成差均值 {q["composition"]["mean"]:+.3f}，有限档案范围 {interval(q["composition"])}。'
       f'同步 GPU 服务效率 C2 更高 {gpu_gain:.1f}%。同一周期图下的构型机制 INCONCLUSIVE。\n\n'
       'P72 仅 compute-1 CPU，0 GPU·h。P71/P70 原档核验完成，P69 同池选择独立。\n\n'
       '五个指定表在 [固定合理结构](reports/P72_fixed_valid_budget_results.md)、'
       '[固定请求](reports/P72_fixed_request_budget_results.md)、[组成内拓扑](reports/P72_within_composition_graph_coverage.md)、'
       '[E2/E3 层次](reports/P72_E2_E3_hierarchy.md) 和 [固定资源](reports/P72_fixed_compute_budget.md)。\n\n'
       '[最终裁决与 24 项回答](reports/P72_final_decision.md) · [图](figures/coverage.pdf) · '
       '[总表 CSV](reports/P72_experiment_summary.csv) · [CPU 复算入口](configs/reproduce_cpu.sh) · [SHA256](SHA256SUMS)\n')


def main():
    historical()
    F={(z['mode'],z['B'],z['arm']):z['metrics'] for z in read('fixed_budget/summary.json')}
    B=read('statistics/bootstrap_summary.json')
    budget_reports(F,B)
    topology(F,B)
    composition(F)
    hierarchy()
    compute()
    statistics(F,B)
    final(F,B)

if __name__=='__main__':main()
