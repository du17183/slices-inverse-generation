"""Build human-readable P71 reports from sealed inputs and finished numerical receipts."""
from collections import Counter
from pathlib import Path

from common71 import *


def report(file,title,*body):
    (H/f'reports/P71_{file}.md').write_text('# '+title+'\n\n'+'\n\n'.join(body)+'\n')

def fmt(v,dp=5):
    if v is None:return '不可估'
    return str(v) if isinstance(v,(str,int)) else f'{v:.{dp}f}'

def interval(v):
    return '不可估' if v is None else f'[{fmt(v[0],4)}, {fmt(v[1],4)}]'

def grid(title,data):
    lines=[title,['---']*len(title),*data]
    return '\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in lines)

def f_ci(d,method='centered95'):
    return interval(d.get(method))

def tab_value(row,path):
    if isinstance(path,str):path=(path,)
    for p in path:row=row[p]
    return row

def outcome_table(x,bt):
    fields=[('请求','requests'),('合理','reasonable'),('合理唯一','unique'),
       ('严格库外','strict'),('扩展库外','expanded'),('约分组成','formulas'),('认证 E2','E2'),
       ('平均几何距离','pair'),('平均最近邻距离','nearest')]
    a,b=[x[k] for k in ARMS]
    lines=[]
    for label,k in fields:
        v=b[k]-a[k] if a[k] is not None and b[k] is not None else None
        lines.append([label,a[k],b[k],v,f_ci(bt.get(k,{}))])
    if a['requests'] and b['requests']:
        p0=a['reasonable']/a['requests']
        p2=b['reasonable']/b['requests']
        lines.insert(2,['合理率',p0,p2,p2-p0,f_ci(bt.get('reasonable_rate',{}))])
    return grid(['指标','C0','C2','差值 C2−C0','95% 区间'],lines)


def historical():
    x=read('historical_audit/P70_recomputed.json')
    aliases=x['aliases']
    alias_note='原请求和全目录代表分别存储。'
    if aliases:
        alias_note+='同一物理结构代表别名为 '+', '.join(f"{z['source']} → {z['globally_retained']}" for z in aliases)+'。'
    report('historical_audit','历史数据身份和失败路径',
        '【已直接核查】P70 文件和 SHA256 均核对。保存 330 个 CIF 及 C0/C2 原始清单副本，保留来源和逐文件 SHA。'
        'P16 的 101/244 与 P30-A 的 83/247 属独立队列。P70 严格共同组成是 83 个一对一层，0 层达到两臂各两结构。'
        '附件引用的 27 来自 P69 辅助门的历史严格配对核算。',
        grid(['P30-A 分母/结果','C0','C2'],[['请求',300,300],['合理',83,247],['合理唯一 E3',83,246],
             ['认证 E2（P70 归一）',x['E2_unique']['C0'],x['E2_unique']['C2']],
             ['严格库外',x['reference']['C0'][0],x['reference']['C2'][0]],
             ['扩展库外',x['reference']['C0'][1],x['reference']['C2'][1]]]),
        '失败原始分类为 '+str(x['status'])+'。'+alias_note,
        '[逐请求追溯](../historical_audit/P70_endpoint_identity.csv) · [原始资产清单](../historical_audit/preserved_inputs.json)')
    report('P70_cross_distance_decomposition','P70 共同结构与新增结构交叉距离',
        grid(['结构/结构对','数量','复合均距'],
            [['C0共同成功请求',83,x['common0']],['C2共同成功请求',83,x['common2_request']],
             ['C2共同 E3 代表',83,x['common2_E3']],['C2新增 E3 代表',163,x['new2']],
             ['C2共同—新增结构对',13529,x['cross']],['C2完整唯一目录',246,x['E3_full']],
             ['C2不去重全部合理',247,x['raw_C2']]]),
        f"按 3403、13203、13529 个对加权得到 {x['E3_full']:.15f}，与 P70 冻结值差 {x['recomputed_diff']:.2e}。"
        '矩阵用原 P70 距离，唯一目录中的共同代表替换一条同 E3 的别名。使用原始共同请求的均距 0.4499 会混用集合。',
        '[数值与份额](../historical_audit/P70_recomputed.json) · [83×163 交叉距离矩阵](../geometry/P70_common_new.npz)')
    report('protocol_audit','冻结模型、输入与重构身份',
        '【已直接核查】P30-A 的 300 个重复请求共享 9 个 Frozen 检查点、27 个配对请求组、目标和采样种子、T=.9、top-k=50、'
        'top-p=.9、415 输出窗口和 E3 阈值。P71 逐一校验 9 个二进制权重、配置及 183 ID 词表，并保持原生 C0/P30 C2 mask。',
        '自然生成调用历史的 P30 decode。节点前缀仅通过 KV 的既有逐位置方法预填，C2 状态逐 token 预读，其余时步用冻结 mask 和原采样器。'
        '前缀在 415 窗口内计数，同一次前缀预填不采样、不消费采样 RNG。C0/C2 请求组种子匹配，token 轨迹可随合法集合分叉。',
        '重构用 P17 的原 P14 评估入口，SLICES v4.0.2、econnn、GFN-FF 和 NequIP S+L CPU、BFGS、历史单例重构超时 90 秒，'
        '外部总候选超时 90 秒。保持原合理结构验证。历史与 P71 侧使用共同代码和数值协议，各自列结果。',
        '[P70 原配置锁](../../P70_structural_diversity_root_cause/source_audit/protocol_identity.json) · [P71 资产和 SHA](../manifests/input_lock.json) · [实验请求锁](../manifests/formal_freeze.json)')
    report('diversity_definition','组成、周期电压图及同图几何',
        '组成以约分式统计，节点数量用 SLICES 原生声明，CIF 总原子数和原胞原子数另外保留。体积、晶格长度和晶胞角是输出。',
        'E2 是保留每条边实例的带元素周期电压多重图，对节点编号、边顺序和方向、电压规范和 GL(3,Z) 基变换进行认证。'
        '周期边反向时电压取负。分桶只减候选，精确证书决定等价。仅在辅助口径去除完全相同边实例，复核 P70 的域。',
        'E3 使用冻结双向 StructureMatcher 和原胞。结构无监督库匹配只是按指定参考库统计。'
        '同 E2 几何用历史复合距离、原始径向与角指纹、原胞长度角度，以及按独立请求分组的近邻与不同 E3。完整 CIF 位置保存用于匹配。'
        '重构重复与模型请求重复单列。',
        '[E3 关系](../geometry/StructureMatcher_pairs.json.gz) · [E2 证书](../periodic_graph/equivalence_witnesses.json.gz)')


def protocols(stat):
    f=read('manifests/formal_freeze.json')
    a=read('composition_prefix/availability.json')
    g=read('logs/gpu_end.json')
    report('natural_generation_protocol','自然生成配对请求与预算',
        f"开发 C0/C2/T1.08 各 300。开发组成覆盖上限 {f['development_coverage']['upper_bound_common_ge5']}，因此锁定预算内可行的最大配对规模。"
        f"正式每臂 {f['n_natural_per_arm']}，开发请求不重复用于正式比较。预计持卡 {f['estimate_gpu_s'] / 3600:.3f} GPU·h（高分位余量）。"
        'T1.08 与同开发请求条件共享，只作探索性参考。',
        f"compute-1 实际进入设备 {', '.join(g['cards'])}。NVML 复核 UUID、显存与 compute mode 后用共享模式，未修改其他任务。"
        f"从 GPU 子进程启动到释放累计 {g['reserved_gpu_s']:.2f} 卡秒（{g['gpu_h']:.4f} GPU·h），4 GPU·h 硬上限。",
        '[输入权重与配置](../manifests/input_lock.json) · [正式样本冻结](../manifests/formal_freeze.json) · [设备及持卡账本](../logs/leases.json) · [模型调用和峰值显存](../logs/gpu_inference_accounting.csv) · [释放检查](../logs/host_gpu_release.txt)')
    report('composition_anchored_protocol','组成前缀、采样空间与资格',
        f"P26-A 验证表中 {a['eligible']} 条满足词表、节点数和任务条件，冻结 {a['chosen']} 个约分式。"
        f"{a['seen']} 个组成在所查训练分割出现，{a['chosen']-a['seen']} 个未见。按三节点数段分层，规模计数 {a['membership_by_size']}。"
        '原子顺序沿用节点声明，晶系前导取同晶系训练序列中最频繁的合法 header。目标形成能用同验证组成的现有值并核对训练分布范围。'
        '前缀中只有 header 和元素节点，未使用源边、晶格、CIF 或代理反馈。CPU 每个合格条目用合成边检验原生解析能闭合。',
        '【已直接核查】节点阶段后没有专用关闭标记，当前 C0/C2 均可能继续声明元素。预填后的下一 token 从冻结分布直接抽取。'
        '全部漂移和终止失败保留，只有完成相同节点和合法边词法再进入结构重构。此设计直接估计从同一输入得到固定组成可用结构的效率。'
        '在筛后子集的拓扑结果受成功选择影响。',
        f"每组成 20 请求/臂，分两个独立批种子，批内多项式抽样。配对两臂使用相同设备、批和随机种子。"
        f"锁定 {f['anchored_per_arm']} 请求/臂。完整批并行 RNG 不解释为为每条重启 Torch RNG。"
        '无强制首边、重抽、修改 C2 或注入特定目标结构。',
        '[冻结节点映射](../composition_prefix/node_mapping.csv) · [完整前缀与组成](../composition_prefix/anchors.json) · [组种子](../manifests/anchored.json)')
    report('same_graph_geometry_protocol','同周期图及重构种子协议',
        '自然和组成前缀分别分组。共同图需相同目标、晶系、组成、原始节点数、原胞口径和认证 E2 类。'
        '各臂须至少两个独立生成请求且 E3 可判定。只有两臂拥有多个 E3 的组才能估计各臂的同图构型距离。',
        '重构保持历史 CPU 道路。每候选 90 秒，失败进入全分母。由确认的历史新生成 E2 分别选最多四个自然和四个组成前缀案例，'
        '同 E2 的重复组优先，随后固定排序，固定 SLICES 仅更换原评估器的输入种子。'
        '未检测到冻结后端显式随机晶胞或坐标初始化接口，种子复跑解释限于现有入口。',
        '[重构程序](../src/reconstruct71.py) · [复跑计划锁](../manifests/reconstruction_repeats.sha256)')


def result_reports(s,ad,rr):
    details=s['details']
    boot=s['bootstrap']
    co=s['cover']
    n=details['natural']
    a=details['anchored']
    eq=s['natural_balanced']
    report('natural_generation_results','正式自然生成与独立开发参考',
        outcome_table(n,boot['natural']),
        f"等量主描述每臂 n={fmt(eq.get('n',{}).get('mean'),0)}，复合距离 {fmt(eq.get('C0',{}).get('mean'))}→"
        f"{fmt(eq.get('C2',{}).get('mean'))}，条件抽样区间 {interval(eq.get('delta',{}).get('interval95'))}。"
        '等量范围依赖已观察目录，正式配对组区间单列。训练种子维固定。',
        grid(['开发臂','分母','合理','E3唯一','E2','距离'],[[a,w['requests'],w['reasonable'],w['unique'],w['E2'],w['pair']]
              for a,w in details['development'].items()]),
        '[全部节点/拓扑及 CIF](../geometry/catalogue.json) · [等量重采样](../statistics/natural_equal_size.csv)')
    report('composition_coverage','自然与前缀组成覆盖',
        grid(['队列','匹配层','共有','两臂≥2','两臂≥5','共同结构/臂','≥5 层共同结构/臂'],
          [[h,k,c['shared'],c['ge2'],c['ge5'],c['matched_slots'],c['support_ge5']] for h,w in co.items() for k,c in w.items()]),
        '层 0 为约分式、目标、任务、晶系。层 1 增加 SLICES 节点和 CIF 原胞原子数。层 2 加体积分层。层 3 改为在层 1 加认证 E2。'
        '自然放行需要层 1 共有 ≥30 个两臂各 ≥5 的组和各 ≥150 个结构。未达时没有确认性同组成自然效应。',
        '[共同组逐成员](../composition/matching_strata.json)')
    anchors=read('composition/anchor_groups.json')
    overlap=read('statistics/C2_additions_against_C0.json')['anchored_E2_overlap']
    alt=s['anchored_balanced']
    b=boot['anchored']
    report('composition_anchored_results','冻结节点输入后的同组成拓扑与结构',
        outcome_table(a,{}),
        grid(['组成','原始节点','C0合理唯一','C2合理唯一','C0 E2','C2 E2','C0均距','C2均距','C0保留节点请求','C2保留节点请求'],
             [[x['formula'],x['n_nodes'],x['C0']['unique'],x['C2']['unique'],x['C0']['E2'],x['C2']['E2'],
              x['C0']['pair'],x['C2']['pair'],x['C0']['anchored_match'],x['C2']['anchored_match']] for x in anchors]),
        grid(['组成组对照 C2−C0','可估组','点差','95%'],[[key,w['actual_groups'],w['point'],f_ci(w,'raw95')] for key,w in b.items()]),
        f"固定输入且两臂可评价请求等量的辅助分析覆盖 {len(alt['details'])} 个组，"
        f"有效 E2 数点差 {fmt(alt['point']['difference_E2_effective'])}，95% "
        f"{f_ci(alt['bootstrap']['difference_E2_effective'],'raw95')}。这个比较只在已有可用样本的组内抽样。若观测到 [0, 0]，它表示组级差的经验分布退化，不是总体等价检验。",
        '在原始成功请求的认证 E2 类中，按组成累计两臂共有 '
        f"{sum(x['shared'] for x in overlap.values())} 类，C0 独有 "
        f"{sum(x['C0_only'] for x in overlap.values())} 类，C2 独有 "
        f"{sum(x['C2_only'] for x in overlap.values())} 类。原始成功数不相同，集合交叠和等量有效数回答不同问题。",
        '[逐组成统计与失败](../composition/anchor_groups.json) · [等量层](../statistics/anchored_equal_counts.csv) · [E2 集合交叠](../statistics/C2_additions_against_C0.json)')
    allg=read('periodic_graph/same_E2_geometry.json')
    gtab=grid(['队列','认证同图可比较组','两臂各≥2个E3的组','C0重复请求组','C2重复请求组',
               'C0不同几何组','C2不同几何组','E3排重复后均距差','图组95%'],
         [[k,x['eligible'],x['both_multigeometry'],x['superset_repeated']['C0'],x['superset_repeated']['C2'],
            x['superset_multiE3']['C0'],x['superset_multiE3']['C2'],x['within_geometry_difference'],
            f_ci(x['interval'],'raw95')] for k,x in allg.items()])
    report('same_graph_geometry_results','同周期图分层重构输出',
        gtab,
        grid(['队列','图组','组成','C0请求','C2请求','C0 E3','C2 E3','C0均距','C2均距','状态'],
         [[k,r['key'][-1],r['key'][3],r['C0']['n_requests'],r['C2']['n_requests'],r['C0']['n_E3'],
           r['C2']['n_E3'],r['C0']['geometry']['pair'],r['C2']['geometry']['pair'],
           '未决' if any(r[a]['match_unknown'] for a in ARMS) else '已双向配对'] for k,v in allg.items() for r in v['groups']]),
        '[逐图组证据含角距离、近邻和晶格观测](../periodic_graph/same_E2_geometry.json)')
    report('same_graph_geometry_diversity','同图 E3 多样性与解释边界',gtab,
        '同图重复请求按不同字符串和相同字符串分别计数。保留全部 E3 和几何距离，'
        '同图的不同序列可能改变后端输入的边/节点顺序。现有同图跨臂区间只对两侧都有可比结构的图组定义，H2 ≥20 未通过时不得推广。',
        '[组级目录](../periodic_graph/same_E2_geometry.json) · [CPU固定字符串重复](P71_reconstruction_randomness.md)')
    rep=rr['rows']
    report('reconstruction_randomness','同一 SLICES 的 CPU 后端种子重复',
        grid(['案例','队列','组成','E2组','种子数','完整CIF','合理数','E3不同数','合理重复均距'],
          [[r['case'],r['part'],r['formula'],r['E2'],r['planned'],
          f"{r['full']}/{r['planned']}",r['reasonable'],r['n_E3'],r['mean_geometry']] for r in rep]),
        rr.get('source','可比较重复不足。'),
        '该观察限于冻结初始化。其它初始晶胞和坐标的敏感性未测。',
        '[逐组结果和匹配](../reconstruction/randomness_summary.json) · [冻结种子计划](../manifests/reconstruction_repeats.json)')
    report('cell_size_matching','原胞节点、晶胞大小和距离敏感性',
        '节点 n 来自原生图，CIF 原子数和重建后的原胞数分别存档。物理长度、角度、体积保持为输出。'
        '等量时按任务/条件/晶系/训练 Seed 匹配，再作节点与体积标准化。分桶是结果分层。',
        grid(['标准化','共同分层','n/臂','平均距离差','条件范围'],
          [[x['matching'],x['strata'],x['n_each'],x['mean_delta'],interval(x['empirical_interval'])]
           for x in ad['partial_size_sensitivity']]),
        '【由数据推断】原生节点数与距离的关系和体积的关系各自估计。条件关联和标准化与因果混杂份额不同。'
        '重建后的晶胞参数没有进入组成前缀。',
        '[节点体积关联](../statistics/summary.json) · [原胞验证和 CIF](../geometry/catalogue.json)')


def diversity(s,ad,rr):
    levels=s['details']
    comp=[];top=[];nov=[];cl=[]
    for phase,w in levels.items():
        for a,z in w.items():
            c=z['composition'];g=z['graph_any'];p=z['proxy']
            comp.append([phase,a,z['requests'],z['unique'],z['formulas'],c['entropy'],c['effective'],c['top10'],c['hhi'],z['rare']])
            top.append([phase,a,z['geometry_n'],z['E2'],z['E2_normalized'],g['types'],g['effective'],
                        g['entropy'],g['top10'],g['repeat']])
            nov.append([phase,a,z['unique'],z['strict'],z['strict'],z['expanded'],p['n'],p['eligible'],p['MAE'],p['hit35']])
    report('composition_diversity','经验组成覆盖与均匀度',
        grid(['轨道','臂','请求','E3唯一','组成数','熵','有效种数','Top10','HHI','标记稀有组成数'],comp),
        '统计是对扣除重复晶体后的经验目录。绝对覆盖随成功样本数改变。另存未去重合理端点频数。'
        '稀有组成定义为冻结监督库频数为 1，库外组成单列于结构证据。',
        '[组成分层逐组](../composition/matching_strata.json) · [分布统计](../statistics/summary.json)')
    report('periodic_graph_diversity','周期电压多重图覆盖与重复',
        grid(['轨道','臂','可读几何','E3唯一中原始E2','去除全重复边敏感性E2','全合理E2','E2有效数','熵','Top10','重复率'],top),
        '精确 E2 的标签、方向、周期电压、平行边和原生自环均见端点记录。未知不计为新图。'
        '表中有效数、熵、Top10 和重复率以所有具有认证 E2 的合理请求计。',
        '[证书与索引](../periodic_graph/equivalence_witnesses.json.gz) · [P70 归一敏感性](../periodic_graph/normalized_equivalence_witnesses.json.gz)')
    for phase,c in s['clustering'].items():
        for a in ARMS:
            q=c.get(a)
            if q:cl.append([phase,a,q['types'],q['largest'],q['entropy'],q['effective'],q['singleton'],levels[phase][a]['nearest'],c['shared']])
    mix=ad['mixture']
    report('structure_distribution','几何匹配簇、近邻和新增端点构成',
        grid(['轨道','臂','几何簇','最大簇占比','簇熵','有效簇数','单例簇占比','最近邻','共有簇'],cl),
        grid(['自然生成','两臂都成功请求','各臂独有 E3','共同请求均距','独有目录平均距离','完整均距'],
            [[a,x['common_requests'],x['exclusive_n'],x['raw_common_geometry'],x['parts'][-1]['mean'],x['actual']] for a,x in mix.items()]),
        '【已直接核查】两臂合并按原冻结 .20 完全链接聚类，簇的实体重复数与原始组 n 分开。'
        '自然队列每臂共同成功端点和该臂独有端点重新构造唯一目录后分解。'
        '新增构成描述属于对观察端点的归纳。',
        '[自然新增/共同构成](../statistics/natural_admission.json) · [每臂簇成员](../geometry/natural_cluster_assignment.csv)')
    report('novelty_results','参考库新颖性和形成能代理边界',
         grid(['轨道','臂','E3唯一','已知暴露库外','旧1903库外','扩展23583库外','形成能代理可用','形成能子任务全部','MAE','代理0.35命中数'],nov),
         '旧监督库即 P65 核验的 1,903 个已知训练暴露结构。扩展库另含 21,680 个非训练暴露证据的外部档案。'
         '疑难匹配保留并影响新颖性分母内结论。形成能仅为历史代理定义，分公式 MAE 和命中记录在 JSON，可用样本与全请求分母并列。'
         '未评价带隙 DFT 或物理稳定性。',
         '[参考库身份及逐端点匹配](../geometry/catalogue.json) · [每公式代理](../statistics/summary.json)')


def statistics_reports(s):
    n=s['details']
    b=s['bootstrap']
    report('bootstrap_results','分层 Bootstrap 区间',
        '自然/开发使用组成前的请求组分层，每处重抽同样数量的原组，计算 E3 去重、参考命中、结构几何和 E2。'
        '组成前缀按 30 个组成组完整重抽。同图分析按认证周期图组，见结果页。统计请求种子维固定，未把结构对作为独立样本。',
        grid(['队列','指标','重复','原始95%','中心化95%'],[[k,v,x['n'],f_ci(x,'raw95'),f_ci(x)] for k,z in b.items() for v,x in z.items()]),
        '[自然组分布](../statistics/natural_group_bootstrap.csv) · [组成组分布](../statistics/anchor_group_bootstrap.csv)')
    prep=read('geometry/preparation_receipt.json')
    r=read('reconstruction/receipt.json')
    report('missing_data_analysis','分母、未决结构与重构失败',
        grid(['队列','臂','总请求','解析','完整CIF','合理','可读几何','优化未收敛（明示False）'],
          [[part,a,x['requests'],x['parsed'],x['full'],x['reasonable'],x['geometry_n'],x['convergence_false']]
           for part,v in n.items() for a,x in v.items()]),
        grid(['队列','臂','终端记录类别','数量'],[[part,a,reason,k] for part,v in n.items() for a,x in v.items()
                                                 for reason,k in sorted(x['statuses'].items())]),
        f"CPU 收据 {r['done']} 条，单候选外守卫 {r['timeout_s']} 秒。E3 方向分歧 {prep['one_way_e3']} 对，"
        f"E3 比较异常/超时 {prep['unknown_e3']}，E2 未决 {prep['unknown_e2']} 个。"
        '节点漂移的组成前缀请求保留原 Token，未进入原生重构。解析和 CIF 的失败分母与物理唯一目录分别列示。'
        '预检 SHA 接口、图指标索引序列化和重构重复的入口错误已隔离保留。纠正入口后沿用相同数据与种子。全部 GPU 对照只执行一次。'
        '首次重复评估曾误传复合记录，导致 24 条在重构前报错；纠正后从原始 Token 记录按同计划完成。',
        '[重复入口失败原证据](../reconstruction/randomness_engineering_failure.json) · [入口报错](../logs/reconstruction_repeats_duplicate_keys_failure.log)',
        '[全状态/算力收据](../reconstruction/receipt.json) · [匹配异常清单](../geometry/preparation_receipt.json) · [分任务和训练 Seed 的 CPU 账本](../reconstruction/task_seed_accounting.csv)')


def final(s,ad,rep):
    h=read('historical_audit/P70_recomputed.json')
    d=s['details']
    coverage=s['cover']['natural']['1']
    graphs=s['graph_geometry']
    gate_n=coverage['ge5']>=30 and coverage['support_ge5']>=150
    gates_g={a:y['eligible']>=20 for a,y in graphs.items()}
    alt=s['anchored_balanced']
    eq=s['natural_balanced']
    mix=ad['mixture']
    value=alt['point']['difference_E2_effective']
    block=alt['bootstrap']['difference_E2_effective']['raw95']
    if block and block[1]<0:
        top_summary='已完成且两臂等量的组成组内，有效 E2 数观察下降。'
    elif block and block[0]>0:
        top_summary='已完成且两臂等量的组成组内，有效 E2 数观察增加。'
    else:
        top_summary='已完成且两臂等量的组成组内，有效 E2 数的区间未给出明确变化。'
    gd='；'.join(f"{k} 有 {v['eligible']} 个双臂重复 E2 组，"
                f"其中 {v['both_multigeometry']} 个两边都有多个 E3" for k,v in graphs.items())
    tr='；'.join(f"{k} C0/C2 {v['C0']['strict']}/{v['C2']['strict']} 严格库外和 "
                f"{v['C0']['expanded']}/{v['C2']['expanded']} 扩展库外" for k,v in d.items())
    adjudication='INCONCLUSIVE' if not gate_n or not any(gates_g.values()) else '需要读取独立层证据'
    additional=read('statistics/C2_additions_against_C0.json')
    natural_add=additional['classification']['all_observed_C0']
    labels=[
        ('COMPOSITION_UNSEEN_IN_C0','C0 经验目录未见该约分组成'),
        ('NEW_E2_GIVEN_COMPOSITION','C0 已见组成，未见该认证 E2'),
        ('SAME_E2_DIFFERENT_E3','C0 已见 E2，本端点是不同 E3'),
        ('C0_E3_MATCH','已有等效 E3'),
        ('E3_UNRESOLVED','E3 未决'),
        ('E2_UNRESOLVED','E2 未决')]
    att_grid=grid(['C2 相对共同成功目录的额外 E3','对全部 C0','对同任务、条件、晶系和节点的 C0'],
                 [[label,natural_add.get(k,0),additional['classification']['same_task_condition_system_nodes'].get(k,0)]
                  for k,label in labels])
    actual=[]
    for shift,z in d['natural'].items():
        actual.append([shift,z['requests'],z['reasonable'],z['unique'],z['formulas'],z['E2'],z['nearest']])
    report('root_cause_decision','分层根因判定',
        f"**{adjudication}。** 本轮覆盖门结论适用于组成和同拓扑几何的机制归因。"
        '历史整体混合分解独立成立。',
        grid(['层次','C2−C0 的证据','覆盖量','统计区间','判定'],
         [['组成多样性',f"{d['natural']['C0']['formulas']}→{d['natural']['C2']['formulas']} 个约分组成",
             f"{coverage['shared']} 共同层，{coverage['ge5']} 达 5/臂",
             f_ci(s['bootstrap']['natural']['formulas']), '经验覆盖；严格自然同组成门'+('通过' if gate_n else '未达')],
          ['同组成周期图',f"{fmt(value)} 等量有效 E2 点差",
             f"{len(alt['details'])} 个成功子集分层",interval(block),top_summary],
          ['同周期图几何',gd,'H2按轨道独立',None,
             '两侧至少各两条请求后，还需两侧独立 E3，覆盖门 '+str(gates_g)],
          ['重构器敏感性',
           f"{sum(r['n_E3']>=2 for r in rep['rows'])} 组跨种子得到多个 E3",
           f"{sum(r['planned'] for r in rep['rows'])} 个固定 tape 种子",
           None,'原冻结初始化的重复性边界']]),
        f"【已直接核查】P71 自然组共同成功请求 {mix['C2']['common_requests']}，C0/C2 因此对应的唯一目录内均距 "
        f"{mix['C0']['parts'][0]['mean']:.5f}/{mix['C2']['parts'][0]['mean']:.5f}。C2 新增 E3 代表 "
        f"{mix['C2']['exclusive_n']} 个，涵盖 {mix['C2']['exclusive_composition']['types']} 个约分组成、"
        f"{mix['C2']['exclusive_E2']['types']} 个原始 E2，新增成员间均距 {mix['C2']['parts'][-1]['mean']:.5f}。",
        att_grid,
        '【已直接核查】上述新增结构均相对所观察的 C0 目录作定义。完整 C0 作主对照，'
        '同条件同节点是支持更窄的敏感性。两臂总成功数不同，因此不能将经验未见等同于在 C0 生成分布上概率为零。',
        '[C2 新增端点逐条分类](../periodic_graph/C2_addition_classification.csv)',
        f"【已直接核查】P70 第三分量 {h['cross']:.8f}，三项封闭复算 {h['E3_full']:.8f}。"
        '【由数据推断】已证实的目录距离差可以来自进入目录的组成、节点数和晶体分布。自然、组成前缀和重构重复分别给出可识别范围。',
        '[目录构成](P71_structure_distribution.md) · [组成配额与规模](P71_composition_coverage.md) · [逐图分类](P71_same_graph_geometry_results.md)')
    report('next_algorithm_recommendation','第二核心算法和后续诊断准入',
        f"**结论 {adjudication}。保留 C2 作为第一核心候选，第二个核心算法暂缓选型。**",
        '【由数据推断】优先完善结构覆盖这个计算机问题的估计量。评估合理唯一结构／请求、固定规模的组成覆盖，'
        '以及同组成有效 E2 数。把上游输出是否合法和合法后分布如何变化分开测。',
        '若要获得真正固定节点的可比反事实，需要另设共享的节点结束控制，首先验证与原生语法的接口，'
        '将其作为新条件模式对比当前预填模式。不同起点的同图几何实验需有显式初始化 API 和独立组，单独预算。',
        '只有同组成下观察到可重复的周期图损失，才考虑 Graph VAE 或 Graph Diffusion。'
        '只有同 E2 存在重复、不同几何构型并显示可比较损失，才考虑 Equivariant Geometry Generation。'
        '组成条件生成仅在固定组成或自然覆盖真有损失证据时进入候选。MMR、DPP 和 FPS 继续作为离线选择基线。',
        '强训练基线 K2 Parallel MTP，强推理基线 Frozen MatterGPT + C2 + Temperature 1.08。')
    repeat_num=sum(r['planned'] for r in rep['rows'])
    repeat_e3=sum(r['n_E3']>=2 for r in rep['rows'])
    p0,p2=[d['natural'][a] for a in ARMS]
    diff=p2['reasonable']/p2['requests']-p0['reasonable']/p0['requests']
    rr=s['correlations']['natural']
    union=[x for x in ad['partial_size_sensitivity'] if x['matching']=='node_n_volume_bin'][0]
    dedup_stats=f"{p0['unique']}/{p2['unique']} 合理唯一，{p0['E2']}/{p2['E2']} 个原始多重边 E2 类。"
    anchored_ci=f_ci(alt['bootstrap']['difference_E2_effective'],'raw95')
    answers=[
        '能。逐请求 ID、原 CIF、SHA、P70 距阵索引和跨请求 E3 代表别名均已保存。',
        f"{h['cross']:.8f}，共有 13,529 个共同—新增结构对。",
        f"能。原目录 {h['E3_full']:.15f}，复算残差 {h['recomputed_diff']:.2e}。",
        f"正式严格自然覆盖 {coverage['shared']} 层，其中达到两臂各 5 个 E3 的为 {coverage['ge5']} 层；覆盖门 {'通过' if gate_n else '未达'}。",
        f"自然合理唯一目录约分式 {p0['formulas']}→{p2['formulas']}。点计数反映经验覆盖与成功率的共同变化。",
        f"有。不同合格请求在同一组成前缀下确实得到不同 E2。C0/C2 合计 E3 唯一目录中的 E2 为 {d['anchored']['C0']['E2']}/{d['anchored']['C2']['E2']}，逐组成结果另列。",
        f"{top_summary} 等量 E2 有效数差 {fmt(value)}，95% {anchored_ci}，对应 {len(alt['details'])} 个成功子集。",
        gd+'。具体三维重复见逐组报告。',
        f"同 tape 的 {repeat_num} 次 CPU 种子重放中有 {repeat_e3} 个案例出现多个 E3。"
        '同图的不同 tape 导致表示次序和几何优化输入也可能不同，未能拆开模型表示多样性与后端实现的独立效应。',
        f"节点数与全目录距离的 Spearman ρ（C0/C2）{fmt(rr['C0'].get('nodes',{}).get('rho'))}/{fmt(rr['C2'].get('nodes',{}).get('rho'))}。"
        '节点数标准化结果支持报告关联，因果影响尚未识别。',
        f"体积和节点联合分层 n={union['n_each']}/臂，均距差 {fmt(union['mean_delta'])}，"
        '体积属于输出，不能据此认定它是输入混杂变量。',
        f"C2 独有自然目录覆盖 {mix['C2']['exclusive_composition']['types']} 个组成，Top10 占比 "
        f"{fmt(mix['C2']['exclusive_composition']['top10'])}。结合 P70 已核对的 163 个额外目录成员，没有高频组成单独占据主导的证据。",
        f"C2 自然独有目录的认证 E2 种类 {mix['C2']['exclusive_E2']['types']}，重复占比 {fmt(mix['C2']['exclusive_E2']['repeat'])}。"
        f"对全部观察到的 C0，{natural_add.get('COMPOSITION_UNSEEN_IN_C0',0)} 条属于未见组成，"
        f"{natural_add.get('NEW_E2_GIVEN_COMPOSITION',0)} 条是已见组成下的新 E2，"
        f"{natural_add.get('SAME_E2_DIFFERENT_E3',0)} 条是已见 E2 下的新几何。", 
        gd+'。覆盖量限制几何距离结论。',
        '证据不足。两臂均可估的同图不同几何结构数受限，不能确立模式坍缩，也不能证明等价。',
        f"现有自然共同覆盖受限。组成前缀筛后 {top_summary} 该结果不外推到全部请求或全部材料组成。",
        f"P70 复算成立。P71 自然臂共同成功 {mix['C2']['common_requests']} 请求，C0/C2 共同请求均距 "
        f"{fmt(mix['C0']['raw_common_geometry'])}/{fmt(mix['C2']['raw_common_geometry'])}，"
        f"C2 独有 {mix['C2']['exclusive_n']} 个 E3，独有之间均距 {fmt(mix['C2']['parts'][-1]['mean'])}。结合完整混合权重解释。",
        '未复现。P69 MMR 对最高似然仅有 3 个严格同组成层、各 6 个结构，DPP−MMR 2 层、各 4 个，FPS−MMR 1 层、各 2 个。其候选选择实验不并入 P71。',
        tr+'。新颖性定义以指定参考库为限。',
        '当前证据不足。需要在同组成条件下验证有效周期图损失。',
        '当前证据不足。需要可重复的同组成 E2 覆盖损失和等预算验证。',
        '当前证据不足。至少需看到有相同拓扑且不同几何的组在两臂均能比较。',
        '可以优先把它作为控制诊断。现有经验组成覆盖格局尚未给出训练一个新组成控制算法的依据。',
        '暂不选择第二个核心算法。最值得明确的是固定有效结构预算下的周期图覆盖与终端合法性权衡。']
    g=read('logs/gpu_end.json')
    rec=read('reconstruction/receipt.json')
    report('final_decision','P71 最终决策及 24 项回答',
        f"**{adjudication}。** C2 的自然生成合理率增加 {100*diff:.2f} 个百分点。"
        '严格同组成和同周期图几何的覆盖仍是机制解释的限制。',
        grid(['臂','自然请求','合理','合理唯一','组成','E2','最近邻'],actual),
        f"【由数据推断】组成前缀 equal-count 有效 E2 差 {fmt(value)}，95% {anchored_ci}，"
        f"涉及 {len(alt['details'])} 个组成。任何同图结论按图组分层。",
        att_grid,
        '[C2 新增端点逐请求分类](../periodic_graph/C2_addition_classification.csv)',
        '### 24 项回答\n\n'+'\n\n'.join(f'{i}. {v}' for i,v in enumerate(answers,1)),
        f"### 资源账本\n\n【已直接核查】设备 {g['cards']}，持卡 {g['gpu_h']:.4f} GPU·h。"
        f"重构终端记录 {rec['done']} 条，动态 {rec['workers']} 个 CPU worker，统一 90 秒超时。"
        '仅冻结模型推理与既有重构，未训练、未修改历史阈值。'
        '统计是已有三个训练 Seed 固定权重下的请求组推断。',
        '[六张表与证据入口](../README.md) · [根因判定](P71_root_cause_decision.md) · [逐图几何](P71_same_graph_geometry_results.md)')
    summary=[]
    for phase,v in d.items():
        for arm,x in v.items():
            summary.append(dict(track=phase,arm=arm,requests=x['requests'],reasonable=x['reasonable'],unique=x['unique'],
                                strict=x['strict'],expanded=x['expanded'],compositions=x['formulas'],E2=x['E2'],
                                E2_normalized=x['E2_normalized'],pair=x['pair'],nearest=x['nearest']))
    table('reports/P71_experiment_summary.csv',summary)
    (H/'README.md').write_text(
       '# P71 组成、周期图与几何诊断\n\n'
       f'**{adjudication}**。P70 交叉距离 {h["cross"]:.6f}。'
       f'P71 正式自然请求 {p0["requests"]}/{p2["requests"]}，合理 {p0["reasonable"]}/{p2["reasonable"]}。'
       f'P71 固定节点输入每臂 {d["anchored"]["C0"]["requests"]} 条。严格自然有效共同组 {coverage["ge5"]}。'
       f'GPU 使用 {g["gpu_h"]:.4f} GPU·h。\n\n'
       '六个结果表分别在 [历史混合](reports/P71_P70_cross_distance_decomposition.md)、'
       '[自然生成](reports/P71_natural_generation_results.md)、[固定组成](reports/P71_composition_anchored_results.md)、'
       '[同图几何](reports/P71_same_graph_geometry_results.md)、[后端重构重复](reports/P71_reconstruction_randomness.md) 及 '
       '[根因判定](reports/P71_root_cause_decision.md)。\n\n'
       '[最终报告与24项回答](reports/P71_final_decision.md) · [CSV](reports/P71_experiment_summary.csv) · [分层诊断图](figures/summary.pdf) · [SHA256](SHA256SUMS)\n')


def main():
    historical()
    s=read('statistics/summary.json')
    ad=read('statistics/natural_admission.json')
    rr=read('reconstruction/randomness_summary.json')
    protocols(s)
    result_reports(s,ad,rr)
    diversity(s,ad,rr)
    statistics_reports(s)
    final(s,ad,rr)


if __name__=='__main__':main()
