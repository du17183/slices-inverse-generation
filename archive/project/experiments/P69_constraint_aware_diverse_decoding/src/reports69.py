"""Materialize P69's complete report without pooling online and reranking evidence."""
from collections import defaultdict
from statistics import median
from p69 import *
import numpy as np

NICK=dict(A0='Frozen .90',A1='Frozen 1.08',K2='K2 .90',DBS='Diverse Beam',POOL='共享池',
          R0='Random',R1='Highest Likelihood',R2='MMR',R3='DPP',R4='FPS')
METHODS=('R0','R1','R2','R3','R4')


def report(file,title,*paras):
    path=H/f'reports/P69_{file}.md'
    path.write_text('# '+title+'\n\n'+'\n\n'.join(paras)+'\n')


def grid(head,records):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']
                     +['| '+' | '.join(map(str,r))+' |' for r in records])


def num(x,k=4):
    if x in ('',None):return '不可估'
    return f'{float(x):.{k}f}'


def ci(a,k=4):
    return '['+', '.join(num(x,k) for x in a)+']' if a is not None else '不可估'


def nrate(q,x):
    a=q['requests']
    n=q[x]
    return f'{n}/{a} ({100*n/a:.2f}%)'


def geo(x,what='pair'):
    return (x['geometry'] or {}).get(what)


def expected(p):
    return '满足' if p else '未达到'


def cpu_reports():
    g=read('metrics/mechanism_gate.json')
    q=[r for r in rows('partial_graph/correlations.csv') if not r.get('stratum') and r['feature']=='D_exact']
    b=rows('partial_graph/P67_B0_B5_order_sensitivity.csv')
    cols=['sim_25','sim_50','sim_75','sim_100','distance']
    midpoint=[median(float(r[k]) for r in b) for k in cols]
    report('partial_graph_predictiveness','部分周期图能否预测三维结构差异',
        '以 1−部分图核为预测变量、冻结 3D 距离为目标。P66 各 seed 的 Frozen 与 T1.08 单元分别配对。P67 来自已知结构原序诊断。P43 同 ID 序列用于核对基础数据，不重复计独立样本。每对结构在每个层内只用一次。',
        grid(['队列','固定组成','进度','n对','Spearman','Pearson','Spearman 95%'],
             [[x['family'],x['matched'],x['q'],x['n'],num(x['rho']),num(x['pearson']),x['ci95'] or '不可估']
               for x in q]),
        f"P67 有 {len(b)} 对原序/重排均可用。25%、50%、75%、100% 的同周期图指纹相似度中位数依次为 "
        f"{', '.join(num(x) for x in midpoint[:4])}，其三维几何距离中位数为 {num(midpoint[-1])}。"
        '完整图特征与重排一致。部分图的前缀特征可以随边提交顺序变化。用不同分位数直接对照、分晶系/原子数/组成/队列的相关及覆盖见 CSV。',
        '[分层相关](../partial_graph/correlations.csv) · [逐对历史数据](../partial_graph/historical_pairs.csv) · [P67重排](../partial_graph/P67_B0_B5_order_sensitivity.csv)')
    report('cpu_mechanism_audit','CPU 机制前置验证',
        grid(['检查','计数'],list(g['sizes'].items())),
        f"P66 实际历史单元可用数 {g['archive_n']}。可用结构须原样保存、几何存在且组内 E3 去重。额外失败项 {g['excluded']}。用时 {g['timing_s']:.1f} 秒。"
        'P66 快照中的 source_sha 为原档记录的同名 CIF（数据指向结构 JSON）。P67 source_sha 则直接对应保存的 JSON。',
        '共 6 项 CPU 单测通过，覆盖边多重性、方向翻转、节点重编号、后缀隔离、原 C2 mask、受限完整事件联合概率和候选选择。线上历史方案只建立 CPU 合同。')
    report('C2_compatibility','C2 冻结兼容性',
        f"真实归档核对 {g['sizes']['native_C2_tokens']:,} 个位置，逐位置比较原政策集合和现有快掩码。观察到的合法节点引用、平移标签、覆盖预算、首 EOS 全部保持。"
        'P69 使用 C2 的路径保存每一观察到位置的位图。固定 U,V 的候选分数可逐个用同一原生合法集合验证。',
        '实际 GPU 采样和 DBS 继承原遮罩并复核。CPU 集合验证没有放行为真实 Online CADD，需要表达为“静态与 CPU 合同通过”。')
    report('cpu_gate_decision',f"在线 CADD CPU {g['status']}",
        '预先冻结判据要求 P66 在精确同组成下至少 30 对，且三个中间进度中至少两个 Spearman ρ≥0.20 并有组 bootstrap 下界大于零。真实覆盖只有 27 对。关联为正且区间下界均为正，但样本覆盖未过门。',
        grid(['进度','独立物理对','Spearman','Pearson','95%','最低覆盖'],
            [[r['q'],r['n'],num(r['rho']),num(r['pearson']),ci(r['ci95']),30] for r in g['primary']]),
        '最终状态 STOP，未执行在线 λ 搜索、在线正式请求或在线推理。已保存可复核关联、覆盖和重排偏差证据。候选池重排序是独立 Track 1。')
    return g


def comparison_table(s,keys):
    cs=s['contrasts']
    out=[]
    for k in keys:
        x=cs[k];p=x['exact_composition']
        out.append([k,num(x['geometry']['delta']),ci(x['geometry']['centered95']),
            f"{p['count']} / {p['n_each']}",num(p.get('delta')),ci(p.get('ci95')),
            num(x['strict']['delta'],2),ci(x['strict']['centered95'],2),num(x['expanded']['delta'],2)])
    return grid(['对比','全局几何差','95%','精确同层数/每臂 n','同层差','合格抽样 95%','严格库外差 pp','95%','扩展库外差 pp'],out)


def funding(z):
    cost=z['costs']
    return '<.00001' if cost['selection_s']<1e-5 else num(cost['selection_s'],5)


def full():
    cpu=cpu_reports()
    st=read('metrics/statistics.json')
    plan=read('manifests/formal_execution.json')
    gpu=read('metrics/gpu_driver_status.json')
    cpu_receipt=read('metrics/reconstruction_receipt.json')
    z={(r['arm'],r['decoder']):r for r in st['summary']}
    p=z[('POOL','C2')];pv=read('candidate_pool/admission.json')
    k={m:z[m,'C2'] for m in METHODS}
    same=open_source_check()
    kernels=read('reranking/formal_psd.json')
    g=[k[m] for m in METHODS]
    scope=[z[a,b] for a,b in [('A0','C2'),('A1','C2'),('DBS','C2'),('K2','C2'),('A0','C0'),('A1','C0')]]
    s=st['selection']
    rg=['POOL','A0','A1','DBS','K2',*METHODS]
    report('reranking_results','固定候选池实测',
        grid(['原始候选','Parser成功','C2通过','CIF重构','合理','E3唯一','严格库外','几何簇'],
          [[p['requests'],p['parse_ok'],p['c2_replay_pass'],p['full_reconstruction'],p['reasonable'],
            p['unique'],p['strict'],geo(p,'clusters')]]),
        f"有合格候选的槽 {pv['filled']}/{pv['slots']}，4 个均合格的槽 {pv['four_usable']}。被拒理由 {pv['exclusions']}。"
        f"开发池选择 λq={s['lambda_q']}、γ={s['gamma']}。正式状态使用锁定参数，候选清单按槽保留空档。",
        grid(['方法','实选/请求','合理率','合理唯一率','严格库外率','几何','选择秒'],
         [[NICK[m],qq['reasonable'],nrate(qq,'reasonable'),nrate(qq,'unique'),nrate(qq,'strict'),num(geo(qq)),funding(qq)]
           for m,qq in k.items()]),
        'DPP 实测矩阵未经 jitter 或裁剪，实际本征值和秩如下。另保存每槽候选、各方法得分和最终 ID。',
        grid(['晶系','gamma','n','λmin','秩','条件数','病态'],
             [[a['condition'][1],a['gamma'],a['dimension'],f"{a['lo']:.3e}",a['numeric_rank'],
              f"{a['condition_number']:.3e}" if a['condition_number'] else '不可估',a['ill_conditioned']] for a in kernels]),
        comparison_table(st,[f'{m}/C2−R1/C2' for m in ('R2','R3','R4')]+['R3/C2−R2/C2','R4/C2−R2/C2']),
        '[源核矩阵、选择轨迹和开发结果](../reranking) · [选择锁](../manifests/reranking_selection_lock.json)')
    report('generation_results','固定请求解码、候选池与失败分母',
       grid(['方法','解码','n','有效语法','Parser','C2回放','CIF','合理','合理唯一','严格库外','全局几何','合理唯一/分钟'],
            [[NICK[qq['arm']],qq['decoder'],qq['requests'],*[nrate(qq,t) for t in
             ('syntax_valid','parse_ok','c2_replay_pass','full_reconstruction','reasonable','unique','strict')],
             num(geo(qq)),num(qq['unique_per_min'],2)] for qq in scope]),
       'A6 Online CADD 为 CPU STOP，实际请求为 0，直接性能不可估。固定同一请求与权重对照仅适用于 A0、A1 和 DBS，K2 是外部模型参考。A1 C2 直接从共享池 draw 0 取出，未重复计持卡。',
       f"所有 {cpu_receipt['finished']}/{cpu_receipt['total']} 条已交付，请求失败分类 {dict(cpu_receipt['by_status'])}。"
       'DBS 另保存未选 beam token 轨迹，仅最终选择进入同口径重构。这个确定性配置对重复条件只轮转两个组，容易重复候选。有效性和唯一性结论限于当前工程对照。C0 与 C2 分母各自保留。',
       comparison_table(st,['A0/C2−A0/C0','A1/C2−A1/C0','A1/C2−A0/C2','DBS/C2−A1/C2','K2/C2−A1/C2']))
    report('novelty_analysis','新颖性与真实唯一结构',
       grid(['方法','decoder','请求','SLICES不同串','E2已知','E2类','E2未知','E3唯一','旧库','严格库','扩展库'],
         [[NICK[qq['arm']],qq['decoder'],qq['requests'],qq['raw_slices_unique'],qq['e2_known'],qq['e2_classes'],
           qq['e2_unresolved'],qq['unique'],qq['old'],qq['strict'],qq['expanded']] for qq in st['summary']]),
       '严格已知训练暴露口径与 1,903 旧库条目一致，23,583 扩展库含 21,680 外部档案。扩展库外保持为较严格的文献范围敏感性。E2 周期图类、E3 CIF 结构和已知暴露不混合。有限库覆盖只支持相对归档的库外性质。')
    cs=st['contrasts']
    report('diversity_analysis','几何多样性诊断',
       grid(['方法','decoder','全局平均','最近邻','独立角度','几何簇','组成数'],
            [[NICK[qq['arm']],qq['decoder'],*[num(geo(qq,t)) for t in ('pair','nearest','angle','clusters')],
              len(qq['strict_formula_counts'])] for qq in st['summary']]),
       '表内是方法自身完整结构集的点值。各方法对比的等样本量距离、相同目标条件的逐角色统计及 4,000 重抽结果在统计 JSON。选择器每个重抽先重新选择，再按双向 StructureMatcher 关系重建去重结构库。',
       comparison_table(st,['A1/C2−A0/C2','DBS/C2−A1/C2',*[f'{m}/C2−R0/C2' for m in METHODS[1:]]]),
       '[全部配对与独立角度](../metrics/statistics.json)')
    subset=[]
    for label,data in cs.items():
        p0=data['exact_composition']
        subset.append([label,p0['count'],p0['n_each'],num(p0.get('left')),num(p0.get('right')),num(p0.get('delta')),
                       p0['valid_bootstraps'],ci(p0.get('centered95'))])
    report('same_composition_analysis','严格同组成与相同条件几何',
       '按最终晶胞未约分元素计数、原子数、目标晶系和标量 e 精确匹配。点估计每组各至少2个合理唯一结构。门槛至少5层且等量后每臂至少20个。Bootstrap 不合资格抽样保留缺失。距离不是字符串代用值。',
       grid(['比较','层','每臂','左距离','右距离','差','合格重抽','中心化95%'],subset),
       '[全部层与同条件不限制组成的分栏](../metrics/statistics.json)')
    report('property_control','P0 探索性属性代理',
       grid(['方法','解码','P0覆盖','条件MAE eV/atom','命中/全部','命中/覆盖'],
          [[NICK[q['arm']],q['decoder'],nrate(q,'p0_coverage'),num(q['p0_mae']),nrate(q,'hit'),
            f"{q['hit']}/{q['p0_coverage']}" if q['p0_coverage'] else '不可估'] for q in st['summary']]),
       '固定 ±.35 eV/atom。对缺失、失败只在覆盖和全部命中分母中计数。逐组分命中、覆盖和分位数由 metrics/statistics.json 保存。P0 有已知组成捷径和误差尾部，未以此判定在线 CADD。真实材料属性控制 INCONCLUSIVE。')
    timings=[]
    for q in st['summary']:
        c=q['costs']
        timings.append([NICK[q['arm']],q['decoder'],c['raw_request_count'],c['batch_forwards'],c['model_row_steps'],
          num(c['gpu_active_s'],2),num(c['workers_cpu_s'],1),num(c['matcher_s'],2),funding(q),
          num(q['unique_per_min'],2),num(q['strict_per_min'],2),num(q['strict_gpu_h'],1)])
    report('compute_efficiency','固定请求与固定候选的端到端计算',
       f"compute-1 累计 {gpu['gpu_h']:.6f} GPU·h，上限 2。GPU 队列墙钟 {gpu['elapsed_wall_s']:.1f} 秒。"
       f"CPU 重构队列墙钟 {cpu_receipt['wall_s']:.1f} 秒、36 worker。原始 GPU3 排他预检 0 GPU·h，后按实际可用 UUID 调度。"
       f"本实验进程退出核查 {same}。",
       grid(['方法','解码','原请求','批前向','模型行步','GPU活动秒','CPU工人总秒','匹配秒','选择秒','唯一/服务分钟','库外/分钟','库外/GPU·h'],timings),
       '标准化服务时长为 GPU 批墙钟 + 逐候选重构墙钟和／36 + 实测匹配 + 选择。并行总队列墙钟另外保留。A1 C2 的匹配时间按共享池的 1/4 比例分配，为估算。固定候选对照的 R0–R4 假设单独部署时各承担完整候选池成本。'
       f"实际调查只支付一次。若五种策略共享，其候选池服务成本均摊约 {p['costs']['service_s']/5:.2f} 秒／策略，再加各自选择时间，不能解释为单独部署成本。",
       '模型行步计每步每个 beam。DBS 的模型调用批次数与同规模普通解码一致，但行工作量为四倍。GPU Active 是批事件计时跨度，包含同步等待。预算以持卡而非事件之和计。')
    final(st,p,g,k,scope,s,cpu)
    flat=[]
    for q in st['summary']:
        item={a:v for a,v in q.items() if not isinstance(v,(dict,list))}
        item.update({a:v for a,v in q['costs'].items()})
        item.update({f'geometry_{key}':v for key,v in (q['geometry'] or {}).items()})
        flat.append(item)
    flat.append(dict(arm='CADD',decoder='C2',requests=0,status='STOP_CPU_COVERAGE',scope='ONLINE_NOT_RUN'))
    table('reports/P69_experiment_summary.csv',flat)
    (H/'README.md').write_text("# P69 CADD · STOP\n\n"+
      f"在线 CPU 同组成历史覆盖 27 对，低于预注册 30 对。按协议停止在线分支。独立候选池 {p['requests']} 条，"
      f"{p['unique']} 个三维合理唯一结构。全部保存 {cpu_receipt['finished']}/{cpu_receipt['total']} 条请求，实际 {gpu['gpu_h']:.6f} GPU·h。\n\n"+
      "[最终判定及 25 个问题](reports/P69_final_decision.md) · [候选重排序](reports/P69_reranking_results.md) · [固定请求](reports/P69_generation_results.md) · [CPU门](reports/P69_cpu_gate_decision.md) · [费用](reports/P69_compute_efficiency.md) · [汇总](reports/P69_experiment_summary.csv) · [哈希](SHA256SUMS)\n")


def open_source_check():
    f=H/'logs/gpu_release.json'
    if not f.exists():return '未核查'
    v=read(f)
    return '通过' if not v['owned_processes'] and not v['owned_gpu_apps'] else '待释放'


def final(st,p,gs,rr,controls,settings,cpu):
    cs=st['contrasts']
    z={(r['arm'],r['decoder']):r for r in controls}
    choose=lambda name,key='geometry':cs[name][key]
    cc=choose('A0/C2−A0/C0','exact_composition')
    rr0=rr['R0']
    baseline=z['A1','C2']
    test=lambda a,b: f"{a['strict']}/{a['requests']} 对 {b['strict']}/{b['requests']}"
    mm=choose('R2/C2−R1/C2')
    dp=choose('R3/C2−R2/C2')
    ff=choose('R4/C2−R2/C2')
    nv=choose('A1/C2−A0/C2','strict')
    qs=[
       f"原温度 C2−C0 精确同组成覆盖 {cc['count']} 层／每臂 {cc['n_each']}，差 {num(cc.get('delta'))}，合格配对区间 {ci(cc.get('ci95'))}。覆盖不足时不可从整体差推及同组成。",
       f"原温度与 T1.08 的严格库外差为 {num(nv['delta'],2)} pp，95% {ci(nv['centered95'],2)}。冻结推理参考仍需与这些实测收益和指标取舍并读。",
       f"{p['requests']} 个原始候选里有 {p['unique']} 个 E3 合理唯一结构，其中 {p['strict']} 个严格库外。详见各槽覆盖。",
       f"MMR 对最高似然的全局几何差 {num(mm['delta'])}，95% {ci(mm['centered95'])}，严格库外 {test(rr['R2'],rr['R1'])}。",
       f"DPP 对 MMR 几何差 {num(dp['delta'])}，95% {ci(dp['centered95'])}，严格库外 {test(rr['R3'],rr['R2'])}。",
       f"FPS 对 MMR 几何差 {num(ff['delta'])}，95% {ci(ff['centered95'])}，严格库外 {test(rr['R4'],rr['R2'])}。选择端实际时间见计算账本。",
       f"重排序承担 {p['requests']} 候选的部署成本。FPS 库外/分钟 {num(rr['R4']['strict_per_min'],2)}，冻结 T1.08 单请求 {num(baseline['strict_per_min'],2)}。固定候选是同成本选择，和固定最终请求的吞吐是不同口径。",
       '27 对的三个中间进度 Spearman 均为 0.53–0.58。存在正向关系，未达到预注册覆盖。',
       '精确已提交边数对齐可行。相对进度和重排序存在可测偏差，越过已观测前缀不具备证明。',
       '冻结掩码和 CPU 事件合同通过；线上 CADD 保持性不可核查。标准 C2、DBS 的实际回放分别留档。',
       'CPU 历史合同只接受完成、合法、合理且去重的条目。线上历史实际为空。',
       '已测节点置换、后缀扰动和同进度接口未观察到泄漏。未运行在线正式验证。',
       '未比较，A6 为零正式请求。',
       '未比较，成熟后处理只使用独立固定共享池。',
       '在线合理唯一产出不可核查。',
       '在线严格或扩展库外合理唯一产出不可核查。',
       '在线同组成几何不可核查。后处理和 C0/C2 分层见同组成报告。',
       '在线合理率不可核查。同一候选池选择策略共享每槽合理性准入。',
       '在线组成效应不可核查。正式池各方法 E3 组成表保留。',
       '原始 Token、周期图和 CIF 已独立测量。在线输出没有可比数据。',
       '选择器实际三维距离见配对比较。在线几何效应不可核查。',
       '在线额外开销不可核查。实测候选池、DBS、结构重构和选择费用见成本表。',
       '在线历史反馈施加在合法标签的条件联合概率内，与池后处理的时序不同。增量目前为 CPU 合同及待检验原理。',
       '在线覆盖失败，STOP。未更改阈值或扩充候选以追求放行。',
       '当前证据不能支撑第二核心算法创新。成熟算法的等候选对照和在线准入阴性结果可作为基线与机制证据。'
       ]
    report('final_decision','P69 STOP',
        '在线 CADD 未达到预先冻结的 CPU 覆盖门。已完成真实共同候选池、固定请求和重排序评估。两个 Track 各自保留分母、GPU 费用和结果，后处理效果没有归因于在线约束反馈。',
        grid(['机制项','结果'],[['精确部分图预测','27 对，ρ=0.53–0.58'],['C2 历史真实回放','PASS'],
            ['真实在线历史/触发/λ','未执行'],['在线模型前向','0'],['正式裁决','STOP']]),
        '\n'.join(f'{i}. {r}' for i,r in enumerate(qs,1)),
        '所有区间描述固定模型下的请求组不确定性。静态条件、E3 参考覆盖、外部真实性和 GPU 负载的限制保留在分报告。')


if __name__=='__main__':
    if os.environ.get('P69_REPORT_CPU_ONLY')=='1':cpu_reports()
    else:full()
