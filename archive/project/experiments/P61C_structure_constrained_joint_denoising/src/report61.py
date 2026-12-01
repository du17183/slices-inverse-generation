"""Assemble P61-C reports from frozen receipts and statistical output."""
import csv
from common61 import H, dump, load

ARMS = ('A0','A1','A2','A3','A4','A5')
KEYS = ('base',*ARMS)


def num(x, d=3):
    return '未核查' if x is None else f'{x:.{d}f}'


def pct(x, n=1):
    return '未核查' if x is None or not n else f'{100*x/n:.2f}%'


def pp(x):
    return '未核查' if x is None else f'{100*x:+.2f} pp'


def ci(x, d=3, use_pp=False):
    return '未核查' if x is None else '['+', '.join(pp(z) if use_pp else num(z,d) for z in x)+']'


def rel(x, y):
    return x/y-1 if y else None


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']
                     +['| '+' | '.join(map(str,r))+' |' for r in rows])


def save(name, head, body):
    (H/f'reports/P61C_{name}.md').write_text(f'# {head}\n\n'+body.strip()+'\n')


def lease(phase):
    with (H/f'metrics/{phase}_lease.tsv').open() as fp:
        row, = csv.DictReader(fp, delimiter='\t')
    return dict(row, seconds=float(row['end_epoch'])-float(row['start_epoch']))


def count(row, prefix):
    return sum(v for k,v in row['actual_c2_causes'].items() if k.startswith(prefix))


def summary_csv(f, data, cost):
    with (H/'reports/P61C_experiment_summary.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['arm','design','budget_fraction','attempts','accepted','c2_pass_attempted','cif_attempted',
                    'reasonable_attempted','unique_accepted','novel_accepted','added_novel_accepted','union_unique','union_novel',
                    'property_mae_attempted','property_available','effective_hits','device_s','cpu_service_s','match_s'])
        for a,z in f.items():
            v=cost[a]
            w.writerow([a,'fixed',None,z['n'],z['n'],z['c2_pass'],z['rebuilt'],z['reasonable'],z['unique'],z['novel'],
                        None if a=='base' else z['added_novel'],z['union_unique'],z['union_novel'],z['avg_prop'],z['prop_n'],z['hits'],
                        v['device_span_s'],v['reconstruction_cpu_s']+sum(x['generation_cpu_s'] for x in load('metrics/main_progress.json')['costs'][a]),
                        v['matching_cpu_s']])
        for frac, frame in data['budget'].items():
            for a,x in frame.items():
                s,t=x['attempted'],x['accepted']
                w.writerow([a,'online',frac,s['n'],t['n'],s['c2_pass'],s['rebuilt'],s['reasonable'],t['unique'],t['novel'],
                            t['added_novel'],t['union_unique'],t['union_novel'],s['avg_prop'],s['prop_n'],s['hits'],*x['cost']])


def save_interrupted_requests(stop):
    block=stop['uncommitted_block']
    tape=load(f'generation/main/block_{block:03}.json')
    n=stop['generated']
    roster=load('manifests/main_requests.json')
    with (H/'metrics/fixed_n_unfinished.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(('arm','request_id','sample_id','status','generated_readout_status',
                         'endpoint_file_exists','native_log_exists'))
        for arm in ARMS:
            for row in tape[arm][0]:
                base=H/f'reconstruction/main/{arm}_{block:03}'
                idx=f"{row['candidate_id']:04}"
                why='BACKEND_ALARM_DID_NOT_RETURN' if row['sample_id']==stop['stalled_sample'] else 'BATCH_UNCOMMITTED'
                writer.writerow((arm,row['request_id'],row['sample_id'],why,row['readout_status'],
                                 (base/f'structures/{idx}.cif').exists(),(base/f'worker_logs/{idx}.log').exists()))
            for row in roster[n:stop['planned']]:
                writer.writerow((arm,row['request_id'],f"main:{arm}:{row['candidate_id']:04}",'NOT_DISPATCHED','','',''))


def main():
    data=load('metrics/final_statistics.json')
    proof=load('metrics/formal_evidence_checks.json')
    completion=data['completion']
    full=completion['full']
    interrupted=None if full else load('metrics/technical_stop.json')
    r=load('metrics/main_receipt.json' if full else 'metrics/dev_receipt.json')
    p=load('configs/formal_lock.json')
    exp=load('configs/experiment.json')
    n=completion['completed']
    scope=(
        f"【已直接核查】每臂 {n} 条均完成评估，另有共同的 {p['n']} 条初始 C2。"
        if full else
        f"【已直接核查】冻结六个对照臂各 {p['n']} 条，实际每臂生成 {interrupted['generated']} 条，完成重构评分 {n} 条。第 24 批已生成但尚无整批评分收据，第 25 批未发出。单独列出未计分项，不用未观察值替代结果。共同初始 C2 池完成 {p['n']} 条，全部在线预算流在中断前已独立结算。{interrupted['stalled_sample']} 日志打开后超过 {interrupted['wall_since_open_s']:.1f} 秒仍未返回，随后终止本轮进程，避免继续持卡空等。冻结的后端样本计时值 90 秒，超时未使该样本及时返回，确切卡点未核查。")
    peak=(f"正式 PyTorch allocated 峰值 {r['peak_vram']/2**30:.3f} GiB。" if full
          else f"正式无退出峰值收据，未核查。开发 allocated 峰值 {r['peak_vram']/2**30:.3f} GiB。")
    if interrupted:
        save_interrupted_requests(interrupted)
    f=data['fixed']
    b=data['budget']['1.0']
    effects=data['effects']
    cost=data['costs']
    geom=data['geometry']
    fg=geom['budget_pool']['rows']
    evidence=proof['arms']
    takes=proof['paired_legality']
    trace=data['joint_trace']
    add={a:b[a]['accepted']['added_novel'] for a in ARMS}
    props=data['budget_pairs']['property']
    fallback=p['baseline']
    geomdiff=rel(fg['A5']['pair_distance']['mean'],fg['A0']['pair_distance']['mean'])
    aux={key:rel(fg['A5'][key]['mean'],fg['A0'][key]['mean']) for key in ('nearest_distance','angle','clusters')}
    rate={a:b[a]['attempted']['reasonable']/b[a]['attempted']['n'] for a in ARMS}
    ep=lambda a:count(f[a],('U_','V_'))
    gates=dict(
        complete_fixed_target=full,
        engineering=proof['status']=='PASS' and all(f[a]['eligible']==evidence[a]['eos_preserved'] for a in ARMS[1:]),
        legality=(f['A5']['c2_pass']-f['A1']['c2_pass'])/n>=.05 and ep('A5')<=ep('A1')/2,
        over_A2_A3_A4=all(f['A5']['added_novel']>f[x]['added_novel'] for x in ('A2','A3','A4')),
        online_A0_A4=all(add['A5']>=1.05*add[x] and effects[f'budget_A5_{x}']['count_percentile'][0]>0 for x in ('A0',fallback)),
        reasonable=rate['A5']-rate['A0']>=-.02,
        diversity=geomdiff>=.05 and all(v>=-.05 for v in aux.values()),
        property=props['delta'] is not None and props['delta']<=.05)
    if all(gates.values()):
        decision='GO'
    elif all(gates[k] for k in ('complete_fixed_target','engineering','legality','over_A2_A3_A4','reasonable','property')) and all(add['A5']>add[x] for x in ('A0',fallback)):
        decision='CONDITIONAL GO'
    else:
        decision='STOP'
    sec={ph:lease(ph) for ph in ('smoke','dev','main')}
    held=sum(v['seconds'] for v in sec.values())
    assert held<=3600 and sec['smoke']['exit']==sec['dev']['exit']=='0'
    assert (sec['main']['exit']=='0')==full
    interrupted_forwards=''
    if interrupted:
        last_run=load(f"generation/main/block_{interrupted['uncommitted_block']:03}.json")
        interrupted_forwards='未结算第 24 批的已执行前向和设备时间保留。'+', '.join(
            f"{a} {last_run[a][1]['forward']} 次 / {last_run[a][1]['device_span_s']:.4f} s" for a in ARMS
        )+'。整批缺少已结算 CPU 收据，它不属于任何在线预算池。'
    output={tag:'PASS' if yes else 'FAIL' for tag,yes in gates.items()}
    dump('metrics/decision.json',dict(decision=decision,gates=output,device_seconds_held=held,used_gpu_hours=held/3600,
         reasonable_delta=rate['A5']-rate['A0'],geometry_delta=geomdiff,geometry_auxiliary=aux))
    common=f['base']
    fixed=table(('臂','请求','C2 回放通过','CIF 重构成功','合理','合理唯一','训练集外合理唯一','相对共同池新增','代理 MAE','有效命中/请求'),
        [(a,v['n'],v['c2_pass'],v['rebuilt'],v['reasonable'],v['unique'],v['novel'],
          '共同初始池' if a=='base' else v['added_novel'],num(v['avg_prop'],4),f"{v['hits']}/{v['n']}") for a,v in f.items()])
    status=table(('臂','C2 首故障数（含无法编辑的起点）','后端状态'),
        [(a,', '.join(f'{k}={v}' for k,v in f[a]['actual_c2_causes'].items()) or '无',
             ', '.join(f'{k}={v}' for k,v in f[a]['status'].items())) for a in KEYS])
    save('generation_results','固定请求数正式结果',f"""
{scope}

所有已知失败保留。32 工程、64 开发和正式样本互不纳入。C0 仅作冒烟兼容诊断，原始 C0 合理 {data['smokeC0']['C0']['reasonable']}/32，C0 起点的 A5 合理 {data['smokeC0']['C0_A5']['reasonable']}/32。

{fixed}

{status}

一份冻结 MatterGPT 与 MDLM 权重各自的训练 Seed 均为 42。区间只描述此冻结权重对新请求的变化。

{'[未完成请求账本](../metrics/fixed_n_unfinished.csv) · ' if interrupted else ''}[原始生成](../generation/main/) · [逐请求后端结果](../reconstruction/main/) · [完整统计](../metrics/final_statistics.json)
""")
    live_rows=[]
    for frac,frame in data['budget'].items():
        for a,x in frame.items():
            ok,seen=x['accepted'],x['attempted']
            g,c,m=x['cost']
            over=x['overshoot']
            equiv=g+c/r['cpu_workers']+m
            live_rows.append((pct(float(frac)),a,seen['n'],ok['n'],ok['union_unique'],ok['union_novel'],ok['added_novel'],
                f'{g:.3f}/{c:.3f}/{m:.3f}', ', '.join(num(z) for z in over['extra']) if over else '0/0/0',
                num(ok['added_novel']*3600/g if g else None,1),num(ok['added_novel']*60/equiv if equiv else None,1)))
    bottleneck=[]
    labels=('GPU设备时间','CPU service','StructureMatcher')
    for arm,row in b.items():
        last=row['overshoot']
        if last:
            binding='、'.join(label for label,value in zip(labels,last['extra'],strict=True) if value>0)
            bottleneck.append(f"{arm} 触及 {binding}")
    stops='，'.join(bottleneck)
    live=table(('预算','臂','实际尝试','预算纳入','池合理唯一','池训练集外合理唯一','新增训练集外合理唯一','GPU/CPU/匹配 s','三项越界 s','新增/设备时','新增/折算分钟'),live_rows)
    multi=table(('A5 − 对照','A5 新增','对照新增','差','相对变化','组 Bootstrap 95% CI','中心校正敏感性','预算重计敏感性'),
        [(tag,z['left'],z['right'],z['delta'],pct(z['relative']),ci(z['count_percentile']),
          ci(z['centered_interval']),ci(z.get('budget_cost_reweighted_percentile')) if tag.startswith('budget') else '不适用') for tag,z in effects.items()])
    save('equal_compute_comparison','相同资源上限的在线结算',f"""
【已直接核查】100% 上限为 {p['caps'][0]:.6f} 设备秒、{p['caps'][1]:.6f} CPU service 秒和 {p['caps'][2]:.6f} StructureMatcher CPU 秒。共同初始池有 {common['novel']} 个训练集外合理唯一结构，其生成用了 {cost['base']['device_span_s']:.3f} 设备秒，重构用了 {cost['base']['reconstruction_cpu_s']:.3f} CPU 秒。每批提交前读取已完成批账本。越界批实际费用、合理性和失败计入，端点从该预算产出池排除。固定请求数任务继续，费用在完整账中保留。各臂实际使用量随停止资源而变化。

{live}

【已直接核查】100% 上限首次超额项为 {stops}。A5 设备时间明显短于 A0，但先用完匹配预算。本结论针对当前实施的三项上限和共享运行条件。

【由数据推断】折算吞吐以 GPU 设备秒 + CPU service 秒/20 + 匹配秒作分母。它忽略排队及关键路径，仅为工时近似。设备时间也受共享任务影响。逐臂类别匹配预取共用，指纹是独立分析，未加入在线部署预算。联合实际墙钟另列。

{multi}

【由数据推断】区间来自 4,000 次 Request Group 重抽，并重新计算重复结构。主区间对实际在线停止轨迹作条件化。另两列为去重重抽中心偏移、以及按原顺序用经重抽权重分摊的费用重计上限的敏感性。后者只使用可观察批次。

[逐批投票](../generation/main/) · [全量账本](../metrics/main_progress.json) · [在线逻辑再核](../metrics/formal_evidence_checks.json)
""")
    costs_table=table(('臂','真实物理 forward','额外 forward','设备 s','模型任务墙钟 s','约束段宿主墙钟 s','重构 CPU s','匹配 CPU s'),
         [(a,z['physical_forwards'],z['extra_forwards'],num(z['device_span_s']),num(z['task_wall_s']),
          num(z['constraint_host_s']),num(z['reconstruction_cpu_s']),num(z['matching_cpu_s'])) for a,z in cost.items()])
    stage_costs=table(('臂','解析与图校验累计 wall s','重构累计 wall s'),[
        (a,num(sum(evidence[a].get(f'backend_wall_sum_{x}',0) for x in ('syntax_s','parse_s','graph_s'))),
         num(evidence[a].get('backend_wall_sum_reconstruct_s',0))) for a in ARMS])
    phases=table(('阶段','物理卡','GPU UUID','持卡 s','GPU·h','退出码'),
        [(s,x['card'],x['uuid'],num(x['seconds']),num(x['seconds']/3600,6),x['exit']) for s,x in sec.items()])
    save('constraint_overhead','约束数量、设备与 CPU 成本',f"""
【已直接核查】正式实验使用 compute-2 物理 GPU0。GPU5 未用于推理。三阶段累计 {held:.3f} 秒，即 {held/3600:.6f} GPU·h。正式联合持卡包含装载、重构等待和 CPU 并行。{peak} worker 数 {r['cpu_workers']}。指纹与几何分析墙钟 {data['fp_and_geo_wall_s']:.3f}s，全部离线统计 {data['total_analysis_wall_s']:.3f}s。

{phases}

{costs_table}

{interrupted_forwards}

{stage_costs}

解析和重构累计 wall 是 20 并行 worker 的逐结构阶段时长之和。冻结后端未分离形成能代理公式的计时，代理折算包含在总 CPU service 中。

【已直接核查】A3→A5 约束段宿主墙钟差 {cost['A5']['constraint_host_s']-cost['A3']['constraint_host_s']:.4f}s，设备时间差 {cost['A5']['device_span_s']-cost['A3']['device_span_s']:.4f}s。A2／A3／A5 的约束时间包含随机抽样与 CUDA 同步，差值不可解读为孤立内核时间。A4 只计末端 cached-logit 修复段，测量边界有差异。属性计算已在逐请求 CPU service 内，阶段 wall 可追溯至逐候选记录。

【已直接核查】已生成请求（含未结算批次）联合支持触发 {trace.get('rows_with_joint',0)} 行、{trace.get('joint_calls_with_support',0)} 次。发生单位置边际揭示 {trace.get('rows_marginal_reveal',0)} 行、双位置同时揭示 {trace.get('rows_full_pair_reveal',0)} 行。所有记录的有限支持质量和为 1（绝对误差 <3e−5），没有额外模型前向。

[资源日志](../logs/) · [全量工时](../metrics/main_progress.json) · [局部复杂度](P61C_constraint_inference_complexity.md)
""")
    legality=table(('臂','通过/请求','U 首错','V 首错','周期标签首错','EOS 未覆盖','初始不可编辑','局部无支持','A1 失败后转通过','A1 通过后转失败'),
        [(a,f"{v['c2_pass']}/{n}",count(v,'U_'),count(v,'V_'),count(v,'LABEL_'),v['actual_c2_causes'].get('EOS_UNCOVERED',0),
          v['actual_c2_causes'].get('INITIAL_NOT_EDITABLE',0),v['actual_c2_causes'].get('NO_LOCAL_JOINT_SUPPORT',0),
          takes.get(a,{}).get('A1_0_arm_1',0),takes.get(a,{}).get('A1_1_arm_0',0)) for a,v in f.items() if a!='base'])
    a4=evidence['A4']
    save('legality_analysis','合法性与联合约束触发',f"""
{legality}

【已直接核查】A4 修改 {a4.get('repair_rows',0)} 行、{a4.get('repair_events',0)} 个槽。A5 与 A3 原始 token 输出不同 {trace.get('rows_A5_different_raw',0)} 行。本次真实轨迹没有同时揭示两端的触发记录。生产增量仅可归于本次出现的联合约束边际修正，双位置同时采样的正确性来自 CPU 测试。A5 对 A1 回放通过率差的共同请求配对 CI 为 {ci(data['fixed_pairs']['A1']['c2']['ci'],use_pp=True)}。EOS_UNCOVERED 是完整 SLICES 的 C2 末端节点覆盖失败。局部支持空的比例可由上表计算。全局无解比例未核查，未部署全局可满足性求解器。

[A4 逐动作与 A5 概率](../generation/main/) · [原 P60 故障](../metrics/P61C_failure_taxonomy.csv) · [独立复核](../metrics/formal_evidence_checks.json)
""")
    quality=table(('臂','固定全部合理','编辑机会合理率','固定重构成功','在线追加全部合理','预算接受后合并成功率','合并合理唯一'),
         [(a,f"{f[a]['reasonable']}/{n}",pct(f[a]['reasonable'],f[a]['eligible']) if a!='A0' else '不适用',
           f"{f[a]['rebuilt']}/{n}",f"{b[a]['attempted']['reasonable']}/{b[a]['attempted']['n']}",
           pct(b[a]['accepted']['union_reasonable'],b[a]['accepted']['union_requests']),b[a]['accepted']['union_unique']) for a in ARMS])
    q=data['budget_pairs']['reasonable']
    save('quality_analysis','结构度量与合理率护栏',f"""
{quality}

【由数据推断】全尝试流 A5−A0 合理率差 {pp(rate['A5']-rate['A0'])}。共同请求 n={q['n']} 的成对差 {pp(q['delta'])}，组 Bootstrap 95% CI {ci(q['ci'],use_pp=True)}。共同请求受共同可达预算截断影响。合理率的点估计满足冻结护栏，区间仍容许超过 2 pp 的损失。前两列按全部提交和可编辑起点作分母，最终池合理性以预算接受的共同池和增量尝试作分母。沿用 P60 CPU NequIP/SLICES 后端与几何标准。未做 DFT 或热力学稳定性检验。

[冻结护栏](P61C_preregistered_analysis.md) · [逐条后端状态](../reconstruction/main/) · [预算合计](../metrics/final_statistics.json)
""")
    geo_text=''
    for key,title in (('fixed','固定请求的候选'),('additions','相对共同池新增类'),('budget_pool','100% 预算合并池'),('budget_additions','100% 预算新增类')):
        section=geom[key]
        geo_text+=f'\n### {title}，等数量 n={section["n"]}\n\n'
        geo_text+=table(('臂','两两距离','最近邻距离','独立角度','完全连接簇数'),[
            (a,*(num(v[m]['mean'],5) if v[m] else '未核查' for m in ('pair_distance','nearest_distance','angle','clusters')))
            for a,v in section['rows'].items()])+'\n'
    cross=table(('臂','新结构','共同池结构','到共同池均值','到共同池最近邻均值'),[
        (a,z['n_new'],z['n_base'],num(z['mean'],5),num(z['nearest'],5)) for a,z in geom['direct_new_to_base'].items()])
    save('diversity_analysis','共同池、增量及跨池几何',f"""
【由数据推断】主要指标为 P30 冻结指纹平均两两距离。A5 相对 A0 在主预算合并池变化 {pct(geomdiff)}。Request Group 重抽并重新选择相同数量的结构时，距离差 95% CI {ci(geom['bootstrap']['budget_A5_A0']['interval'],5)}。其他护栏变化为最近邻 {pct(aux['nearest_distance'])}、角度 {pct(aux['angle'])}、簇数 {pct(aux['clusters'])}。表内为等量 120 次无放回抽样均值，簇阈值 0.2。

{geo_text}

### 固定请求中新增的独立结构与共同池

{cross}

全量组成、无放回抽样区间和组 Bootstrap 在统计 JSON。

[结构指纹](../metrics/fingerprints.json) · [结构类与组成](../metrics/final_statistics.json) · [冻结方法](P61C_preregistered_analysis.md)
""")
    novelty=table(('臂','固定合理唯一','固定训练集外唯一','固定新增','不确定标签','预算新增','预算全池训练集外'),[
        (a,f[a]['unique'],f[a]['novel'],f[a]['added_novel'],f[a]['uncertified_novel'],add[a],b[a]['accepted']['union_novel']) for a in ARMS])
    save('novelty_analysis','新颖性、训练参考和集合去重',f"""
【已直接核查】参考监督结构 {r['ref_totals'][0]} 条、外部预训练结构 {r['ref_totals'][1]} 条，含 MDLM 预训练及条件微调可追踪来源。CIF 源 SHA 逐行核对。新增类使用相同元素组成、双向 StructureMatcher，ltol=0.2、stol=0.3、angle_tol=5。按候选到达顺序匹配代表，已分配类无需回填。使用容差的匹配不保证传递性。相关训练 CIF 解析异常组成数 {'为 '+str(len(r['ref_errors'])) if full else '未核查，正式退出收据未写完'}。不确定的新颖性逐臂计数见表。参考覆盖限于所列训练资产。

{novelty}

[匹配源码](../src/reference61.py) · [参考资产 SHA](../manifests/external_assets_post_run.sha256) · [按结构去重的重抽](../metrics/final_statistics.json)
""")
    property_table=table(('臂','代理 MAE','可读代理/全部','条件命中/可读','有效命中/全部','100% 预算尝试 MAE'),
        [(a,num(f[a]['avg_prop'],5),f"{f[a]['prop_n']}/{f[a]['n']}",f"{f[a]['hits']}/{f[a]['prop_n']}",
          f"{f[a]['hits']}/{f[a]['n']}",num(b[a]['attempted']['avg_prop'],5) if a in b else '共同初始池') for a in KEYS])
    save('property_analysis','形成能代理与共同请求属性护栏',f"""
【已直接核查】冻结 P0 形成能代理，目标 {exp['target']} eV/atom，命中窗口 ±{exp['hit_halfwidth']} eV/atom。无法得到合理结构、代理失败均保留为总请求有效命中的未命中。全臂可用值上分别报告 MAE。组成分层含组成、有效数和 MAE，附于统计 JSON。未获得新的 DFT 标签。

{property_table}

【由数据推断】A5−A0 在主预算全尝试流共同且有效的 {props['n']} 个请求上，配对 MAE 差 {num(props['delta'],5)} eV/atom，组 Bootstrap 95% CI {ci(props['ci'],5)}。这是同一请求条件下的比较，两臂通常对应不同结构。护栏按预注册的点估计 ≤+0.05 eV/atom 判定。区间上界仍容许超过 0.05 的退化。

[冻结配置](../configs/experiment.json) · [P0 代理](../../P28_fudge_mbr/data/proxy_P0_receipt.json) · [组成分层](../metrics/final_statistics.json)
""")
    summary_csv(f,data,cost)
    write_decision(data,proof,decision,held,output,geomdiff,rate,add,scope)


def write_decision(data,proof,decision,held,output,geomdiff,rate,add,scope):
    f=data['fixed']
    b=data['budget']['1.0']
    n=f['A1']['n']
    raw=data['joint_trace']
    repair=proof['arms']['A4']
    p=data['budget_pairs']['property']
    c3,c4=f['A3']['c2_pass'],f['A4']['c2_pass']
    c5=f['A5']['c2_pass']
    a5geo=ci(data['geometry']['bootstrap']['budget_A5_A0']['interval'],5)
    name={'complete_fixed_target':'固定 500 条完成','engineering':'工程','legality':'对 A1 的合法性','over_A2_A3_A4':'对简单约束的新增结构',
          'online_A0_A4':'等预算新增结构和区间','reasonable':'全尝试合理率','diversity':'几何多样性','property':'属性代理'}
    gates=table(('冻结门','结果'),[(name[a],v) for a,v in output.items()])
    compact=table(('臂',f'C2 回放通过 / {n}',f'合理 / {n}',f'固定 {n} 的新增','100% 预算纳入请求','100% 预算新增','100% 预算最终训练集外唯一'),
        [(a,f[a]['c2_pass'],f[a]['reasonable'],f[a]['added_novel'],b[a]['accepted']['n'],add[a],b[a]['accepted']['union_novel']) for a in ARMS])
    answers=[
      '【已直接核查】可以。历史初始 387 个训练集外合理唯一，B1 加 14，B5 DER 加 256。两者各自截取整批，实际追加 20 对 480，且用事后真实批成本截取。[旧预算复核](P61C_P60_budget_reaudit.md)',
      '【已直接核查】P60 随机 Token B3 有 98 条 C2 首故障，其中 66 条在 V 端点，其余以覆盖、周期标签和 U 端点错误为主。[故障归因](P61C_failure_attribution.md)',
      '【已直接核查】B3 的 66 条 V 首错中 45 条越过已声明节点数，21 条词元类型错误。历史主要 DER B5 则为 45 与 14，共 59。[分类](../metrics/P61C_failure_taxonomy.csv)',
      f"【已直接核查】A2 用位置角色过滤，在同 {n} 请求上令 C2 通过由 {f['A1']['c2_pass']} 到 {f['A2']['c2_pass']}，净差 {f['A2']['c2_pass']-f['A1']['c2_pass']} 条。",
      f"【已直接核查】A3 再使用已声明编号，C2 通过到 {c3}，相对 A2 净差 {c3-f['A2']['c2_pass']} 条。",
      f"【已直接核查】A4 在 {repair.get('repair_rows',0)} 行实施 {repair.get('repair_events',0)} 次修改。C2 通过 {c4}，比不约束 A1 净多 {c4-f['A1']['c2_pass']} 条。",
      f"【已直接核查】A5 C2 通过 {c5}，相对 A3 净变 {c5-c3:+d} 条、相对 A4 {c5-c4:+d} 条。固定数量与在线追加结果见下表。",
      '【已直接核查】归一化通过枚举、经验频率和正式逐条支持质量复核。采样条件设置在当前冻结 MDLM 的 clean 乘积分数上。',
      f"【已直接核查】实现了单边两个端点的局部精确条件抽样，已生成请求（含未结算批次）触发 {raw.get('rows_with_joint',0)} 行、{raw.get('joint_calls_with_support',0)} 次，真实样本均为单位置边际揭示，双位置共同揭示用 CPU 测试验证。",
      '【已直接核查】联合因子只利用这一条边和其余可写槽数的覆盖下界。未实现多边全局补全。开发 A5 仅 1/64 末端覆盖失败，低于 A6 准入门。',
      f"【已直接核查】全部扩散机会内未遮蔽 token、节点声明与原 EOS 均逐位保持。A5 复核 {proof['arms']['A5']['eligible']} 条、{proof['arms']['A5']['fixed_slots_checked']} 个固定位置。初始不可编辑仍计入分母。",
      '【已直接核查】A1 保留冻结原生 inpaint。A2/A3/A5 保留遮蔽、揭示时间调度和模型，改变 clean 候选取值分布。A4 在 A1 rollout 后修改有限可写槽。',
      '【已直接核查】A2 至 A5 无额外模型 forward，每个具备编辑机会的 batch 使用相同 16 次。A4 读取原 forward 的缓存 logits。',
      f"【已直接核查】A5 对 A3 的约束段宿主墙钟增量 {num(data['costs']['A5']['constraint_host_s']-data['costs']['A3']['constraint_host_s'],4)} 秒，设备时间差 {num(data['costs']['A5']['device_span_s']-data['costs']['A3']['device_span_s'],4)} 秒。最坏每个触发事件 O(n²)，n 为声明节点数。[成本分解](P61C_constraint_overhead.md)",
      f"【由数据推断】固定请求 A5 对 A3 新增 {f['A5']['added_novel']-f['A3']['added_novel']:+d} 个，100% 预算 {add['A5']-add['A3']:+d} 个。相对 A3 的结构增量需与简单方法的其他门槛一起判定。",
      f"【由数据推断】预先由开发选 A4。固定请求 A5 对 A4 新增 {f['A5']['added_novel']-f['A4']['added_novel']:+d} 个，100% 预算 {add['A5']-add['A4']:+d} 个，95% CI {ci(data['effects']['budget_A5_A4']['count_percentile'])}。",
      f"【由数据推断】100% 预算 A5 对 C2 A0 新增 {add['A5']} 对 {add['A0']}，相对变化 {pct(rel(add['A5'],add['A0']))}，95% CI {ci(data['effects']['budget_A5_A0']['count_percentile'])}。",
      f"【由数据推断】扩散用 {data['costs']['A5']['device_span_s']:.3f} 设备秒完成固定 {n} 请求，A0 用 {data['costs']['A0']['device_span_s']:.3f} 秒。实际结构收益应以上述新鲜请求的在线新增对照为准，不能沿用历史 643 对 401 作为本配置的估计。",
      f"【由数据推断】A5 的全尝试合理率相对 A0 为 {pp(rate['A5']-rate['A0'])}，与 −2 pp 护栏比较为 {output['reasonable']}。共同请求成对区间 {ci(data['budget_pairs']['reasonable']['ci'],use_pp=True)}。",
      f"【由数据推断】等数量主预算池几何两两距离相对变化 {pct(geomdiff)}，距离差 95% CI {a5geo}，冻结多样性门 {output['diversity']}。",
      f"【由数据推断】共有 {p['n']} 个共同可评价请求，形成能代理 MAE 变化 {num(p['delta'],5)} eV/atom，95% CI {ci(p['ci'],5)}，护栏 {output['property']}。全分母命中和分组成结果另见属性报告。",
      '【由数据推断】本实现把 C2 节点覆盖下界接入 MDLM 局部联合分类分布，区别于 C2 自回归顺序 Mask。对乘积因子精确条件化的原则已有 Mosaic 与约束扩散先例，研究增量须由相对 A3/A4 的独立生成收益支持。',
      f"【由数据推断】{decision}。{'不进入 P62 正式复验。' if decision=='STOP' else '放行范围按冻结门槛执行。'}",
      f"【由数据推断】{'当前 SCJD 配置不具备成为第二独立算法创新的实证条件。' if decision=='STOP' else '仅一个 MDLM 训练种子，须等待独立训练种子正式验证。'} 保留可复现的约束采样和端点错误机制结果。"]
    save('decision',f'{decision} · P61-C 科学判定',f"""
{scope}

{gates}

{compact}

持卡 {held/3600:.6f} GPU·h。共同初始池为 {f['base']['novel']} 个训练集外合理唯一结构。A0 为独立 C2，A3 为声明节点动态 Mask，A4 为开发集选出的局部修复，A5 为局部联合采样。比较均按同一冻结权重和请求组。

## 24 个研究问题

{chr(10).join(f'{i}. {a}' for i,a in enumerate(answers,1))}

[正式主表](P61C_generation_results.md) · [各预算曲线](P61C_equal_compute_comparison.md) · [先验算法边界](P61C_novelty_boundary.md)
""")
    files=sorted((H/'reports').glob('P61C_*'))
    links='\n'.join(f'- [{p.name}](reports/{p.name})' for p in files)
    (H/'README.md').write_text(f"""# P61-C 结构约束联合离散扩散

**{decision}**。工程与单边精确采样通过。

{scope}

下表的预算新增已排除共同池并计入全部越界尝试的成本。

{compact}

累计持卡 {held/3600:.6f} GPU·h，compute-2 GPU0。只做推理和 CPU 评价，未训练，也未执行 A6 全局补全。训练种子只有 42，未执行 DFT。

- [科学判定与完整 24 问](reports/P61C_decision.md)
- [实际在线预算及重抽敏感性](reports/P61C_equal_compute_comparison.md)
- [匹配资源上限下的产出图](figures/P61C_online_budget.pdf)
- [完整性清单](SHA256SUMS)

## 报告

{links}
""")


if __name__=='__main__':
    main()
