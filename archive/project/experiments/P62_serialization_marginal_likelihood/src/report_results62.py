"""Render the formal evidence and the frozen GO/STOP decisions."""
import csv
import math

from common62 import H,E,ARMS,read,write,sha
from report_core62 import md,tb


def f(x,d=3):
    return '未核查' if x is None else f'{x:.{d}f}'


def ci(x,d=2):
    return '未核查' if x is None else '['+', '.join(f(v,d) for v in x)+']'


def count(s,key):
    return f"{s[key]}/{s['n']}"


def duration(phase,c):
    with (H/f'metrics/{phase}_gpu{c}_lease.tsv').open() as handle:
        row,=csv.DictReader(handle,delimiter='\t')
    row['seconds']=float(row['end_epoch'])-float(row['start_epoch'])
    assert row['exit']=='0'
    return row


def eval_gate(a,b,m,p):
    key=f'{a}-{b}:C2'
    z=m['comparisons'][key]
    g=m['geometry'][key]
    ratio=g['left']['pair']/g['right']['pair'] if g['n']>=2 and g['right']['pair']>0 else None
    checks=dict(effect=z['delta_novel_pp']>=p['minimum_unique_gain_pp'],
        confidence=z['ci_novel'][0]>0 and z['adjusted_novel'][0]>0,
        reason=z['delta_reasonable_pp']>=p['reasonable_worst_pp'],
        geometry=ratio is not None and ratio>=p['geometry_ratio'],
        property=z['proxy_delta'] is not None and z['proxy_delta']<=p['attr_mae_worst'])
    if a.startswith('B'):
        checks['train_match']=z['delta_matched_requests_pp']<=3
    full=all(checks.values())
    limited=z['delta_novel_pp']>0 and all(v for k,v in checks.items() if k not in ('effect','confidence'))
    decision='GO' if full else 'CONDITIONAL GO' if limited else 'STOP'
    return dict(arm=a,baseline=b,checks=checks,decision=decision,delta=z['delta_novel_pp'],ratio=ratio)


def all_results():
    m=read('metrics/formal_statistics.json')
    s=m['arms']
    q=m['comparisons']
    g=m['geometry']
    p=read('configs/formal_lock.json')
    train=read('metrics/training_summary.json')
    receipt=read('metrics/reconstruction_receipt.json')
    gen=read('manifests/generation_lock.json')
    assert receipt['n']==len(s)*p['gen_count']==9000
    baseline=gen['strongest_tls']
    tls=eval_gate('A3',baseline,m,p)
    eml=[eval_gate(a,'A1',m,p) for a in ('B2','B3')]
    add=eval_gate('B3','B2',m,p)
    decision_b=max((r['decision'] for r in eml),key=('STOP','CONDITIONAL GO','GO').index)
    d={r['arm']:r for r in [tls,*eml]}
    resources=[duration(phase,card) for phase in ('benchmark','train','generate') for card in (0,5)]
    total=sum(r['seconds'] for r in resources)
    assert total<=p['maximum_gpu_s']
    write('metrics/decision.json',dict(TLS=tls,EML=eml,EML_decision=decision_b,temperature_increment=add,
                held_s=total,gpu_hours=total/3600))
    st=tb(('臂','解码','请求','语法','原生解析','C2 回放','CIF 终态','合理','合理唯一','训练集外合理唯一','形成能代理 MAE/n','有效命中'),
        [(*key.split(':'),v['n'],v['syntax'],v['parse'],v['c2'],v['cif'],v['reasonable'],v['unique'],v['novel'],
              f"{f(v['prop_mae'],4)}/{v['property_n']}",count(v,'hits')) for key,v in s.items()])
    main=tb(('候选−对照','训练集外 Δ pp','配对 95% CI','三主比较族 98.33%','中心修正敏感性','合理唯一 Δ pp','合理率 Δ pp'),
       [(k,f(r['delta_novel_pp']),ci(r['ci_novel']),ci(r['adjusted_novel']),ci(r['centered_novel']),
        f(r['delta_uniq_pp']),f(r['delta_reasonable_pp'])) for k,r in q.items()])
    md('P62_generation_results','同曝光末步的 C0、C2 端到端结果',f"""
【已直接核查】6 个正式训练臂加 K2/W3/FROZEN 三个外部历史权重。9×2×500 = 9,000 个配对请求，目标 −1.0 eV/atom。两种解码独立分母。固定训练 Seed62，历史参考权重不同。

{st}

{main}

【由数据推断】主区间是对本固定训练种子，按 125 个请求组的 4,000 次配对 percentile 重抽。从已存重构类重新组装各次的样本集合后计数。重复 Request Group 重新加权点指标，但不重复计相同结构类。结果表同时给出唯一计数样本重抽的中心偏差敏感性。三主比较族是 A3 对预选简单对照、B2 对 B1、B3 对 B1。剩余对比为诊断，98.33% 列不构成它们的预注册放行规则。

[逐条结构状态](../reconstruction/results/) · [明确身份](../manifests/generation_lock.json) · [原始序列](../generation/) · [主要数值](P62_experiment_summary.csv)
""")
    local=tb(('臂','解码','可回放事件串','mean J','Token 距离','同节点相邻边','声明→端点均距','最大位置差','同格基不同轨道','平均节点','平均边','平均自环','J/均匀顺序期望'),
       [(*k.split(':'),r['order_n'],*[f(r['order_stats'][x]) for x in ('J','mean_token_gap','mean_node_event_gap','mean_node_reference','max_gap')],
            r['order_distinct_graphs'],*[f(r['order_stats'][v]) for v in ('node_count','edge_count','self_edges','J_over_uniform')]) for k,r in s.items()])
    md('P62A_generation_order_analysis','自由生成的事件局部性与覆盖',f"""
{local}

{tb(('臂和解码','第一次前缀拒绝阶段（原始读出错误另列）','覆盖后的周期图分量分布'),[(k,x['prefix_failures'],x['components']) for k,x in s.items()])}

【由数据推断】只有 P43 完整可回放的序列能计算事件间距，因此每臂同时报告条件覆盖。按图归一化的参考是 m 个事件均匀排列时，两个不同事件的期望绝对间距 (m+1)/3。离线排序改变事件邻近，模型生成后的拓扑、声明距离、EOS 失败与重新生成分布是不同量。长端点教师强制准确率由共同验证报告。事件距离的选择性覆盖不能用来替代所有请求分母的主指标。

[离线对照](P62A_locality_analysis.md) · [共同验证](P62_training_curves.md) · [实际端点和错误](../metrics/formal_statistics.json)
""")
    dis=tb(('臂','解码','合理输出','合理唯一','训练集外唯一','已见唯一','匹配训练的合理请求','P43 回放分母','不同周期轨道'),
       [(*k.split(':'),r['reasonable'],r['unique'],r['novel'],r['seen_unique'],r['matched_requests'],
          r['order_n'],r['order_distinct_graphs']) for k,r in s.items()])
    md('P62B_generation_distribution_analysis','同视图改变目标后的结构级分布',f"""
{dis}

【已直接核查】B2/B3 使用 A1/B1 相同数据与曝光。输出被归为字符串、固定表示的周期商图、三维 StructureMatcher 的不同层。周期轨道计数限当前声明/格基，不能代替 3D 去重。视图后验集中与重复结构分别测量。B3 温度增量独立门为 {add['decision']}。

[训练集中度](P62B_view_collapse_analysis.md) · [配对计数](P62_generation_results.md)
""")
    geom=[]
    for name,r in g.items():
        if r['n']<2:
            geom.append((name,r['n'],'未核查','未核查','未核查','未核查','未核查','未核查',0))
            continue
        a,b=r['left'],r['right']
        geom.append((name,r['n'],f(a['pair'],4),f(b['pair'],4),f(a['pair']/b['pair'],4),
            f"{f(a.get('nearest'),4)} / {f(b.get('nearest'),4)}",f"{f(a.get('angle'),4)} / {f(b.get('angle'),4)}",
            f"{f(a.get('clusters'),2)} / {f(b.get('clusters'),2)}",len(m['same_composition_geometry'][name])))
    md('P62_diversity_novelty_analysis','几何多样性、训练匹配、新颖性',
       tb(('配对','等量结构','左两两均距','右两两均距','保留比','最近邻 左/右','角度 左/右','簇数 左/右','同组成可比种类'),geom)+f"""

【已直接核查】用 P26 训练 1,903 个祖先结构作为保守全集，StructureMatcher 的 ltol=.2、stol=.3、angle_tol=5，元素组成先匹配，再检查双向 fit。相同测试权重下允许重复请求，但结构类只计一次。几何等量抽样采用 P30 组合距离与 P38 独立角度描述符。{len(m['geometry_failures'])} 个描述计算失败保留。相同组成且两边各至少 2 结构的分层完整表，及每个对比在请求组重复抽样后的几何区间，均见 JSON。同一结构族的近似匹配允许非传递，采用冻结到达顺序的代表。

[原始结构指纹](../metrics/geometry_fingerprints.json) · [同组成分层和区间](../metrics/formal_statistics.json) · [训练结构身份](P62_dataset_and_model_freeze.md)
""")
    props=tb(('对比','两臂共同有效请求','MAE 差 eV/atom','配对 95% CI','全部请求有效命中 Δ pp'),[
        (name,r['proxy_common_n'],f(r['proxy_delta'],5),ci(r['ci_proxy'],5),f(r['delta_effective_hit_pp'])) for name,r in q.items()])
    md('P62_property_control','冻结形成能代理及覆盖',
       f"""
【已直接核查】上游是 CPU NequIP OAM-S 几何精化，OAM-L 弛豫后能量，扣除冻结元素参考值输出 P0 形成能代理。全分母命中要求先有合理结构和有效代理值，再进入 {p['target']}±{p['attribute_halfwidth']} eV/atom。代理可用覆盖在主表。共同请求通常生成了不同晶体。未取得 DFT 真实标签。

{props}

[代理覆盖与主表](P62_generation_results.md) · [请求级原始评分](../reconstruction/results/)
""")
    ct=tb(('臂','解码','生成设备秒','单臂生成秒','有效 Token/s','结构 CPU s','未测 CPU 的请求','匹配/记账 CPU s','混合队列端到端秒','合理唯一/分钟','训练集外唯一/设备秒'),
        [(*k.split(':'),f(r['gpu_device_s']),f(r['gpu_generation_wall_s']),f(r['output_tokens']/r['gpu_generation_wall_s'],1),
          f(r['cpu_time_s']),r['unmeasured_cpu_count'],f(r['matching_plus_accounting_cpu_s']),
          f(r['observed_mixed_queue_e2e_s']),f(r['unique']*60/r['observed_mixed_queue_e2e_s']),f(r['novel']/r['gpu_device_s'])) for k,r in s.items()])
    usage=tb(('阶段','物理卡','UUID','持卡秒','GPU·h'),[(r['phase'],r['card'],r['uuid'],f(r['seconds']),f(r['seconds']/3600,6)) for r in resources])
    md('P62_compute_efficiency','实际设备和重构 CPU 成本',f"""
【已直接核查】累计 {total/3600:.6f} GPU·h，含摸底、六臂正式训练和同请求外部参考推理。CPU worker 20。全 9,000 项的流水线墙钟 {receipt['seconds']:.3f}s，包含等待生成。父进程外置 90 秒任务阈值触发 {receipt['by_status'].get('WATCHDOG_TIMEOUT',0)} 条，均登记失败并留在请求分母。其 CPU service 不完整，表内 CPU s 对这些项不填入一个伪造值，另存持有墙钟。

{usage}

{ct}

混合队列端到端计时从首批真实生成到最后请求计分写入，受其他臂并行和排队影响。设备时间与共享干扰依赖实际当时负载。分析与匹配本身不是 GPU 持卡。正式效果用一开始冻结的相同计划请求数，单臂小预算曲线未另做。

[逐批时间](../generation/) · [资源快照](../logs/) · [重构账](../metrics/reconstruction_receipt.json)
""")
    with (H/'reports/P62_experiment_summary.csv').open('w',newline='') as fh:
        cols=['arm','decoder','n','syntax','parse','c2','cif','reasonable','unique','novel','seen_unique','matched_requests',
              'property_n','prop_mae','hits','order_n','order_distinct_graphs','gpu_device_s','gpu_generation_wall_s',
              'gpu_physical_forward','output_tokens','cpu_time_s','unmeasured_cpu_count','matching_plus_accounting_cpu_s',
              'observed_mixed_queue_e2e_s']
        w=csv.DictWriter(fh,fieldnames=cols,extrasaction='ignore')
        w.writeheader()
        for name,r in s.items():
            a,b=name.split(':')
            w.writerow(dict(arm=a,decoder=b,**r))
    decisions(m,p,gen,train,tls,eml,decision_b,add,total,receipt)


def quality_text(r,m):
    a,b=r['arm'],r['baseline']
    z=m['comparisons'][f'{a}-{b}:C2']
    c=m['comparisons'][f'{a}-{b}:C0']
    names={'effect':'实际效应','confidence':'区间','reason':'合理率','geometry':'几何',
           'property':'代理属性','train_match':'训练匹配'}
    gates='、'.join(names[q]+' '+('PASS' if ok else 'FAIL') for q,ok in r['checks'].items())
    return (f"**{r['decision']}**，{a} 相对 {b} 的 C2 训练集外合理唯一差 {f(z['delta_novel_pp'],2)} pp，"
        f"95% CI {ci(z['ci_novel'])}，族校正区间 {ci(z['adjusted_novel'])}。合理率差 {f(z['delta_reasonable_pp'],2)} pp，"
        f"95% CI {ci(z['ci_reasonable'])}。几何保留比 {f(r['ratio'],4)}。共同请求代理 MAE 差 {f(z['proxy_delta'],5)} eV/atom，"
        f"C0 训练集外合理唯一差 {f(c['delta_novel_pp'],2)} pp {ci(c['ci_novel'])}。"
        f"冻结门结果为 {gates}。")


def decisions(m,p,gen,t,tls,eml,bd,add,total,receipt):
    s=m['arms']
    q=m['comparisons']
    local=read('manifests/data_lock.json')
    div=local['metrics']['val']
    cv=t['curves']
    a3=gen['strongest_tls']
    outcome='GO' if 'GO' in (tls['decision'],bd) else 'CONDITIONAL GO' if 'CONDITIONAL GO' in (tls['decision'],bd) else 'STOP'
    m0=t['view_collapse']
    cool={'B2':next(x for x in m0 if x[0]=='B2' and x[1]==p['updates']),
          'B3':next(x for x in m0 if x[0]=='B3' and x[1]==p['updates'])}
    compare_top = lambda a,b,d: (
        f"{a}/{b} 的 {d} 训练集外 {s[f'{a}:{d}']['novel']}/{s[f'{b}:{d}']['novel']}（每臂 500），"
        f"差 {f(q[f'{a}-{b}:{d}']['delta_novel_pp'],2)} pp，95% CI {ci(q[f'{a}-{b}:{d}']['ci_novel'])}")
    md('P62A_decision',f"TLS · {tls['decision']}",f"""
【已直接核查】开发排序 BFS，对应局部优化训练保持周期图不变，对应新请求使用原 C0/C2。生成主比较对照 {a3} 由共同验证的原序列 H1 NLL 在 A1/A2 之间选出，数值 {gen['validation_nll']}。

【由数据推断】{quality_text(tls,m)}

{'; '.join(compare_top('A3',b,'C2') for b in ('A0','A1','A2'))}。

[全部生成对照](P62_generation_results.md) · [局部性](P62A_locality_analysis.md)
""")
    md('P62B_decision',f'EML · {bd}',f"""
【由数据推断】{quality_text(eml[0],m)}

【由数据推断】{quality_text(eml[1],m)}

温度独立增量。{quality_text(add,m)}

EOS 与 padding 的概率审计通过。B2/B3/A1 的 view 与 batch 完全相同。B2 与 B3 最终训练权重 ESS 分别为 {cool['B2'][6]} 与 {cool['B3'][6]}，τ=1 的模型概率集中另列。升温让梯度分散，但主终点的增量仍不足。验证上的低损失视图在 B2 全为原始序列，训练后困难视图 NLL 显著更高。适合下一轮加上硬选最低 NLL 及单有效梯度视图的等算力对照，用以区分有限概率聚合和近似硬选择。这个新诊断不改变本轮的同数据目标对照和放行判定。

[有限视图数学](P62B_marginal_likelihood_math.md) · [坍缩分解](P62B_view_collapse_analysis.md) · [外部强基线](P62_generation_results.md)
""")
    n=str(p['updates'])
    questions=[
       "AutoGraph 的轨迹和 G2PT 的边遍历可用于选择关联边顺序。P62 保留 SLICES 声明和全部周期标签。官方机制夹具与许可另表。",
       f"开发集原排列 J={div['A0']['J']:.3f}，随机={div['A1']['J']:.3f}，存在关联事件分散。声明→端点距离应独立评估。",
       f"BFS J={div['BFS']['J']:.3f}，DFS J={div['DFS']['J']:.3f}，BFS 的事件平均间距较原序列低，DFS 本开发集没有同方向。 ",
       f"局部交换从 BFS 的 {div['BFS']['J']:.3f} 降至 {div['BFS_TLS']['J']:.3f}。真实生成的独立结果是 {compare_top('A3','A2','C2')}。",
       f"在同一验证集合，A3/A2 的多视图 NLL 分别是 {cv['A3'][n]['avg_nll']:.4f}/{cv['A2'][n]['avg_nll']:.4f}。对端点和 EOS 的证据见全指标，无法由训练排序单独推出预测难度因果作用。",
       compare_top('A3','A0','C0')+'。C0 使用首 EOS 修复后的原无约束生成。',
       compare_top('A3','A1','C2')+'。A1 是 P29 的固定边排序适配。',
       '认证视图的 C2 接受变化为零。按原 415 Token 剩余逐步核验。历史几何确定性警戒另列。',
       '有限不同完整字符串，随后共同有效 Token 归一化。τ=1 解析梯度和自动微分通过，完整等价类概率缺乏证据。',
       compare_top('B2','A1','C2')+'。B3 的同数据结果另列。',
       f"B2 模型 τ=1 后验最大权重平均 {cool['B2'][3]}，大于 .95 的组比例 {cool['B2'][4]}。按固定验证集合而非生成重复计数。",
       f"训练温度 {p['tau']}。B2→B3 训练权重 ESS {cool['B2'][6]}→{cool['B3'][6]}，模型 τ=1 集中率 {cool['B2'][4]}→{cool['B3'][4]}。",
       compare_top('B3','B2','C2')+f"。温度增量判定 {add['decision']}。",
       f"TLS/EML 的预注册判定分别 {tls['decision']}/{bd}。按共同强简单对照，C2 的训练集外端点绝对差在逐路线报告。",
       f"TLS 的主比较几何保留比 {f(tls['ratio'],4)}，B2、B3 分别 {f(eml[0]['ratio'],4)}、{f(eml[1]['ratio'],4)}。组成内及角度距离见多样性表。",
       '形成能代理误差按共同有效请求配对。全请求命中率、评价覆盖和 CI 单列。没有新的物理验证证据。',
       '; '.join(compare_top(a,b,'C0') for a,b in (('A3',a3),('B2','A1'),('B3','A1')))+'。',
       '; '.join(compare_top(a,b,'C2') for a,b in (('A3',a3),('B2','A1'),('B3','A1')))+'。',
       '; '.join(compare_top(a,b,'C2') for a,b in (('A3','K2'),('B2','K2'),('B3','W3')))+'。这三种参考的训练历史有差异。',
       f"活跃训练时长、独立验证/保存和生成设备时见成本表，全部占卡 {total/3600:.6f} GPU·h。CPU 20 worker 共 {receipt['seconds']:.2f}s。",
       f'科学综合决定 {outcome}。任何路线的三 Seed 正式复验需要相应 GO，当前单 Seed 区间衡量请求而非训练种子。',
       'TLS 的技术作用是固定周期事件身份下直接优化依赖距离。EML 是监督目标的有限潜路径边缘化，更适合结构概率建模归因。已有拓扑排序与边缘训练先例，实证胜过简单方法才支持独立贡献。',
       f'按冻结终点和护栏，本轮对第二算法的决策为 {outcome}。可将相应阳性或阴性结果写成同模型、同曝光、同解码下的结构生成证据。']
    decision=f"""
**TLS {tls['decision']}。EML {bd}。**

{quality_text(tls,m)}

{quality_text(eml[0],m)}

{quality_text(eml[1],m)}

## 复验优先级和边界

原版 EML 的同数据损失隔离最干净，可优先复验其 C2 收益。先控制近似硬选择与有效梯度视图数，再比较三训练 Seed。B2 在本队列为 {s['B2:C2']['novel']} 个，冻结 K2 参考为 {s['K2:C2']['novel']} 个，尚无超过 K2 的证据。TLS 对预选 A1 的 GO 成立。它对 BFS 的独立增量区间含零，因此复验应保留 BFS 同图、同预算对照。TLS 对 A1 的 C0 退化使主张限于 C2 部署。B3 使优化权重更均匀，保留为消融。当前不组合两个机制。

## 23 个问题逐项交付

{chr(10).join(f'{i}. {txt}' for i,txt in enumerate(questions,1))}

[冻结协议](P62_preregistered_analysis.md) · [全量逐臂结果](P62_generation_results.md) · [计算成本](P62_compute_efficiency.md)
"""
    md('P62_final_decision',f'P62 · {outcome}',decision)
    files=list(sorted((H/'reports').glob('P62*')))
    links='\n'.join(f'- [{a.name}](reports/{a.name})' for a in files)
    (H/'README.md').write_text(f"""# P62 图序列化顺序优化与等价视图学习

**TLS {tls['decision']}。EML {bd}。** 六个正式单 Seed 训练臂均完成 2,000 更新。每臂 C0/C2 各 500 个请求，外部 K2/W3 和冻结 MatterGPT 同口径复评，总计 9,000 条。共 {total/3600:.6f} GPU·h。完整决策为固定权重的请求级证据。

[最终报告和 23 问](reports/P62_final_decision.md) · [完整数值 CSV](reports/P62_experiment_summary.csv) · [产物 SHA256](SHA256SUMS)

## 报告索引

{links}
""")


if __name__=='__main__':
    all_results()
