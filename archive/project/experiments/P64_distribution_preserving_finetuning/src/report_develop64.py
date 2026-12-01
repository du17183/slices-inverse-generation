"""Render historical and development evidence for P64."""
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np

from p64 import H,P63,SEEDS,MILESTONES,read,write,root,seed
from plan64 import RESPONSE, EARLY
from weights64 import norm_alpha
from result_reports63 import val,band,md_table,pct


def report(label,body):
    (H/f'reports/P64_{label}.md').write_text(body.rstrip()+'\n')


def rate(x,k):
    return 100*x[k]/x['n']


def panel(p):
    return read(root(p)/'metrics/statistics.json')['arms']


def mean_dev(q,name):
    cells=[q[s][name+':C2'] for s in SEEDS]
    return dict(**{k:mean(rate(x,k) for x in cells) for k in ('novel','joint','reasonable','unique','hits','matched','repeat')},
        mae=mean(x['proxy_mae'] for x in cells),geometry=mean(x['geometry']['pair'] for x in cells),
        entropy_composition=mean(x['composition_entropy'] for x in cells))


def trajectory():
    hist={i:read(P63/f'runs/diagnostic_{i:04d}/metrics/formal_statistics.json')['arms'] for i in MILESTONES if i!=250}
    recovered=panel('trajectory_0250')
    c0=panel('trajectory_C0')
    names=dict(A1='MLE',A2='Multi-view MLE',A3='Hard-Min',A5='EML',A6='K2 MTP')
    track=[]
    for a,label in names.items():
        for i in MILESTONES:
            if i==250:
                k=recovered[a+':C2']
                ref='P64 Step250 supplementary'
            elif i==0:
                k=hist[0]['A0:C2']
                ref='P63 frozen'
            else:
                k=hist[i][a+':C2']
                ref='P63 diagnostic'
            track.append(row(a,label,'C2',i,k,ref))
        for i in (0,500,2000):
            k=c0['F:C0' if i==0 else f'{a}S{i:04d}:C0']
            track.append(row(a,label,'C0',i,k,'P64 archived diagnostic requests'))
    write('metrics/trajectory.json',track)
    common=[]
    for dc in ('C2','C0'):
        for label,t in [('novel','库外合理唯一率 %'),('hits','全请求有效命中率 %'),('geometry','几何距离')]:
            vals=[]
            for a in names:
                rows={e['step']:e for e in track if e['decoder']==dc and e['arm']==a}
                vals.append([names[a],*[val(rows[i].get(label) if i in rows else None,4 if label=='geometry' else 1) for i in MILESTONES]])
            common.append(f'## {dc} · {t}\n\n'+md_table(['方法',*[str(i) for i in MILESTONES]],vals))
    report('checkpoint_trajectory',"# 快照生成轨迹\n\nSeed 101，沿用同一组 P63 诊断请求，每个快照 100 条。Step0 一个冻结端点。网格外 C0 快照留空。\n\n"+
        '\n\n'.join(common)+f"""

其余合理率、重构、训练匹配、重复、组成熵、代理 MAE 见完整机器表。P63 的三训练来源末步和本次独立请求终点分开分析。[轨迹数据](../metrics/trajectory.json) · [图](../figures/checkpoint_trajectory.pdf)
""")
    return track


def row(a,label,dec,i,k,ref):
    geom=k.get('geometry',k.get('geometry_unmatched')) or {}
    repeat=k.get('repeat',k['reasonable']-k['unique'])
    common=k.get('matched',k.get('matched_requests'))
    comp=list(k['composition'].values())
    en=float(-sum((x/sum(comp))*np.log(x/sum(comp)) for x in comp))
    return dict(arm=a,label=label,decoder=dec,step=i,n=k['n'],source=ref,novel=rate(k,'novel'),unique=rate(k,'unique'),
        reasonable=rate(k,'reasonable'),hits=rate(k,'hits'),matched=100*common/k['n'],repeat=100*repeat/k['n'],
        geometry=geom.get('pair'),proxy_mae=k.get('proxy_mae',k.get('prop_mae')),composition_entropy=en)


def response(dev):
    q=read('metrics/proxy_gate.json')
    cols=[]
    raw=[]
    for s,a in product(SEEDS,('F','M','K')):
        desc=[]
        rows=[]
        for t,k in zip(RESPONSE,('low','center','high'),strict=True):
            panel_id=f'dev_{s}' if k=='center' else f'resp_{s}_{k}'
            rr=read(root(panel_id)/f'metrics/matches_{a}_C2.json')
            m=panel(panel_id)[f'{a}:C2']
            rows.append([r['prop'] for r in rr])
            desc.append(m)
            cols.append([s,a,val(t),pct(m['proxy_n'],m['n']),val(m['proxy_mean'],4),val(m['proxy_median'],4),
                val(m['proxy_mae'],4),pct(m['hits'],m['n']),pct(m['hits'],m['proxy_n']),pct(m['joint'],m['n'])])
        means=np.asarray([e['proxy_mean'] for e in desc])
        targets=np.asarray(RESPONSE)
        slope=float(np.polyfit(targets,means,1)[0])
        valid=[(t,e) for t,w in zip(RESPONSE,rows,strict=True) for e in w if e is not None]
        corr=float(np.corrcoef(np.asarray(valid).T)[0,1])
        hi=np.asarray([np.nan if v is None else v for v in rows[2]])
        lo=np.asarray([np.nan if v is None else v for v in rows[0]])
        contrast=hi-lo
        elig=np.isfinite(contrast)
        g=np.arange(len(contrast))//4
        rng=np.random.default_rng(seed('condition response bootstrap',s,a))
        groups=int(g[-1])+1
        w=rng.multinomial(groups,[1/groups]*groups,size=4000)
        denom=w[:,g[elig]].sum(1)
        wt=w[denom>0][:,g[elig]]
        rr=wt@contrast[elig]/denom[denom>0]
        center=rows[1]
        fixed_hits=[sum(x is not None and abs(x-t)<=.35 for x in center)/len(center) for t in RESPONSE]
        raw.append(dict(seed=s,arm=a,targets=RESPONSE,model_mean=means.tolist(),slope=slope,pearson=corr,
            paired_n=int(elig.sum()),paired_high_minus_low=float(np.mean(contrast[elig])),
            high_low_ci=np.quantile(rr,[.025,.975]).tolist(),fixed_center_hit=fixed_hits,
            target_hit=[rate(z,'hits') for z in desc],coverage=[rate(z,'proxy_n') for z in desc],
            quantiles=[v['proxy_quantiles'] for v in desc]))
    write('metrics/condition_response.json',raw)
    tbl=[]
    for z in raw:
        tbl.append([z['seed'],z['arm'],val(z['slope'],4),val(z['pearson'],4),z['paired_n'],
             val(z['paired_high_minus_low'],4),band(z['high_low_ci'],4),'/'.join(val(v*100,1) for v in z['fixed_center_hit'])])
    audit=[[t,u['P0']['n'],val(u['P0']['mae'],4),val(u['P1']['mae'],4),val(u['P0']['error_bias'],4),
             val(u['P0']['coverage'],3),val(u['P0']['ic_width'],4)] for t,u in q['bins'].items()]
    report('property_condition_response',"""# 三目标条件响应

F 冻结、M 原序 MLE、K 标准 K2。−1.35、−1.0、−0.65 eV/atom 使用同一组条件 ID、晶系和 Sampling RNG，每个目标每来源 100 条。固定中心对照复用实际 −1.0 条件生成，再按三目标逐个打分，其代理均值在三目标间恒定。斜率用三目标均值，Pearson 按可评价生成条件和预测值作描述。高低差只在共同可评价请求中按四请求组配对重抽。覆盖和命中各自保留分母。

"""+md_table(['Seed','模型','目标','预测覆盖','代理均值','中位','代理MAE','有效命中','可评命中','联合产出'],cols)+
    '\n\n'+md_table(['Seed','模型','斜率','Pearson','共同n','高−低','配对CI','固定中心三目标命中 %'],tbl)+
    '\n\n## P0 代理门\n\n'+md_table(['标签桶中心','n','P0 MAE','仅组成 P1 MAE','P0偏差','80%区间覆盖','区间宽'],audit)+f"""

三目标门 {'PASS' if q['passed'] else 'FAIL'}。P0 优于既有组成 P1，与按组成固定后的结构区分能力是两项要求。验证归档里符合标签间隔 ≥0.10 的同组成对为 {len(q['within_formula'])}。标签源于快照，逐样本 DFT 来源未认证。生成代理分布、不同目标的区分和相同组成的真实能量关系须分别解释。[既有代理审计](../../P28_fudge_mbr/reports/P28_property_predictor_audit.md) · [本轮门](../metrics/proxy_gate.json) · [响应逐 Seed](../metrics/condition_response.json)
""")
    return raw


def development():
    dev={sd:panel(f'dev_{sd}') for sd in SEEDS}
    g=read('manifests/development_gate.json')
    plan=read('manifests/selection.json')
    d={key:mean_dev(dev,key) for key in g['score']}
    write('metrics/development_means.json',d)
    def core_table(names):
        return md_table(['开发臂','101库外 %','102','103','均值 %','合理 %','有效命中 %','联合 %','几何距离','MAE','匹配 %'],
            [[name,*[val(rate(dev[s][name+':C2'],'novel'),1) for s in SEEDS],val(q['novel']),val(q['reasonable']),
               val(q['hits']),val(q['joint']),val(q['geometry'],4),val(q['mae'],4),val(q['matched'])]
              for name in names for q in [d[name]]])
    cuts=['F','M25','M50','M75','M','F','K25','K50','K75','K']
    report('wiseft_development_results',f"""# WiSE-FT 共享开发网格

每个来源每内部 α 100 条 C2。两个来源的 α=0 共享同一实际冻结输出；末步 α=1 与原 M、K 基线共用。α 对照按 0、0.25、0.50、0.75、1.0 排列。开发选择 {g['selected_global']}，正式请求独立。

{core_table(cuts)}

横向比较以共同开发条件组为单位。三份权重用于开发及正式采样，正式结果只新验证这些来源的采样表现。[开发表](../metrics/development_means.json) · [选择身份](../manifests/selection.json)
""")
    report('early_stopping_comparison',f"""# 提前停止

对原序 MLE 和 K2 各检查 Step250、500、1000、1500，共三个来源。相同 100 条 C2 开发请求上选定 {g['selected_early']}。选取标准与融合一致，正式对照锁为 A3。

{core_table(['F','M',*[f'MS{i:04d}' for i in EARLY],'K',*[f'KS{i:04d}' for i in EARLY]])}
""")
    report('temperature_control',f"""# 冻结权重温度

原温度 0.90。0.72、0.90、1.08 在相同冻结权重、同批请求、top-k=50、top-p=0.90 上比较。开发选定 {g['selected_temperature']}。默认温度等于 F。正式 A4 使用指定温度，A5 保持 0.90。

{core_table(['T08','F','T12'])}
""")
    prefix_values=read('metrics/prefix_distribution.json')
    module_rows=[]
    for sd in SEEDS:
        for tag,ident in [('F','start'),('K',f'{sd}:A6:2000'),('restore_property',f'{sd}:restore_property'),
                            ('restore_sequence',f'{sd}:restore_sequence')]:
            pp=prefix_values[ident]['prob']
            q=dev[sd][tag+':C2']
            module_rows.append([sd,tag,val(pp['raw']['all']['kl'],5),val(pp['masked']['all']['kl'],5),
                                pct(q['raw_c2_pass'],q['n']),val(rate(q,'joint'))])
    report('module_restoration_analysis',f"""# 模块恢复

K2 恢复 property 即只保留 sequence 更新，恢复 sequence 即只保留 prop_nn 更新。两个消融保持所有输入、样本、验证器和计算预算。

{core_table(['F','K','restore_property','restore_sequence'])}

"""+md_table(['Seed','仅属性更新：相对K2库外差','相对冻结联合差','相对另一个恢复的命中差','固定前缀条件 KL 差'],
          [[x['seed'],val(x['novel_rescue']),val(x['joint_over_start']),val(x['hit_over_other']),val(x['fixed_prefix_condition_kl_delta'],7)]
           for x in g['module']])+'\n\n'+md_table(['Seed','臂','raw KL','C2 内 KL','C2 合法回放','联合产出率 %'],module_rows)+f"""

模块功能准入 {'PASS' if g['layer_gate'] else 'FAIL'}。代理门 {g['proxy_gate']}。交换权重后，属性嵌入与主干可能失配，两臂在工程上有效，保留为扰动对照。[阈值](P64_development_rules.md) · [证据](../manifests/development_gate.json)
""")
    report('layerwise_interpolation',f"""# 分层 LDWI 准入

判定 {'PASS' if g['layer_gate'] else 'STOP_BEFORE_LAYER_GENERATION'}。第一版只允许 prop_nn 和其余生成参数两个组，开发候选最多 (0.25,0.50)、(0.50,0.25)、(0.50,0.75)、(0.75,0.50)。本轮公开两个极端恢复的对照。A6 是否进入正式以预先封存的开发指标决定，实验名称不等于已验证的机制。[分组](P64_parameter_group_audit.md) · [恢复](P64_module_restoration_analysis.md)
""")
    drift=read('metrics/parameter_drift.json')
    lines=[]
    for sd in SEEDS:
        r=drift[f'{sd}:A6:2000']
        for ac,ab in ((.25,.5),(.5,.25),(.5,.75),(.75,.5)):
            z=norm_alpha(r,ac,ab)
            x=r['property']['delta2']; y=r['sequence']['delta2']
            assert np.isclose(z*z*(x+y),ac*ac*x+ab*ab*y)
            lines.append([sd,ac,ab,val(z,8),val(x/(x+y),8)])
    report('matched_norm_control',"""# 匹配参数偏移幅度

若分层候选通过门，A7 用全局 α=√((αc²Dc+αb²Db)/(Dc+Db))，其中 Dc、Db 为各组 task vector 的二范数平方。这保持更新的总体欧氏范数。下面只做现有权重的算术证明和记录。

"""+md_table(['Seed','αc','αb','匹配α','属性组Δ²占比'],lines)+f"""

本轮 A7 {'进入正式' if 'A7' in plan['choices'] else '未执行生成，因为 A6 未取得开发资格'}。控制包括各 Seed 真实 norm α，而非笼统以相同 α 取代。[逐组范数](../metrics/parameter_drift.json)
""")
    return d,response(dev)


def prefixes():
    data=read('metrics/prefix_distribution.json')
    ids=read('manifests/fixed_prefix_groups.json')
    steps=read('metrics/parameter_drift.json')
    static=read('manifests/parameter_groups.json')
    rows=[]
    for key,entry in data.items():
        raw=entry['prob']['raw']['all']; c2=entry['prob']['masked']['all']
        rows.append([key,var(raw,'kl'),var(c2,'kl'),var(raw,'entropy'),var(c2,'entropy'),
             var(raw,'top1'),var(c2,'top1'),var(raw,'eos_probability'),
             var(entry['prob']['raw']['U'],'index_probability'),var(entry['prob']['raw']['V'],'index_probability'),
             var(entry['prob']['raw']['periodic'],'image_probability'),var(entry.get('condition_kl',{}),'masked')])
    report('probability_distribution_shift',f"""# 共同前缀分布变化

在 {len(ids['groups'])} 个固定认证验证序列、{ids['positions']} 个 token 位置上作 FP32 teacher forcing。比较 KL(冻结‖当前)、熵、top-1、EOS、U/V 端点与周期标签质量。C2 列在合法集合内重新归一化，位于 top-k 和 top-p 之前。附表保留每阶段的 masked 及 raw 结果。末步条件 KL 按同一个序列和晶系对条件 −1.35 与 −0.65 比较。所有 KL 限于固定上下文。

"""+md_table(['Seed/臂/步','KL raw','KL C2','熵 raw','熵 C2','top1 raw','top1 C2','EOS raw','U raw','V raw','周期 raw','条件 KL C2'],rows)+
    '\n\n[阶段概率](../metrics/prefix_distribution.json) · [固定上下文](../manifests/fixed_prefix_groups.json)\n')
    classes=defaultdict(int)
    for _,r in static.items():
        if r['parameter']:
            classes[r['group']]+=int(np.prod(r['shape']))
    small=[]
    for tag,r in steps.items():
        small.append([tag,val(r['property']['relative'],6),val(r['sequence']['relative'],6),val(r['property']['delta2'],7),
                      val(r['sequence']['delta2'],5),var(data[tag]['prob']['raw']['all'],'kl')])
    relationship={}
    raw_kl=[data[tag]['prob']['raw']['all']['kl'] for tag in steps]
    c2_kl=[data[tag]['prob']['masked']['all']['kl'] for tag in steps]
    for g in ('property','sequence'):
        v=[r[g]['relative'] for r in steps.values()]
        relationship[g]=[float(np.corrcoef(v,q)[0,1]) for q in (raw_kl,c2_kl)]
    write('metrics/parameter_drift_kl_correlations.json',relationship)
    report('parameter_group_audit',f"""# 参数分组与偏移

prop_nn 对连续形成能输入作独立线性投影，权重和 bias 共 {classes['property']} 个参数。晶系 sym_nn、类型嵌入、多流层、token、位置、归一化和输出头均列入其余 {classes['sequence']} 个参数。这样分组能隔离显式入口的参数变化。主干也参与处理形成能，功能归属仍须通过恢复效果验证。输出头与输入嵌入未共享。

"""+md_table(['Seed/臂/步','r属性','r其余','Δ²属性','Δ²其余','raw KL'],small)+
    f'\n\n跨 75 个重复来源快照的 Pearson。属性组相对漂移与 raw/C2 KL 分别为 {relationship["property"][0]:.4f}、{relationship["property"][1]:.4f}，其余参数为 {relationship["sequence"][0]:.4f}、{relationship["sequence"][1]:.4f}。来源、步数和方法有共同趋势，相关值用于描述。[分组](../manifests/parameter_groups.json) · [偏移](../metrics/parameter_drift.json)\n')


def var(d,k):
    return val(d.get(k),6)
