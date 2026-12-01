"""P64 confirmatory effect, resource and decision reports."""
import csv
import itertools
import math
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from scipy.stats import t

from p64 import H,P63,SEEDS,read,root,write
from report_develop64 import development, prefixes, rate, report, trajectory
from result_reports63 import val,band,md_table,pct


ARMS={'A0':'Frozen','A1':'MLE','A2':'K2','A3':'Early stopping',
      'A4':'Temperature','A5':'WiSE-FT','A6':'Layer-wise','A7':'Norm-matched'}


def pool(c,k):
    s=[r[k] for r in c]
    seed=[r['delta_pp'] for r in s]
    point=mean(seed)
    sd=stdev(seed)
    d=t.ppf(.975,2)*sd/math.sqrt(3)
    a=np.mean([r['bootstrap'] for r in s],axis=0)
    q=lambda x,p:list(np.quantile(x,[p/2,1-p/2]))
    return dict(delta=point,seeds=seed,sd=sd,seed95=[point-d,point+d],raw95=q(a,.05),
        centered95=q(a-a.mean()+point,.05),centered975=q(a-a.mean()+point,.025),
        centered9875=q(a-a.mean()+point,.0125))


def formal_stats():
    kits={sd:read(root(f'formal_{sd}')/'metrics/statistics.json') for sd in SEEDS}
    keys=kits[101]['comparisons']
    mux={}
    for k in keys:
        c=[kits[sd]['comparisons'][k] for sd in SEEDS]
        m={v:pool(c,v) for v in ('joint','novel','hits','unique','reasonable')}
        geo=[v['geometry'] for v in c]
        rat=[g['left']['pair']/g['right']['pair'] for g in geo if g.get('left') and g.get('right') and g['right']['pair']>0]
        proxy=[v['proxy']['mean'] for v in c]
        m['geometry']=dict(ratio=mean(rat) if len(rat)==len(c) else None,
              ratios=rat,by_seed=geo)
        m['proxy']=dict(mean=mean(proxy) if None not in proxy else None,by_seed=[v['proxy'] for v in c])
        m['subsample']={sd:{h:v for h,v in z.items() if h.startswith('without_')} for sd,z in zip(SEEDS,c,strict=True)}
        mux[k]=m
    write('metrics/formal_comparisons.json',mux)
    return kits,mux


def table_arms(kits):
    q={}
    for arm,dec in itertools.product(ARMS,('C0','C2')):
        key=f'{arm}:{dec}'
        rows=[kits[sd]['arms'].get(key) for sd in SEEDS]
        if any(r is None for r in rows):
            continue
        metric=('novel','joint','reasonable','unique','hits','matched','repeat','proxy_n','parse','syntax','full')
        rec={r:mean(rate(v,r) for v in rows) for r in metric}
        rec.update(geometry=mean(v['geometry']['pair'] for v in rows),mae=mean(v['proxy_mae'] for v in rows),
         throughput=mean(60*v['novel']/(v['clock']['stream_wall']+v['clock']['matching_s']) for v in rows),
         throughput_joint=mean(60*v['joint']/(v['clock']['stream_wall']+v['clock']['matching_s']) for v in rows),
         tokens_s=mean(v['clock']['tokens']/v['clock']['wall_generation'] for v in rows),
         ns=[v['n'] for v in rows],geometry_nearest=mean(v['geometry']['nearest'] for v in rows),
         geometry_angle=mean(v['geometry']['angle'] for v in rows),clusters=mean(v['geometry']['clusters'] for v in rows),
         composition_entropy=mean(v['composition_entropy'] for v in rows))
        q[key]=rec
    write('metrics/formal_means.json',q)
    return q


def checks(q,route):
    g=q['geometry']['ratio']
    prop=q['proxy']['mean']
    guard=q['reasonable']['delta']>=-2 and g is not None and g>=.95
    if route=='inverse':
        guard=guard and prop is not None and prop<=.05
    x=q['joint'] if route=='inverse' else q['novel']
    size=x['delta']>=3
    ci=bool(x['centered975'][0]>0)
    guard=guard and (q['novel']['delta']>=-2 if route=='inverse' else q['hits']['delta']>=-2)
    return dict(pass_=size and ci and guard,effect_ok=size,ci_ok=ci,guard_ok=guard,g=g,proxy=prop)


def verdict(mux,response):
    q=mux['A5-A0:C2']
    proxy=read('metrics/proxy_gate.json')['passed']
    gates={'inverse':checks(q,'inverse'),'structure':checks(q,'structure')}
    gates['inverse']['evaluation_supported']=proxy
    gates['inverse']['pass_'] &= proxy
    def stronger(k):
        return all(mux[f'A5-{i}:C2'][k]['delta']>0 and mux[f'A5-{i}:C2'][k]['centered95'][0]>0 for i in ('A3','A4'))
    deploy={'inverse':stronger('joint'),'structure':stronger('novel')}
    rescue=all(mux[f'A5-{a}:C2']['novel']['delta']>0 for a in ('A1','A2'))
    retained=q['novel']['delta']>=-2 and q['reasonable']['delta']>=-2 and q['geometry']['ratio']>=.95
    layer_status='NOT_ADMITTED'
    if 'A6-A5:C2' in mux:
        endpoint='joint' if proxy else 'novel'
        ok=all(mux[f'A6-{x}:C2'][endpoint]['delta']>=2 and mux[f'A6-{x}:C2'][endpoint]['centered9875'][0]>0
               for x in ('A3','A4','A5','A7'))
        layer_status='PASS' if ok else 'FAIL'
    if any(gates[k]['pass_'] and deploy[k] for k in gates):
        decision='GO'
        reason='全局融合达到预注册的实际收益，简单温度和早停对照通过。标准机制作为后续保持式训练对照。'
    elif rescue and retained and q['joint']['delta']>0 and not proxy:
        decision='CONDITIONAL GO'
        reason='当前融合恢复了新颖产出并有代理联合端点的正向信号。三目标评价门不足，后续只允许独立核查评价可靠性和效应。'
    else:
        decision='STOP'
        reason='当前融合配置未获得相对冻结模型及简单对照的充分增量。保留已观测的结构恢复和代理折中。P65 训练未放行。'
    write('metrics/final_decision.json',dict(decision=decision,reason=reason,route=gates,
        deployment=deploy,layer_status=layer_status,structure_rescue_both_ft=rescue,retained=retained,proxy_gate=proxy))
    return decision,reason,gates,deploy,layer_status


def ledger():
    rows=[]
    for f in sorted((H/'metrics').glob('*_lease.tsv')):
        with f.open() as p:
            q=next(csv.DictReader(p,delimiter='\t'))
        q['seconds']=float(q['end_epoch'])-float(q['start_epoch'])
        q['evidence']=str(f.relative_to(H))
        rows.append(q)
    total=sum(h['seconds'] for h in rows)
    assert total<=7200 and all(h['exit']=='0' for h in rows)
    tapes=['develop','layer','formal']
    cpu={s:read(f'metrics/{s}_reconstruction_receipt.json') for s in tapes if (H/f'metrics/{s}_reconstruction_receipt.json').exists()}
    write('metrics/resource_ledger.json',dict(leases=rows,total_gpu_s=total,total_gpu_h=total/3600,reconstruction=cpu))
    report('compute_efficiency',f"""# 计算成本

总 GPU 持卡 {total/3600:.6f} GPU·h，预算 2 GPU·h。两卡为 compute-2 物理 0、5。CUDA 计时、进程已执行租约、CPU 资源分别报告。所有模型使用同宽主干推理。融合和载入计入持卡，K2 训练辅助头在实际生成图之外。

"""+md_table(['阶段','卡','UUID','秒','GPU·h','退出'],
            [[x['stage'],x['card'],x['uuid'],val(x['seconds']),val(x['seconds']/3600,5),x['exit']] for x in rows])+
    '\n\n'+md_table(['CPU阶段','worker','请求','墙钟秒','超时'],[[s,q['cpu_workers'],q['n'],val(q['seconds']),q['by_status'].get('WATCHDOG_TIMEOUT',0)]
           for s,q in cpu.items()])+"""

吞吐按从本臂第一批生成至本臂末条重构判定的混合队列墙钟，再计匹配耗时。跨设备和其他任务负载会影响观测值。设备事件、generation wall、reconstruction CPU 和匹配时间见 CSV。[完整账本](../metrics/resource_ledger.json)
""")
    return rows,total,cpu


def csv_summary(kits):
    entries=[]
    for stage in ('develop','layer','formal'):
        f=H/f'manifests/{stage}_jobs.json'
        if not f.exists():
            continue
        jobs=read(f)
        for j in jobs.values():
            panel=j['panel']; a=j['label']
            v=read(root(panel)/'metrics/statistics.json')['arms']
            for d in j['decoders']:
                s=v[f'{a}:{d}']
                g=s['geometry'] or {}
                tw=s['clock']['stream_wall']+s['clock']['matching_s']
                entries.append(dict(stage=stage,panel=panel,seed=j['spec']['seed'],arm=a,source_arm=j['spec']['arm'],
                     step=j['spec']['step'],alpha_c=j['spec']['coeff']['property'],alpha_b=j['spec']['coeff']['sequence'],
                     temperature=.9*j['temperature'],target=j['target'],decoder=d,identity=j['identity'],n=s['n'],
                     reasonable=s['reasonable'],novel=s['novel'],hits=s['hits'],joint=s['joint'],parse=s['parse'],
                     full=s['full'],syntax=s['syntax'],unique=s['unique'],repeat=s['repeat'],matched=s['matched'],
                     formula_entropy=s['composition_entropy'],proxy_n=s['proxy_n'],mae=s['proxy_mae'],
                     proxy_mean=s['proxy_mean'],proxy_median=s['proxy_median'],geom_pair=g.get('pair'),
                     geom_near=g.get('nearest'),geom_angle=g.get('angle'),geom_clusters=g.get('clusters'),
                     novel_per_min=60*s['novel']/tw,joint_per_min=60*s['joint']/tw,timeout=s['status'].get('WATCHDOG_TIMEOUT',0),
                     **s['clock']))
    with (H/'reports/P64_experiment_summary.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(entries[0]))
        out.writeheader()
        out.writerows(entries)
    return entries


def formal_reports(kits,mux,means,selected):
    core=md_table(['方法','C0库外 %','C2库外 %','C2合理 %','C2命中 %','C2联合 %','C2几何','C2代理MAE','C2库外/min'],
       [[ARMS[a],val(means[a+':C0']['novel']),val(q['novel']),val(q['reasonable']),val(q['hits']),val(q['joint']),
            val(q['geometry'],4),val(q['mae'],4),val(q['throughput'])] for a in selected for q in [means[a+':C2']]])
    rows=[]
    for s in SEEDS:
        for a in selected:
            for dec in ('C0','C2'):
                x=kits[s]['arms'][a+':'+dec]
                n=x['n']
                rows.append([s,ARMS[a],dec,pct(x['syntax'],n),pct(x['full'],n),pct(x['reasonable'],n),
                    pct(x['unique'],n),pct(x['novel'],n),pct(x['hits'],n),pct(x['joint'],n),val(x['proxy_mae'],4)])
    comp=[]
    for k,q in mux.items():
        for m in ('novel','joint','hits'):
            z=q[m]
            comp.append([k,m,' / '.join(val(x) for x in z['seeds']),val(z['delta']),val(z['sd']),
                         band(z['raw95']),band(z['centered95']),band(z['centered975']),band(z['seed95'])])
    report('generation_results',"""# 独立请求确认

三训练来源权重来自 P63。本轮用于开发挑选的融合策略在不同请求 RNG 下评估。C0 和 C2 解码分别保留结果。冻结权重在三个请求面板采样。

"""+core+'\n\n'+md_table(['Seed','臂','解码','语法','重构','合理','合理唯一','库外','命中','联合','代理MAE'],rows)+
     '\n\n'+md_table(['配对','终点','101/102/103 pp','均值 pp','SD','原请求95%','居中请求95%','族校正97.5%','训练来源 t(2)'],
                       comp)+f"""

集合重抽估计有重复类缺失，原百分位和居中区间都保留。条件于模型的请求区间与训练来源不确定性分别解读。等请求规模的无放回敏感性见 JSON。[统计](../metrics/formal_comparisons.json) · [CSV](P64_experiment_summary.csv)
""")
    property_rows=[]
    diversity=[]
    for k,q in mux.items():
        for sd,h in zip(SEEDS,q['proxy']['by_seed'],strict=True):
            property_rows.append([k,sd,h['n'],val(h['mean'],5),band(h['ci'],5)])
        for sd,h in zip(SEEDS,q['geometry']['by_seed'],strict=True):
            l=h.get('left',{}); r=h.get('right',{})
            diversity.append([k,sd,h['n'],val(l.get('pair'),4),val(r.get('pair'),4),band(h.get('pair_ci'),4),
                val(l.get('nearest'),4),val(r.get('nearest'),4),val(l.get('angle'),4),val(r.get('angle'),4)])
    report('property_control',"""# 正式形成能代理

所有条件统一 −1 eV/atom，原窗口半宽 0.35。有效命中率、联合产出按全请求。每个结构类只有经已审计库匹配后确定新颖且出现至少一次合理命中时计 1。同一请求产生不同材料时只比较代理绝对误差。P0 的可靠边界见三目标报告。

"""+core+'\n\n'+md_table(['配对','Seed','共同可评n','配对 MAE 差','95% CI'],property_rows)+
       '\n\n[三目标响应](P64_property_condition_response.md) · [逐臂指标](P64_experiment_summary.csv)\n')
    report('novelty_diversity_analysis',"""# 结构新颖性和几何

全量指纹、全请求重复与训练库匹配率分别在 CSV。下表为每个配对固定等量的几何比较，另将相同组成分层用于检查在成分相同下的差异。去重使用固定时间顺序和双向 StructureMatcher。同一类多次出现仅计一次。训练库范围 1,903。

"""+md_table(['配对','Seed','同规模n','左两两','右两两','差95%','左最近','右最近','左角','右角'],diversity)+
      '\n\n[几何全证据](../runs/) · [同组成几何](../metrics/formal_comparisons.json)\n')
    return core


def pareto(d,m):
    def top(rows):
        return [a for a,x in rows.items() if not any(
            a!=b and y['novel']>=x['novel'] and y['hits']>=x['hits'] and
            (y['novel']>x['novel'] or y['hits']>x['hits']) for b,y in rows.items())]
    formal={k[:-3]:v for k,v in m.items() if k.endswith(':C2')}
    r=dict(dev=top(d),formal=top(formal))
    write('metrics/pareto.json',r)
    report('pareto_frontier',"""# 新颖性、命中与代价

有限候选二维 Pareto 前沿以库外合理唯一与全请求有效命中共同最大化。保留代理 MAE、几何守卫和联合产出作为额外判断条件。前沿成员相互折中，入选本身不证明相对冻结模型有优势。

"""+f"开发前沿 {', '.join(r['dev'])}。正式 C2 前沿 {', '.join(r['formal'])}。\n\n"+
       '[折中图](../figures/tradeoffs.pdf) · [开发矩阵](../metrics/development_means.json) · [正式均值](../metrics/formal_means.json)\n')
    return r


def main():
    history=trajectory()
    d,response=development()
    prefixes()
    kits,mux=formal_stats()
    means=table_arms(kits)
    selected=read('manifests/selection.json')['choices']
    a,b,gates,deployment,layer=verdict(mux,response)
    costs,used,cpu=ledger()
    entries=csv_summary(kits)
    core=formal_reports(kits,mux,means,selected)
    front=pareto(d,means)
    from report_final64 import finish
    finish(history,d,response,means,mux,selected,a,b,gates,deployment,layer,used,cpu,core,front,entries)


if __name__=='__main__':
    main()
