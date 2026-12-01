"""The four P63 key tables from the final sealed result bundle."""
import csv
from statistics import mean,stdev

import numpy as np

from p63 import H,ARMS,TRAIN_SEEDS,ckpt,read
from result_reports63 import band,md_table,pct,val


def main():
    with (H/'reports/P63_experiment_summary.csv').open() as f:
        raw=[r for r in csv.DictReader(f) if r['panel'].isdigit()]
    index={(r['arm'],r['decoder'],int(r['seed'])):r for r in raw}
    sets={(a,d):[index[(a,d,s)] for s in TRAIN_SEEDS] for a in ARMS for d in ('C0','C2')}
    pref=read('metrics/multiseed.json')
    primary=[]
    quality=[]
    for a in ARMS:
        c2=sets[a,'C2']
        c0=sets[a,'C0']
        n=[100*int(r['novel'])/int(r['n']) for r in c2]
        primary.append([a,*[val(x) for x in n],val(mean(n)),val(stdev(n))])
        for dec,subset in [('C0',c0),('C2',c2)]:
            b=lambda k: mean([float(r[k]) for r in subset])
            rates=lambda k: 100*b(k)/b('n')
            quality.append([a,dec,val(rates('novel')),val(rates('reasonable')),
                val(rates('unique')),val(b('geometry_pair'),4),val(b('proxy_mae'),4),val(rates('hit')),
                val(b('novel_per_min_observed'),3)])
    comparison=[]
    for k,fam in [('A2','Replication'),('A3','Mechanism'),('A4','Mechanism'),('A1','Mechanism'),
                  ('A0','Deployment'),('A6','Deployment')]:
        m=pref['comparisons'][f'A5-{k}:C2']
        info=pref['decisions'][fam]['checks'][k]
        comparison.append([f'EML vs {k}',*[val(x) for x in m['seed_pp']],val(m['avg_pp']),
            band(m['raw95']),band(m['seed_t95']),info['status']])
    dyn=read('metrics/view_dynamics.json')
    grad=read('metrics/gradient_dynamics.json')
    names=['原始胜出比例 %','平均最大 EML 权重','ESS','翻转比例 %','Hard-Min 梯度余弦','Fixed-Best 梯度余弦']
    mechanism=[ [name] for name in names ]
    for i in (0,500,1000,2000):
        v=[dyn[f'{s}:{i}:validation'] for s in TRAIN_SEEDS]
        g=[grad[f'{s}:{i}'] for s in TRAIN_SEEDS]
        max_weight=[]
        for s in TRAIN_SEEDS:
            z=read(ckpt(s,'A5',i)/'validation.json')
            dif=np.asarray([abs(r['detail'][1]['nll']-r['detail'][0]['nll']) for r in z])
            max_weight.append(float((1/(1+np.exp(-dif))).mean()))
        columns=[100*mean([q['original'] for q in v]),mean(max_weight),
            mean([q['eff_views'] for q in v]),100*mean([q['switch_vs_start'] for q in v]),
            mean([x['A3']['all']['cosine'] for x in g]),mean([x['A4']['all']['cosine'] for x in g])]
        for j,x in enumerate(columns):
            mechanism[j].append(val(x,7))
    sections=[
        ('表一 · C2 训练集外合理唯一率 %',md_table(['臂','101','102','103','均值','SD'],primary)),
        ('表二 · EML 与六个对照 pp',md_table(['对照','101','102','103','均值','请求组 CI','训练 Seed CI','判定'],comparison)),
        ('表三 · 三 Seed 生成质量',md_table(['臂','解码','库外合理唯一 %','合理 %','合理唯一 %',
            '全量几何均值','代理 MAE','全请求命中 %','库外合理唯一/min'],quality)),
        ('表四 · 三 Seed 机制均值',md_table(['指标','初始化','Step 500','Step 1000','Step 2000'],mechanism)),
    ]
    body='\n\n'.join(f'## {label}\n\n{v}' for label,v in sections)
    target=H/'reports/P63_key_result_tables.md'
    target.write_text('# P63 核心结果四表\n\n'+body+
        '\n\nA0 三列为同一个冻结模型的独立请求面板。表三几何按各臂全量展示，门禁用等规模指纹报告。表四权重与 ESS 使用验证集，余弦使用固定 8 个训练探针。\n')


if __name__=='__main__':
    main()
