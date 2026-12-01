"""Development-only selection. Formal results are not inputs."""
import sys
from statistics import mean

from p64 import H,SEEDS,read,root,sha,write
from plan64 import EARLY,LAYERS
from weights64 import norm_alpha


def prof(q,k):
    return 100*q[k]/q['n']


def select():
    assert not (H/'manifests/formal_jobs.json').exists()
    p0=read('metrics/proxy_gate.json')
    prefix=read('metrics/prefix_distribution.json')
    dev={s:read(root(f'dev_{s}')/'metrics/statistics.json')['arms'] for s in SEEDS}
    areas=('novel','joint','hits','reasonable')
    score={}
    for a in dev[SEEDS[0]]:
        if not a.endswith(':C2'):
            continue
        name=a.split(':')[0]
        score[name]={k:mean(prof(dev[s][a],k) for s in SEEDS) for k in areas}
    def choice(names):
        qualifying=[a for a in names if all(score[a][k]>=score['F'][k]-2 for k in ('novel','reasonable'))]
        if p0['passed'] and qualifying:
            ranked,criteria=qualifying,('joint','novel','hits')
        else:
            ranked,criteria=names,('novel','reasonable','joint')
        return sorted(ranked,key=lambda a:(tuple(-score[a][k] for k in criteria),a))[0]
    win=choice([f'{k}{v}' for k in ('M','K') for v in (25,50,75)])
    early=choice([f'{k}S{v:04d}' for k in ('M','K') for v in EARLY])
    temp=choice(['T08','T12'])
    module=[]
    for sd in SEEDS:
        r=dev[sd]
        a=r['restore_sequence:C2']; b=r['restore_property:C2']; m=r['K:C2']; f=r['F:C2']
        order=prefix[f'{sd}:restore_sequence']['condition_kl']['masked']-prefix['start']['condition_kl']['masked']
        module.append(dict(seed=sd,novel_rescue=prof(a,'novel')-prof(m,'novel'),
            joint_over_start=prof(a,'joint')-prof(f,'joint'),hit_over_other=prof(a,'hits')-prof(b,'hits'),
            fixed_prefix_condition_kl_delta=order))
    gate=p0['passed'] and all(r['novel_rescue']>=3 and r['joint_over_start']>=2 and r['hit_over_other']>=2
        for r in module) and (all(r['fixed_prefix_condition_kl_delta']>0 for r in module) or
                             all(r['fixed_prefix_condition_kl_delta']<0 for r in module))
    write('manifests/development_gate.json',dict(layer_gate=gate,proxy_gate=p0['passed'],module=module,
          selected_global=win,selected_early=early,selected_temperature=temp,score=score,
          rule_sha=sha(H/'reports/P64_development_rules.md')))
    choices={}
    def set_(label,arm,step=2000,a=1.,t=1.,desc=None):
        choices[label]=dict(arm=arm,step=step,coeff=[a,a],temperature=t,development=desc)
    set_('A0','A0',0,0.,desc='F')
    set_('A1','A1',desc='M')
    set_('A2','A6',desc='K')
    set_('A3','A1' if early[0]=='M' else 'A6',int(early[2:]),desc=early)
    set_('A4','A0',0,0.,.8 if temp=='T08' else 1.2,desc=temp)
    set_('A5','A1' if win[0]=='M' else 'A6',a=int(win[1:])/100,desc=win)
    write('manifests/selection.json',dict(choices=choices,layer_gate=gate,proxy_gate=p0['passed'],
           development_rule_sha=sha(H/'reports/P64_development_rules.md')))
    print('selection',win,early,temp,'layer',gate,'proxy',p0['passed'],flush=True)


def add_layer():
    import math
    s=read('manifests/selection.json')
    g=read('manifests/development_gate.json')
    assert g['layer_gate']
    rows={sd:read(root(f'layer_{sd}')/'metrics/statistics.json')['arms'] for sd in SEEDS}
    dev={sd:read(root(f'dev_{sd}')/'metrics/statistics.json')['arms'] for sd in SEEDS}
    global_=g['selected_global']+':C2'
    winner=max(range(len(LAYERS)),key=lambda i:(mean(prof(rows[sd][f'L{i}:C2'],'joint') for sd in SEEDS),-i))
    ac,ab=LAYERS[winner]
    diff=[prof(rows[sd][f'L{winner}:C2'],'joint')-prof(dev[sd][global_],'joint') for sd in SEEDS]
    ok=mean(diff)>=2 and min(diff)>=0
    norms={str(sd):norm_alpha(read('metrics/parameter_drift.json')[f'{sd}:A6:2000'],ac,ab) for sd in SEEDS}
    write('manifests/layer_gate.json',dict(qualified=ok,winner=winner,development_gain=diff,alphas=[ac,ab],norm=norms))
    if ok:
        s['choices']['A6']=dict(arm='A6',step=2000,coeff=[ac,ab],temperature=1.,development=f'L{winner}')
        s['choices']['A7']=dict(arm='A6',step=2000,coeff={i:[x,x] for i,x in norms.items()},temperature=1.,development='A6 norm matched')
        write('manifests/selection.json',s)


if __name__=='__main__':
    select() if sys.argv[1]=='develop' else add_layer()
