"""Sealed development, conditional layer pilot and confirmatory job manifests."""
from collections import Counter
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys
from statistics import mean

from generate64 import roster,spec
from p64 import H,P63,P62,ROOT,SEEDS,TARGET,BATCH,LIMIT,WORKERS,TIMEOUT,read,write,seal,seed,sha,root
from weights64 import norm_alpha

EARLY=(250,500,1000,1500)
RESPONSE=(-1.35,-1.,-.65)
ALPHA=(.25,.5,.75)
LAYERS=((.25,.5),(.5,.25),(.5,.75),(.75,.5))


def gpu_used():
    total=0.
    for p in (H/'metrics').glob('*_lease.tsv'):
        with p.open() as f:
            r=next(csv.DictReader(f,delimiter='\t'))
        total+=float(r['end_epoch'])-float(r['start_epoch'])
    assert total<=LIMIT
    return total


def stable(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def create(stage):
    jobs={}
    def write_roster(panel,rows):
        f=H/f'manifests/requests/{panel}.json'
        if not f.exists():
            write(f,rows)
        assert rows==read(f)
        return str(f)
    def add(panel,label,model,tape,decoders=('C2',),temp=1.,use_target=TARGET):
        assert 0<temp<=2 and decoders
        key=f'{panel}:{label}'
        assert key not in jobs
        shape=dict(spec=model,temperature=temp)
        jobs[key]=dict(panel=panel,label=label,spec=model,temperature=temp,decoders=decoders,
                       requests=tape,request_sha=sha(tape),identity=stable(shape),target=use_target)
    def save():
        write(f'manifests/{stage}_jobs.json',jobs)
        existing=[H/'configs/plan.json',H/'configs/user_protocol.md',H/'configs/env.sh',
            H/'configs/launch.sh',H/'manifests/input_lock.json',H/'manifests/parameter_groups.json',
            H/f'manifests/{stage}_jobs.json',*[H/'src'/f for f in ('p64.py','weights64.py','generate64.py','plan64.py')],
            *[j['requests'] for j in jobs.values()]]
        if stage=='formal':
            existing += [H/'manifests/selection.json',H/'reports/P64_preregistered_analysis.md']
        seal(f'configs/{stage}.sha256',existing)
        print(stage,len(jobs),'jobs',sum(len(read(v['requests']))*len(v['decoders']) for v in jobs.values()),'requests',flush=True)
    return add,write_roster,save,jobs


def add_prop(add,panel,tape,sd,models):
    for label,s in models.items():
        add(panel,label,s,tape)


def development():
    b=read('metrics/benchmark.json')
    assert all(t['exact'] for r in b['checks'].values() for t in r.values())
    keep=read('manifests/input_lock.json')
    assert keep['vocabulary_size']==183 and keep['block_size']==415
    history=read(P63/'manifests/generation_jobs.json')
    used={r['sampling_seed'] for f in {j['requests'] for j in history.values()} for r in read(f)}
    used|={r['sampling_seed'] for r in read(P62/'manifests/requests.json')}
    add,save_tape,save,jobs=create('develop')
    for sd in SEEDS:
        panel=f'dev_{sd}'
        tape=save_tape(panel,roster(100,sd,'dev'))
        groups={'F':spec(sd,'A0',0),'M':spec(sd,'A1',2000),'K':spec(sd,'A6',2000)}
        for a,s in groups.items():
            add(panel,a,s,tape)
        for label,arm in [('M','A1'),('K','A6')]:
            for z in ALPHA:
                add(panel,f'{label}{int(z*100):02d}',spec(sd,arm,2000,z,z),tape)
            for step in EARLY:
                add(panel,f'{label}S{step:04d}',spec(sd,arm,step),tape)
        for tag,factor in [('T08',.8),('T12',1.2)]:
            add(panel,tag,groups['F'],tape,temp=factor)
        for z,tag in [(RESPONSE[0],'low'),(RESPONSE[-1],'high')]:
            label=f'resp_{sd}_{tag}'
            sub=save_tape(label,roster(100,sd,'dev',z))
            for a,s in groups.items():
                add(label,a,s,sub,use_target=z)
        for name,ac,ab in [('restore_property',0.,1.),('restore_sequence',1.,0.)]:
            add(panel,name,spec(sd,'A6',2000,ac,ab),tape)
        assert not ({r['sampling_seed'] for r in read(tape)}&used)
    # Recover the missing Step 250 on the identical archived diagnostic request tape.
    prior=history['diagnostic_0000:A0']['requests']
    for arm in ('A1','A2','A3','A5','A6'):
        add('trajectory_0250',arm,spec(101,arm,250),prior)
    # C0 distribution trajectory on the same old diagnostic request ids.
    add('trajectory_C0','F',spec(101,'A0',0),prior,('C0',))
    for arm in ('A1','A2','A3','A5','A6'):
        for step in (500,2000):
            add('trajectory_C0',f'{arm}S{step:04d}',spec(101,arm,step),prior,('C0',))
    total=sum(len(read(v['requests']))*len(v['decoders']) for v in jobs.values())
    nc0=sum(len(read(v['requests'])) for v in jobs.values() if 'C0' in v['decoders'])
    cost=((total-nc0)*b['timing_s']['C2']+nc0*b['timing_s']['C0'])/20*1.5+len(jobs)*3+20
    assert cost<2900,(cost,total)
    write('configs/plan.json',dict(seeds=SEEDS,n_dev=100,max_gpu_s=LIMIT,target=TARGET,attribute_halfwidth=.35,
        response_targets=RESPONSE,alpha=ALPHA,early_steps=EARLY,temperature=[.8,1.,1.2],layer_candidates=LAYERS,
        cpu_workers=WORKERS,cpu_task_timeout_s=TIMEOUT,gen_batch=BATCH,bootstrap_count=4000,
        bootstrap_seed=seed('statistics'),stage_caps={'benchmark':220,'develop':2900,'layer':560,'formal':3160},
        predicted_develop_gpu_s=cost))
    save()


def layer():
    s=read('manifests/development_gate.json')
    add,tape,save,jobs=create('layer')
    if not s['layer_gate']:
        return
    for sd in SEEDS:
        panel=f'layer_{sd}'
        f=tape(panel,roster(100,sd,'dev'))
        for i,(ac,ab) in enumerate(LAYERS):
            add(panel,f'L{i}',spec(sd,'A6',2000,ac,ab),f)
    save()


def confirmation():
    select=read('manifests/selection.json')
    bench=read('metrics/benchmark.json')
    add,tape,save,jobs=create('formal')
    num=len(select['choices'])
    def cost(n):
        return num*len(SEEDS)*(sum(bench['timing_s'].values())*n/20*1.55+6)+30
    caps=read('configs/plan.json')['stage_caps']
    used=gpu_used()
    sizes=[n for n in (300,500) if cost(n)<min(caps['formal']-30,LIMIT-used-30)]
    if not sizes:
        raise RuntimeError(f'Budget insufficient for 300 × {num}, projected {cost(300):.1f}s; used {used:.1f}s')
    n=max(sizes)
    found=set()
    for stage in ('develop','layer'):
        p=H/f'manifests/{stage}_jobs.json'
        if p.exists():
            found.update(r['sampling_seed'] for f in {j['requests'] for j in read(p).values()} for r in read(f))
    for sd in SEEDS:
        panel=f'formal_{sd}'
        rr=roster(n,sd,'formal')
        assert not (found&{x['sampling_seed'] for x in rr})
        found.update(x['sampling_seed'] for x in rr)
        f=tape(panel,rr)
        for label,q in select['choices'].items():
            add(panel,label,spec(sd, q['arm'],q['step'],q['coeff'][0],q['coeff'][1]),
                f,('C0','C2'),q['temperature'])
    write('metrics/confirmation_budget.json',dict(requests_per_arm_decoder=n,arms=num,
        estimated_gpu_s=cost(n),used_before_s=used,max_gpu_s=LIMIT,stage_cap_s=caps['formal']))
    text=f"""# P64 正式统计预注册

封存后执行独立 Sampling RNG 的 C0、C2，每臂每 Seed 各 {n} 条。三个来源共享固定公开区间标签的同一材料数据划分，但本轮已用于融合开发。独立的是生成请求。冻结基线为一个模型。区分 C0 和 C2。结构类使用固定请求顺序、双向 StructuralMatcher 和原 1903 个参考结构。联合产出要求同一合理且库外的结构类至少出现一个属性窗口命中的合格成员，最多计一次。无代理或重构失败计未命中，保留在全部请求分母。目标 −1.0 eV/atom，窗口 ±0.35。

C2 主假设为 A5 对 A0 的联合产出至少 +3 pp，同时合理率与库外唯一率均不低于 −2 pp，等样本几何比至少 0.95，共同可评请求 MAE 至多 +0.05。代理区分门若失败只报告代理端点，逆向生成路线为评价证据不足。独立次要结构假设要求库外唯一产出至少 +3 pp、代理有效命中非劣效 −2 pp、合理率与几何护栏，使用相同的 C2 请求。两路线 Bonferroni，双侧 97.5% 族区间下界需大于 0。无放回等规模敏感性和条件请求组原分位区间同时展示。三训练来源的平均差和 t(2) 描述性区间单列。

部署还要求 A5 超过 A3 提前停止和 A4 冻结温度，比较相同路线的主要端点，并报告 A1/A2 全部对照。若 A6 经开发放行，相对 A5/A3/A4/A7 的同主终点各 +2 pp 为独立机制门，四对照 Bonferroni，原区间和估计另列。正式分析用 4000 次配对请求组重抽的居中区间，样本量不足时列为未确认。几何用等规模两两相似距离，上述护栏为点估计，与 95% 区间并列。不做中期结果筛选。

资源预测 {cost(n):.1f} GPU 秒，已有 {used:.1f} GPU 秒，硬上限 {LIMIT} GPU 秒。源模型、融合系数、温度和所有请求身份经独立 SHA 清单封存。
"""
    (H/'reports/P64_preregistered_analysis.md').write_text(text)
    save()


if __name__=='__main__':
    {'develop':development,'layer':layer,'formal':confirmation}[sys.argv[1]]()
