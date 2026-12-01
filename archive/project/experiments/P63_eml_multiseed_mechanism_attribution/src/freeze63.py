"""Freeze the fixed designs before training, and derive the SHA-locked checkpoint jobs."""
import csv
import os
from pathlib import Path
import sys

import numpy as np

from p63 import ARMS,BATCH,CPU_WORKERS,GEN_BATCH,H,MILESTONES,P62,TARGET,TIMEOUT,TRAIN_SEEDS,ckpt,read,seed,sha,write
from data45 import START,START_SHA
from generate63 import roster
from train63 import data,schedule


def seal(path, files):
    with (H/path).open('x') as f:
        for x in files:
            f.write(f'{sha(x)}  {x}\n')


def freeze():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert not (H/'configs/formal.sha256').exists()
    b=read('metrics/benchmark.json')
    early=read('metrics/p62_reaudit.json')
    exp=b['pilot']
    mean={a:exp[a]['mean_step_s'] for a in ARMS[1:]}
    ledger=list(csv.DictReader((H/'metrics/benchmark_gpu0_lease.tsv').open(),delimiter='\t'))
    assert len(ledger)==1 and ledger[0]['exit']=='0'
    used=float(ledger[0]['end_epoch'])-float(ledger[0]['start_epoch'])
    train_est=3*2000*sum(mean.values())*1.45 + 1320
    def estimate(n):
        t=b['generation_20']
        return 1.35*(((3*7*n+3*7*100)/20)*sum(t.values())+21*5*t['C2'])+540
    affordable=[n for n in (300,500) if used+train_est+estimate(n)+80<14400 and estimate(n)<5000 and train_est<8700]
    if not affordable:
        raise RuntimeError(f'INCONCLUSIVE: estimated train {train_est:.1f}s, gen300 {estimate(300):.1f}s, used {used:.1f}s')
    n=max(affordable)
    train,val=data()
    files=[H/'manifests/input_lock.json',H/'manifests/fixed_best_train.json',
           H/'metrics/validation_init.json',*(H/'src'/x for x in ('p63.py','loss63.py','train63.py')),
           *(P62/'equivalent_views'/f'{x}.json' for x in ('train','val','test'))]
    tapes={}
    for sd in TRAIN_SEEDS:
        f=H/f'manifests/steps_{sd}.npy'
        assert not f.exists()
        np.save(f,schedule(len(train),2000,sd),allow_pickle=False)
        files.append(f)
        for panel,count in [('formal',n),('equal',100)]+([('diagnostic',100)] if sd==101 else []):
            r=H/f'manifests/requests_{panel}_{sd}.json'
            write(r,roster(val,count,sd,panel))
            files.append(r)
            tapes[f'{panel}:{sd}']=str(r)
    u=[r['sampling_seed'] for f in tapes.values() for r in read(f)[::GEN_BATCH]]
    old=[r['sampling_seed'] for r in read(P62/'manifests/requests.json')[::GEN_BATCH]]
    assert len(set(u))==len(u) and not set(u)&set(old)
    g=np.random.default_rng(seed('gradient groups')).choice(len(train),128,replace=False).tolist()
    plan=dict(seeds=TRAIN_SEEDS,updates=2000,gen_count=n,gen_batch=GEN_BATCH,
        tape_paths=tapes,attribute_halfwidth=.35,benchmark_steps_s=mean,benchmark_fixed_efficient_s=exp['A4efficient']['mean_step_s'],
        equal_active_s=.8*2000*min(mean.values()),target=TARGET,gradient_groups=g,groups_per_step=BATCH,
        bootstrap_count=4000,bootstrap_seed=seed('bootstrap'),minimum_unique_gain_pp=3,
        mechanism_gain_pp=2,reasonable_worst_pp=-2,geometry_ratio=.9,attr_mae_worst=.05,
        estimated_train_gpu_s=train_est,estimated_gen_gpu_s=estimate(n),benchmark_gpu_s=used,
        maximum_gpu_s=14400,cpu_workers=CPU_WORKERS,cpu_task_timeout_s=TIMEOUT,
        hashes={str(f):sha(f) for f in files})
    write('configs/plan.json',plan)
    report=H/'reports/P63_preregistered_analysis.md'
    with report.open('x') as f:
        f.write(f"""# P63 预注册分析合同

固定训练 Seed 101、102、103，每个 A1–A6 训练 2000 步。P62 认证组和 P17 M1 起点按 SHA 锁定。每步 16 晶体组、32 次序列访问。A1/A6 重复原始序列，A2–A5 共用两视图与逐步顺序。A4 固定索引只用冻结模型与训练集，完全同值传原序。A3 动态选择，完全同值传原序。A5 为有限均匀视图且 τ=1 的 P62 B2。AdamW 保持 P62 配置，A6 使用 P46 默认 K2 权重与监督定义，逐步报告额外标签和实测成本。

正式为 {n} 请求/训练 Seed/臂/解码器，组内 4 条，用冻结验证分层数据中的条件和独立 P63 RNG。C0、C2 分开。合格定义与 P62 相同，Novel 对同一 1903 结构参考库。每个臂独立按固定顺序建立结构类。失败留在全部请求的分母。确认分析以前不看正式样本。

主终点 C2 训练集外合理唯一率。常规区间为四请求组内配对 bootstrap 4000 次。每次重算出现过的等价类并保持固定请求分母。报告 percentile 原区间及均值居中的区间，注明固定样本下非线性去重导致有放回漏类。追加组不放回敏感性。合并为三个 Seed 等权均值，条件于训练权重的 bootstrap 共用各臂组权重，跨 Seed 独立抽组。另列 Seed 差值、SD、t(2) 描述性 95% CI，组区间不能代替跨 Seed 推断。

- 复现 A5−A2。均值至少 3 pp，每 Seed 正向，未居中和居中条件 95% CI 下界均大于零，全部主要护栏通过。
- 机制 A5−A3、A4、A1。每个比较均值至少 2 pp，每 Seed 正向，三比较族 Bonferroni 双侧 98.333% 条件区间下界大于零，同时报告原区间与居中区间。宽区间标 INCONCLUSIVE，无显著不得解释为等价。
- 部署 A5−A0、A6。每个比较均值大于零且 Seed 不反转，二比较族 Bonferroni 双侧 97.5% 条件区间下界大于零。报告等训练时间及端到端吞吐，CI 不支持时列 INCONCLUSIVE。
- 各门的 C2 平均合理率差至少 −2 pp，等样本 pooled 距离比至少 0.90，配对共同可评估代理 MAE 差至多 +0.05 eV/atom。无属性、几何证据时无法通过。C0 单列同口径，若其退化须限定到 C2。

诊断 Seed 101，固定独立 100 请求，步 0/500/1000/1500/2000，A1、A2、A3、A5、A6，零步采样用同一 H1 权重和同一 tape。额外采集固定 teacher-forced 上下文中相对起点的 KL，以及固定生成路径上的未掩码 token 熵，二者分列。等活跃比较第一次越过 {plan['equal_active_s']:.6f} 秒，不比较不同训练种子或不同共享负载下的硬件绝对效率。等活跃小面板每臂每种解码 100 条，独立于确认面板，未命中时不给同时间结论。

提前预测 GPU 成本为 {train_est:.1f} 秒训练和 {estimate(n):.1f} 秒生成/诊断，另计实际 benchmark {used:.1f} 秒。持卡全程包括装载和诊断，双卡相加最大 14400 秒。CPU 使用 {CPU_WORKERS} 个独立 Worker，每请求 {TIMEOUT:g}s 外层超时回收。无新数据、无 DFT、无 TLS 训练、无 P64 训练。
""")
    seal('configs/formal.sha256',[H/'configs/plan.json',report,H/'configs/user_protocol.md',
        H/'metrics/benchmark.json',H/'metrics/p62_reaudit.json',*files,
        H/'src/freeze63.py',H/'src/queue63.py',H/'src/generate63.py',H/'configs/launch63.sh'])
    print(f'FROZEN n={n} train estimate {train_est:.1f}s generation {estimate(n):.1f}s',flush=True)


def generation():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    plan=read('configs/plan.json')
    jobs={}
    def add(panel,sd,arm,state,mode,decoders=('C0','C2'),entropy=False):
        k=f'{panel}:{arm}'
        assert not k in jobs
        state=Path(state)
        r=read(state)
        assert sha(r['path'])==r['sha'],state
        requests=plan['tape_paths'][f'{mode}:{sd}']
        jobs[k]=dict(panel=panel,seed=sd,arm=arm,state=str(state),requests=requests,requests_sha=sha(requests),
                decoders=decoders,entropy=entropy,start=r['step']==0 and arm!='A6')
    for sd in TRAIN_SEEDS:
        init=ckpt(sd,'A1',0)/'state.json'
        add(str(sd),sd,'A0',init,'formal')
        add(f'equal_{sd}',sd,'A0',init,'equal')
        for arm in ARMS[1:]:
            receipt=read(f'metrics/train_{sd}_{arm}.json')
            assert set(MILESTONES)<=set(int(v) for v in receipt['saved'])
            assert receipt['counts']['groups']==2000*BATCH
            assert receipt['equal'] is not None
            add(str(sd),sd,arm,receipt['saved']['2000'],'formal')
            add(f'equal_{sd}',sd,arm,receipt['equal'],'equal')
    add('diagnostic_0000',101,'A0',ckpt(101,'A1',0)/'state.json','diagnostic',('C2',),True)
    for step in (500,1000,1500,2000):
        for arm in ('A1','A2','A3','A5','A6'):
            add(f'diagnostic_{step:04d}',101,arm,ckpt(101,arm,step)/'state.json','diagnostic',('C2',),True)
    # Complete primary tapes first across both workers.
    jobs=dict(sorted(jobs.items(),key=lambda v:(not v[1]['panel'].isdigit(),v[1]['panel'],v[1]['arm'])))
    write('manifests/generation_jobs.json',jobs)
    files=[H/'manifests/generation_jobs.json',*(Path(v['state']) for v in jobs.values())]
    seal('configs/generation.sha256',list(dict.fromkeys(files)))
    print(len(jobs),'jobs frozen',flush=True)


if __name__=='__main__':
    {'freeze':freeze,'generation':generation}[sys.argv[1]]()
