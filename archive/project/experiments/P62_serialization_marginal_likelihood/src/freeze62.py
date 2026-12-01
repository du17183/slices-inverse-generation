"""Select resource support and seal scientific decision rules before training."""
from pathlib import Path

import numpy as np

from common62 import ARMS,H,SEED,TARGET,read,write,sha,sid
from train62 import BATCH,schedule


def main():
    benchmarks=[read(f'metrics/benchmark_gpu{i}.json') for i in (0,5)]
    steps={k:v['s_mean'] for b in benchmarks for k,v in b['arm_results'].items()}
    assert set(steps)==set(ARMS)
    data=read('manifests/data_lock.json')
    tau=benchmarks[1]['diagnostic']['tau']
    choices=[n for n in (500,1000,1500,2000) if n*sum(steps.values())*1.6+3300<=14400]
    assert choices, 'INCONCLUSIVE: budget does not permit 500 matched updates and formal generation'
    n=max(choices)
    shared_time=.8*n*min(steps.values())
    tape=schedule(data['counts']['train'],n)
    assert tape.shape==(n,BATCH)
    np.save(H/'manifests/schedule.npy',tape,allow_pickle=False)
    per=500
    val=read('equivalent_views/val.json')
    val=sorted(val,key=lambda r:sid('request conditions',r['group']))[:per//4]
    assert len(val)==per//4
    tasks=[]
    for g in val:
        for unused in range(4):
            i=len(tasks)
            tasks.append(dict(candidate_id=i,request_id=f'P62-{i:04d}',crystal_group=g['group'],
                 target_system=g['system'].lower(),condition={'formation_energy_per_atom':TARGET},block=i//20,
                 sampling_seed=sid('nov26 sampling',i//20)%(2**32)))
    write('manifests/requests.json',tasks)
    assert len({r['sampling_seed'] for r in tasks})==per//20
    assert len({r['crystal_group'] for r in tasks})==per//4
    assets=['manifests/data_lock.json','manifests/schedule.npy','manifests/requests.json',
        'equivalent_views/train.json','equivalent_views/val.json',
        'src/train62.py','src/loss62.py','src/serialize62.py']
    plan=dict(updates=n,graphs_per_step=BATCH,sequence_slots=2*BATCH,seed=SEED,gen_count=per,
          gen_batch=20,target=TARGET,attribute_halfwidth=.35,tau=tau,benchmark_steps_s=steps,
          equal_active_s=shared_time,minimum_unique_gain_pp=3,reasonable_worst_pp=-2,geometry_ratio=.90,
          attr_mae_worst=.05,bootstrap_count=4000,bootstrap_seed=sid('confirmatory bootstrap'),
          maximum_gpu_s=14400,estimated_gpu_s=n*sum(steps.values())*1.6+3300,cpu_workers=20,
          cpu_task_timeout_s=90,hashes={f:sha(H/f) for f in assets}, K=2)
    write('configs/formal_lock.json',plan)
    prereg=f"""# P62 预注册合同

训练 Seed {SEED}，同一已验证的 P17 M1 起点，全部保持原 MatterGPT 51,370,496 参数。六臂各 {n} 更新，16 晶体组 × 2 槽。B1 与 A1 共用，B0 与 A0 共用。固定 BF16 autocast/FP32 参数和相同 AdamW 等设置。P46 等预算训练量优先，GPU 上限为 4 GPU·h。目标 {TARGET} eV/atom。每臂 C0 和 C2 分别 {per} 条，组内 4 条，单训练种子。K2/W3/起点为配置与曝光可能不同的外部参考，统一请求和评估，单列。输出不用于改排序、温度或端点。

TLS 的强简单比较从 A1、A2 用最终权重在共同验证视图上的**原始序列 H1 NLL**最小者决定，同值选 A1，先写身份后启动生成。A3 要比该基线的 C2 训练集外合理唯一率高 ≥3 pp，95% 配对区间下界 >0，并报告其对 A0、A1、A2 的全部差。EML 主比较为 B2 对 A1、B3 对 A1，B3 对 B2 为温度次要比较。B3 的温度 {tau} 由同一初始化在开发集完整序列差的中位数固定，公式在 benchmark 收据。A0/A2/A3 对每组复访同一字符串匹配计算。B1/B2/B3 使用逐位相同的两视图和装批顺序，长度归一化只在边缘化之后执行。不同优化损失值无需相互排名。

试验性放行同时要求合理率差 ≥−2 pp、主要几何距离至少对照 .90、共同可评价请求的形成能代理 MAE 差 ≤+0.05 eV/atom，并报告 C0 退化、所有请求有效命中、训练匹配率、独立角度和同组成几何。C0 退化会限制结论至 C2 部署。训练匹配增加超过 3 pp 是 EML 护栏。B3 相对 B2 只有生成主终点也达到 ≥3 pp 且配对区间下界 >0 才有独立收益。没有统计显著的正收益、只有 NLL/局部性增加、或主要护栏失败时不放行。工程/预算故障导致有效训练或评估不足时判 INCONCLUSIVE。

统计为 4,000 次请求组配对重抽。每次对采样到的结构类重新去重并重算新颖、质量和覆盖，几何只在相同数量结构上对比。报告主差的 95% percentile，并增加三主比较族的双侧 Bonferroni 98.333% 区间，放行也要求族校正下界 >0。按请求的比例保留对应分母，重复组不会重复计数结构，但保留其相应抽样权重。区间属于固定权重的请求级，保留去重非线性限制。

正式同曝光的主要权重为末步。共同活跃时间预先按最快 benchmark × 总更新 × .8 固定为 {shared_time:.6f}s。每个臂保存第一次跨越的快照，报告同步步时间、实耗和偏差。若差超过 5% 就不将其解释为严格同时间。GPU 共享环境不能从不同物理卡的耗时归因算法加速。预注册的生成终点仍为同曝光末步。CPU 以独立可被回收的 worker 执行原生 P14 后端，保持原 90 秒规则，并以外部 90 秒包住整个结构请求。队列与失败均逐条持久化。没有新 DFT。
"""
    file=H/'reports/P62_preregistered_analysis.md'
    with file.open('x') as out:
        out.write(prereg)
    paths=['configs/formal_lock.json','reports/P62_preregistered_analysis.md','configs/user_protocol.md',
           'metrics/benchmark_gpu0.json','metrics/benchmark_gpu5.json','manifests/data_lock.json']
    (H/'configs/frozen.sha256').write_text(''.join(f'{sha(H/p)}  {p}\n' for p in paths))
    print('updates',n,'tau',tau,'clock',shared_time,'cost projection',plan['estimated_gpu_s'],flush=True)


if __name__=='__main__':
    main()
