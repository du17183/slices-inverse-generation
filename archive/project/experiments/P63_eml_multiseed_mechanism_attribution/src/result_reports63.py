"""Turn sealed P63 model, request, gradient and resource evidence into reports."""
import csv
import json
from collections import Counter
from itertools import product
from statistics import mean
from pathlib import Path

from aggregate63 import COMPARISONS, GROUPS, dynamics, matched_training, panel_summary
from entry_reports63 import report
from p63 import H, ARMS, MILESTONES, TRAIN_SEEDS, ckpt, read, write


def val(x,d=2):
    return '—' if x is None else f'{x:.{d}f}'


def band(x,d=2):
    return '—' if x is None else f'[{val(x[0],d)}, {val(x[1],d)}]'


def pct(n,d):
    return f'{n}/{d} ({100*n/d:.1f}%)' if d else '—'


def md_table(columns, rows):
    return ('| '+' | '.join(columns)+' |\n|'+ '|'.join(['---']*len(columns))+'|\n'
            +'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows))


def budget():
    lease=[]
    for f in sorted((H/'metrics').glob('*_lease.tsv')):
        rr=list(csv.DictReader(f.open(),delimiter='\t'))
        assert len(rr)==1
        r=rr[0]
        r['held_s']=float(r['end_epoch'])-float(r['start_epoch'])
        r['evidence']=str(f.relative_to(H))
        lease.append(r)
    total=sum(r['held_s'] for r in lease)
    out=dict(leases=lease,total_gpu_s=total,total_gpu_h=total/3600)
    assert 0<total<=14400 and len(lease)==5 and all(r['exit']=='0' for r in lease)
    write('metrics/gpu_ledger.json',out)
    return out


def contrast_table(contrasts, refs, decoder):
    lines=[]
    for a in refs:
        q=contrasts[f'A5-{a}:{decoder}']
        lines.append([a,' / '.join(val(x) for x in q['seed_pp']),val(q['avg_pp']),val(q['sd_pp']),
              band(q['raw95']),band(q['centered95']),band(q['corrected']),band(q['seed_t95'])])
    return md_table(['对照','101 / 102 / 103 差 pp','均值 pp','SD pp','条件95%原','条件95%居中',
                     '族校正原区间','训练 Seed t(2) 95%'],lines)


def main():
    panels,contrasts,decisions,flat=panel_summary()
    dyn,grad=dynamics()
    trained=matched_training()
    used=budget()
    plan=read('configs/plan.json')
    rounds=(0,500,1000,1500,2000)
    train_rows=[]
    for k,r in trained.items():
        a=r['counts']
        valid=r['validation'][2000]
        train_rows.append([k,r['physical'],r['params'],int(a['groups']),int(a['tokens']),int(a['aux_tokens']),
             val(a['step_s']),val(a['forward_s']),val(a['backward_s']),val(a['optimizer_s']),val(r['wall_s']),val(r['peak_allocated']/2**30),
             val(valid['original']['nll'],4),val(valid['alt']['nll'],4)])
    report('training_results',"""# 三 Seed 训练结果

"""+md_table(['Seed/臂','物理卡','参数','晶体曝光','主 token','辅 token','活跃秒','前向秒','反向秒','优化器秒','持任务秒',
               '分配峰 GiB','末步原序 NLL/token','末步替代 NLL/token'],train_rows)+"""

同 Seed 六臂按 tape 逐步对齐晶体组、有效 token、填充后 token 和已前向视图数。A3/A4 两视图前向，梯度只走一条，计算量不简单减半。A6 保持主目标曝光并单列辅助标签。逐步损失和各视图 NLL 见日志，验证准确率、EOS、长程引用等逐快照保留。[训练表](../metrics/training_comparison.json) · [逐步日志](../logs/)。
""")

    formal=[r for r in flat if r['panel'].isdigit()]
    table=[]
    for r in formal:
        n=r['n']
        table.append([r['seed'],r['arm'],r['decoder'],pct(r['syntax'],n),pct(r['parsed'],n),pct(r['cif'],n),
            pct(r['reasonable'],n),pct(r['unique'],n),pct(r['novel'],n),pct(r['matched_requests'],n),
            val(r['proxy_mae'],4),pct(r['proxy_count'],n),pct(r['hit'],n),pct(r['hit'],r['proxy_count']),
            val(r['e2e_wall_s']),val(r['generation_tokens_per_s'],1)])
    report('per_seed_generation_results',"""# 每 Seed 端到端结果

比例以所有请求为分母，最后的代理命中条件比例以可评代理的合理结构为分母。端到端墙钟记录并行队列从首批采样开始至本臂末请求重构完成。所有臂仍有独立匹配 CPU 时间和观察到的吞吐。

"""+md_table(['Seed','臂','解码','语法','解析','CIF','合理','合理唯一','库外合理唯一','与训练匹配','代理 MAE','代理覆盖',
                 '全请求命中','条件命中','并行墙钟 s','tokens/s'],table)+"""

样本、重构失败和匹配结果逐条保留。汇总表另列两种命中分母、匹配 CPU 秒、不可认证结构及结构指纹。[CSV](P63_experiment_summary.csv) · [逐请求目录](../runs/)。
""")
    overview=[]
    for d,a in product(('C0','C2'),ARMS):
        f=[r for r in formal if r['decoder']==d and r['arm']==a]
        overview.append([d,a,*[pct(r['novel'],r['n']) for r in f],val(mean([100*r['novel']/r['n'] for r in f])),
            val(mean([100*r['reasonable']/r['n'] for r in f])),val(mean([100*r['unique']/r['n'] for r in f])),
            val(mean([100*r['matched_requests']/r['n'] for r in f]))])
    report('multiseed_summary',"""# 三 Seed 汇总

"""+md_table(['解码','臂','101 库外合理唯一','102','103','均值 %','合理 %','合理唯一 %','匹配训练集 %'],overview)+
        '\n\n## C2 差值\n\n'+contrast_table(contrasts,COMPARISONS,'C2')+
        '\n\n## C0 差值\n\n'+contrast_table(contrasts,COMPARISONS,'C0')+
        '\n\n请求 bootstrap 以固定训练模型为条件。训练 Seed t 区间只有两个自由度，证据尺度另列。区间均为百分点。[逐比较 JSON](../metrics/multiseed.json)。\n')

    probs=[]
    for k,v in dyn.items():
        probs.append([k,v['n'],val(v['gap']['mean']),val(v['gap']['median']),
            ', '.join(val(x) for x in v['gap']['q']),val(100*v['original']),val(100*v['alt']),val(100*v['tie']),
            val(v['entropy'],5),val(v['eff_views'],5),*[val(100*v[k]) for k in ('winner_gt_090','winner_gt_099','winner_gt_0999','ess_le_1_01','switch_vs_start')]])
    report('view_probability_dynamics',"""# 视图概率动态

差值是替代 NLL 减原序 NLL。NLL 为完整序列。Train-probe 使用预先固定的 128 组，验证为 238 组。以精确同值时选首视图定义胜者，比较同一晶体相对于初始排序的方向变化。

"""+md_table(['Seed/步/面板','n','差均值','差中位','差 q05,25,75,95','原序胜 %','替代胜 %','同值 %','熵',
    'ESS','w>.90 %','w>.99 %','w>.999 %','ESS≤1.01 %','胜者翻转 %'],probs)+"""

熵和 ESS 衡量同一晶体内部两条等价序列的软权重，晶体级多样性另行测量。[逐步证据](../metrics/view_dynamics.json)。
""")
    grade=[]
    for step,comparisons in grad.items():
        for a,ls in comparisons.items():
            for name,q in ls.items():
                grade.append([step,a,name,val(q['eml_norm'],7),val(q['other_norm'],7),val(q['cosine'],8),val(q['relative_l2'],8)])
    report('gradient_attribution',"""# 同参数、同上下文梯度归因

在各 Seed 的 A5 权重上，使用预先锁定的 8 个训练晶体和双视图。同一计算图分别求 EML、动态 Hard-Min、Fixed-Best 和均值 MLE 梯度。下面分总梯度、双流层、embedding 和 LM head。这里比较目标梯度，未开展同 AdamW 动量的反事实单步更新。

"""+md_table(['Seed/步','对照','层或子系统','EML范数','对照范数','余弦','相对 L2'],grade)+"""

完整训练轨迹的梯度差未逐步向量化记录。小批机制探针和训练视图权重分开解释。[张量归因聚合](../metrics/gradient_dynamics.json)。
""")
    sizes={p:panels[p]['arms'] for p in panels}
    min_cos=min(x['A3']['all']['cosine'] for x in grad.values())
    max_l2=max(x['A3']['all']['relative_l2'] for x in grad.values())
    e0=[dyn[f'{s}:0:validation'] for s in TRAIN_SEEDS]
    e1=[dyn[f'{s}:2000:validation'] for s in TRAIN_SEEDS]
    report('hard_selection_equivalence',f"""# EML 与硬/固定选择

初始验证替代视图获胜率为 {', '.join(val(100*r['alt'])+'%' for r in e0)}。末步为 {', '.join(val(100*r['alt'])+'%' for r in e1)}。末步和初始胜者不同的比例为 {', '.join(val(100*r['switch_vs_start'])+'%' for r in e1)}。按 Seed 分别报告。各 Seed A5 梯度归因的 6 个 Probe 中，Hard-Min 总梯度余弦最小 {min_cos:.9f}，最大相对 L2 为 {max_l2:.9f}。

有限视图的完全字符串 NLL 差越大，次优视图权重越接近零。哪条视图获胜与权重是否饱和是两个可独立检验的问题。即使软硬更新在探针上接近，也需要配对生成结果和预设实际幅度才可解释机制结果。

"""+contrast_table(contrasts,('A3','A4','A1'),'C2')+"""

同曝光 Fixed-Best 与高效单视图成本另行报告。宽区间不能确认机制等价。[梯度](P63_gradient_attribution.md) · [视图](P63_view_probability_dynamics.md)。
""")

    diags=[]
    for r in flat:
        if not r['panel'].startswith('diagnostic'):
            continue
        diags.append([r['step'],r['arm'],pct(r['reasonable'],r['n']),pct(r['unique'],r['n']),
            pct(r['novel'],r['n']),pct(r['matched_requests'],r['n']),val(r['geometry_pair'],4),val(r['proxy_mae'],4),
            pct(r['hit'],r['n']),val(r['entropy'],4),val(r['eos_50'],0),val(r['kl_frozen_to_current'],6)])
    report('finetuning_distribution_shift',"""# 训练过程中的生成分布

独立 100 条 C2 开发请求，Seed 101。所有臂共享零步 H1 解码。后续四个快照各生成同一组请求，正式请求完全分开。

"""+md_table(['步','臂','合理','合理唯一','库外合理唯一','训练匹配','几何距离','代理MAE','全请求命中','输出路径熵','EOS中位',
               '固定上下文 KL'],diags)+"""

路径熵是实际生成前缀上、受约束与温度处理前的 raw logits 熵，只统计到 EOS。KL 为同 24 个冻结验证组、相同 teacher-forced token 位置上的 KL(起点‖当前)，两个量分开比较。辅助头不用于解码。开发集合只有一个训练 Seed，生成差异和回放速度不作确认性推断。[逐快照数据](../runs/)。
""")

    for name,a,title in [('frozen_baseline_comparison','A0','冻结 P17 M1'),
                        ('k2_baseline_comparison','A6','同起点同曝光的 P46 K2')]:
        text='\n\n'.join(f'## {d}\n\n'+contrast_table(contrasts,[a],d) for d in ('C0','C2'))
        report(name,f"""# EML 对 {title}

{text}

A0 与六个训练臂的主干共同起点一致。A6 使用原始序列重复两次，额外辅助头只作训练监督。历史 P46 和 P62 外部模型作为历史参照。部署结论同时检查合理率、等样本几何和形成能代理。[曝光账本](P63_training_results.md) · [部署判定](P63_deployment_decision.md)。
""")
    divers=[]
    for sd,d,a in product(TRAIN_SEEDS,('C0','C2'),COMPARISONS):
        s=panels[str(sd)]
        key=f'A5-{a}:{d}'
        g=s['geometry'][key]
        l=g.get('left',{})
        r=g.get('right',{})
        divers.append([sd,d,a,g['n'],val(l.get('pair'),4),val(r.get('pair'),4),band(g.get('pair_ci'),4),
            val(l.get('nearest'),4),val(r.get('nearest'),4),val(l.get('angle'),4),val(r.get('angle'),4),
            val(l.get('clusters'),2),val(r.get('clusters'),2),len(s['same_composition_geometry'][key])])
    report('diversity_novelty_analysis',"""# 等规模几何与新颖性

"""+md_table(['Seed','解码','对照','每臂几何样本','EML两两','对照两两','差值CI','EML最近邻','对照最近邻',
                 'EML角','对照角','EML簇','对照簇','同组成分层数'],divers)+"""

指纹沿用 P62，同时看几何距离、训练记忆和未认证新颖性。同组成组逐 Seed 提供样本数及距离。组成、周期图轨道数、序列化局部性、EOS、重复与长距离引用可以在逐请求内联证据中核对。训练集外指相对于已审计的 1903 个训练结构。完全未知的预训练结构不在声明内。[每 Seed 原表](../runs/) · [CSV](P63_experiment_summary.csv)。
""")

    attrs=[]
    for sd,d,a in product(TRAIN_SEEDS,('C0','C2'),COMPARISONS):
        s=panels[str(sd)]
        q=s['comparisons'][f'A5-{a}:{d}']
        y=s['arms'][f'A5:{d}']; z=s['arms'][f'{a}:{d}']
        attrs.append([sd,d,a,pct(y['property_n'],y['n']),pct(z['property_n'],z['n']),val(y['prop_mae'],4),val(z['prop_mae'],4),
            q['proxy_common_n'],val(q['proxy_delta'],4),band(q['ci_proxy'],4),
            pct(y['hits'],y['n']),pct(z['hits'],z['n']),pct(y['hits'],y['property_n']),pct(z['hits'],z['property_n'])])
    report('property_control',"""# 形成能代理与目标覆盖

目标为 −1.0 eV/atom，绝对误差不超过 0.35 eV/atom 记命中。沿用 P0/P62 代理口径。配对单位为同一条件和采样请求生成的结果，两个不同方法可能给出不同晶体。仅共同可评请求估算配对 MAE 差。失败请求保留在全请求命中分母。属性为代理估计。

"""+md_table(['Seed','解码','对照','EML覆盖','对照覆盖','EML MAE','对照MAE','共同n','共同差',
                    '差95%','EML全命中','对照全命中','EML条件命中','对照条件命中'],attrs)+
          '\n\n[数据](../runs/) · [CSV](P63_experiment_summary.csv)。\n')

    costs=[]
    for r in used['leases']:
        costs.append([r['phase'],r['card'],r['uuid'],val(r['held_s']),val(r['held_s']/3600,5),r['exit']])
    equal=[]
    for k,r in trained.items():
        equal.append([k,r['physical'],r['equal_step'],val(r['equal_actual_s'],4),val(r['equal_deviation_pct'],3),
             *[pct(panels[f"equal_{k.split(':')[0]}"]['arms'][f"{k.split(':')[1]}:{d}"]['novel'],100) for d in ('C0','C2')]])
    times=[]
    for d,a in product(('C0','C2'),ARMS):
        use=[r for r in formal if r['decoder']==d and r['arm']==a]
        times.append([d,a,val(mean([r['generation_tokens_per_s'] for r in use]),1),val(mean([r['mean_token_length'] for r in use])),
            val(mean([r['reconstruction_service_s'] for r in use])),val(mean([r['matcher_cpu_s'] for r in use])),
            val(mean([60*r['unique']/r['e2e_playback_plus_matching_s'] for r in use])),
            val(mean([60*r['novel']/r['e2e_playback_plus_matching_s'] for r in use]))])
    speed=read('metrics/benchmark.json')['pilot']
    report('equal_compute_analysis',f"""# 等计算与计时

本阶段总持卡 {used['total_gpu_h']:.6f} GPU·h，全部按物理设备 UUID 分账。GPU 与其他进程共享。CPU 匹配和重构时间明列。

"""+md_table(['阶段','卡','UUID','秒','GPU·h','退出'],costs)+f"""

共同训练活跃时间 {plan['equal_active_s']:.3f} 秒。比较首次越过时的快照，独立小面板 C0/C2 各 100。冻结模型作为零训练成本参考。不同物理卡和共享负载本身可能使等时间点的曝光不同。

"""+md_table(['Seed/臂','卡','步','达到秒','相差 %','C0库外','C2库外'],equal)+f"""

Fixed-Best 两视图匹配实测 {speed['A4']['mean_step_s']:.5f} s/步，高效固定单视图 {speed['A4efficient']['mean_step_s']:.5f} s/步，预选另计 {read('metrics/benchmark.json')['train_fixed_forward_s']:.2f} 秒。高效版只做 24 步冒烟，估计单步节省 {100*(1-speed['A4efficient']['mean_step_s']/speed['A4']['mean_step_s']):.1f}%。

正式生成吞吐均值。后一列用观察到的并行墙钟加算法匹配 CPU 用时估算，受混合队列与其他负载影响。

"""+md_table(['解码','臂','token/s','平均生成长','重构服务秒/500','匹配CPU秒/500','合理唯一/min','库外合理唯一/min'],times)+"""

[总租约账本](../metrics/gpu_ledger.json) · [等活跃时间结果](../runs/) · [全部输出表](P63_experiment_summary.csv)。
""")

    for name,category in [('replication_decision','Replication'),('mechanism_decision','Mechanism'),('deployment_decision','Deployment')]:
        info=decisions[category]
        subtitle=md_table(['对照','判定','门槛 pp','均值通过','方向通过','区间通过','护栏通过'],
            [[c,r['status'],r['margin'],r['mean_ok'],r['seed_direction_ok'],r['interval_ok'],r['quality_ok']]
                for c,r in info['checks'].items()])
        gates=[]
        for a in GROUPS[category]:
            r=contrasts[f'A5-{a}:C2']
            gates.append([a,val(r['reasonable_diff_pp']),val(r['geometry_ratio'],4),val(r['proxy_delta'],5)])
        report(name,f'# {category} · {info["status"]}\n\n'+subtitle+'\n\n'+contrast_table(contrasts,GROUPS[category],'C2')+
            '\n\n'+md_table(['对照','合理率差 pp','等规模几何比','共同代理 MAE 差'],gates)+
            '\n\n结果依照训练前封存门槛。FAIL 指预设门无法满足且有反证或护栏破坏，INCONCLUSIVE 指本轮无法确认。未显著差异不构成等价证据。\n')
    return panels,contrasts,decisions,dyn,grad,formal,used,trained


if __name__=='__main__':
    main()
