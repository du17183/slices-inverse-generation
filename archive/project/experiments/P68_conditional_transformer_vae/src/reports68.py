"""Produce the preregistered P68 evidence tables and final decision."""
from collections import defaultdict
import gzip
import numpy as np
from p68 import *


def md(file, name, *parts):
    p=H/file
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text('# '+name+'\n\n'+'\n\n'.join(parts)+'\n')


def report(suffix,name,*parts):
    md('reports/P68_'+suffix+'.md',name,*parts)


def fmt(v,k=4):
    return '未核查' if v is None else f'{v:.{k}f}'


def pp(count,n):
    return f'{count}/{n} ({100*count/n:.2f}%)'


def ci95(numbers,k=3):
    return '不可估' if numbers is None else '['+', '.join(fmt(x,k) for x in numbers)+']'


def grid(columns,records):
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
                     +['| '+' | '.join(map(str,row))+' |' for row in records])


def read_release():
    d=read('logs/gpu_release.json')
    return not d['p68_active_apps'] and not d['p68_remaining_processes']


def row_accuracy(a):
    path=H/f'latent_analysis/held_accuracy_{a}.csv'
    if not path.exists():return []
    by=defaultdict(list)
    for z in rows(path):by[z['mode']].append(z)
    return [(a,m,len(b),sum(int(q['tokens']) for q in b),sum(int(q['correct']) for q in b),
            sum(q['exact']=='True' for q in b)) for m,b in by.items()]


def contrasts_text(title,cs):
    return grid(['比较','几何 A3/对照','同条件同组成层/每臂','同层几何差 [95%]','合理差 pp [95%]','严格库外差 pp [95%]'],
        [[key,
          f"{fmt(z['geometry']['left'].get('pair'))}/{fmt(z['geometry']['right'].get('pair'))}",
          f"{z['conditioned']['count']}/{z['conditioned']['n_each']}" if 'conditioned' in z else '—',
          f"{fmt(z['conditioned'].get('delta'))} {ci95(z['conditioned']['ci95'])}" if 'conditioned' in z else '—',
          f"{fmt(z['reasonable']['delta'],2)} {ci95(z['reasonable']['centered95'],2)}",
          f"{fmt(z['strict']['delta'],2)} {ci95(z['strict']['centered95'],2)}"]
          for key,z in cs.items() if title in key])


def main():
    plan=read('manifests/formal_execution.json')
    gpu=read('metrics/gpu_driver_status.json')
    rec=read('metrics/reconstruction_receipt.json')
    dep=read('manifests/runtime_dependencies.json')
    cfg=read('manifests/input_lock.json')
    benchmark=read('metrics/benchmark.json')
    train={a:read(f'metrics/train_{a}.json') for a in TRAIN}
    choices=read('manifests/hardware_budget.json')
    ss=read('metrics/statistics.json')
    ll=read('latent_analysis/validation_summary.json')
    ii=read('latent_analysis/interventions.json')
    c=ss['comparisons']; ab=ii['pairs']
    finals={a:next(r for r in ll if r['arm']==a and r['step']==2000) for a in TRAIN}
    all_={ (r['arm'],r['decoder']):r for r in ss['summary'] }
    episodes=[r for r in ss['summary'] if r['arm'] in ARMS or r['arm']=='W3']
    m=finals['A3']
    matched=ab['A3/repeated']
    aligned=ab['aligned_prior/posterior_draw']
    conditioned=c['A3−A2:C2']['conditioned']
    rr=c['A3−A2:C2']['strict']
    g=c['A3−A0:C2']['geometry']
    stable=all(t['steps']==2000 for t in train.values())
    reasonable=max(all_[(a,'C2')]['reasonable'] for a in ARMS if a!='A3')
    a3=all_[('A3','C2')]
    fives=[a['arm'] for a in episodes if a['decoder']=='C2' and a['reasonable']==reasonable]
    drop=100*(a3['reasonable']-reasonable)/a3['requests']
    kg=conditioned
    geometry_coverage=kg['count']>=5 and kg['n_each']>=20
    gs=(g['left'].get('pair')/g['right']['pair']) if g['left'].get('pair') is not None and g['right'].get('pair') else None
    mot=dict(KL=m['kl_mean']>=.05, active=m['active_count']>=2, logits=m['js']>=.0001,
            changed_crystal=matched['pair_readout']>=20 and matched['e3'].get('DISTINCT',0)/max(matched['pair_readout'],1)>=.10,
            prior_alignment=(aligned['reason_left']-aligned['reason_right'])/aligned['n']>=-.10)
    t18=c['A3−A5:C2']
    ts=t18['conditioned']
    def low(metric):
        val=metric.get('centered95')
        return val[0] if val else None
    def ok(x,test):return x is not None and test(x)
    gates=dict(training=stable,budget=gpu['gpu_h']<=4. and gpu['status']=='PASS',
               complete=rec['complete'] and all(q['complete_input'] for q in ss['summary']),
               mechanism=all(mot.values()),strong_reasonable=drop>=-2.,global_pair=gs is not None and gs>=.95,
               main='INCONCLUSIVE' if not geometry_coverage or kg['ci95'] is None else
                 bool(ok(kg['relative'],lambda x:x>=.05) and ok(low(kg),lambda x:x>0)),
               novel=ok(low(rr),lambda x:x>=-2.),
               frozen_temperature='INCONCLUSIVE' if ts['count']<5 or ts['n_each']<20 else
                   bool(ok(ts.get('delta'),lambda x:x>0) and ok(low(t18['strict']),lambda x:x>=-2.)))
    if not gates['mechanism'] or not gates['strong_reasonable'] or gates['main'] is False or gates['frozen_temperature'] is False:
        decision='STOP'
    elif all(v is True for v in gates.values()):
        decision='GO'
    else:
        decision='CONDITIONAL GO'
    write('metrics/decision.json',dict(decision=decision,gates=gates,mechanism=mot,reasonable_delta_pp=drop,
           strongest_reasonable=fives,geometry_ratio_to_frozen=gs,conditioned_coverage=geometry_coverage,
           novelty_ci=rr,real_property='INCONCLUSIVE'))

    report('condition_variable_audit','条件接口与数据',
      f'共同训练、验证、测试结构数为 1,847／238／238，各组 ID 不相交。原模型的条件 e 来自历史形成能字段，另含七维晶系 one-hot。P17 初始化和官方双流代码本轮各自核对。',
      f"标准化的均值 {cfg['mean']:.8f}、总体标准差 {cfg['sd']:.8f} eV/atom，只用训练集。Decoder 使用原单位以保持加载语义。全部 1,847 个训练条目有数值条件。缺失／非法条件不能进入既有张量合同。",
      grid(['晶系','训练最小','训练最大','计数'],[[k,fmt(v[0]),fmt(v[1]),v[2]] for k,v in cfg['condition_support'].items()]),
      '正式生成 e=−1.0；固定 z 条件扰动在各晶系训练分布的 25/75 分位。P0 是冻结探索性代理，[标签来源审计](../../P65_evaluation_reliability_audit/reports/P65_formation_energy_provenance.md)。')
    report('checkpoint_initialization','Checkpoint 严格初始化',
      grid(['身份','文件','SHA256'],[['训练共用 P17',cfg['init'],cfg['init_sha']]]+[[a,w['path'],w['sha']] for a,w in cfg['weights'].items()]),
      '所有 decoder 逐张量 strict load。A0/A5 历史 Frozen 与共同训练起点的张量不全相等，[运行前更正](../manifests/prelaunch_correction.md)。A4/W3 保留各自 K2 架构身份；在冻结 C0/C2 上用 next-token 解码。',
      '三个训练方法的 Step0 和五个里程碑各自保存模型完整 state dict、SHA256 与验证读数。外部权重只读。')
    report('experiment_matrix','完整实验矩阵',
      grid(['方法','角色','C2','C0','潜变量'],[[a,NAMES[a],len_cell(all_,a,'C2'),len_cell(all_,a,'C0'),
         dict(A2='确定性条件均值',A3='条件先验抽样').get(a,'—')] for a in (*ARMS,'W3')]),
      '32 条冒烟单列。机制和等 active time 面板独立，计数与结果全部保存在 [matrix](../manifests/formal_execution.json) 和 [results CSV](P68_experiment_summary.csv)。')
    report('training_configuration','训练配置与成本合同',
      f"训练 Seed {cfg['seed']}。Batch 16 结构组×2 个相同原序，BF16 autocast、FP32 参数与概率目标，AdamW lr 1e−4、betas .90/.95、矩阵 decay .1、clip 1。三个方法 batch SHA 为 `{cfg['batch_sha']}`。",
      grid(['方法','参数','未执行参数','更新','结构曝光','有效 Token','Active 秒','每批 peak GiB'],
           [[a,t['params'],t['dormant'],t['steps'],t['total']['structures'],t['total']['tokens'],
             fmt(t['total']['active_s'],2),fmt(t['peak_allocated']/2**30,3)] for a,t in train.items()]),
      'Equal updates 与 token exposure 精确匹配。外部基线不具有本轮相同训练曝光；equal active time 另列。')
    held=[]
    for a in TRAIN:
        for _,mode,n,tok,correct,exact in row_accuracy(a):
            held.append([a,mode,n,pp(correct,tok),pp(exact,n)])
    report('training_results','训练结果与教师强制重构',
      grid(['方法','NLL/序列','NLL/Token','ELBO/序列','KL/序列','Active Units','训练持卡 GPU·h'],
          [[a,fmt(q['nll_seq']),fmt(q['nll_per_token']),fmt(q.get('ELBO')),fmt(q.get('kl_mean')),
            q.get('active_count','—'),fmt(sum(i['reserved_s'] for i in gpu['leases'] if i['stage']=='train' and i['arm']==a)/3600)]
            for a,q in finals.items()]),
      grid(['方法','验证 z 路径','n','Token 匹配','整序列精确匹配'],held),
      '教师强制输入来自独立验证折，整序列准确率受序列长度影响。A2/A3 的 posterior 条件重构 NLL 不是边际似然。loss、grad、β 和时钟逐更新保留。')
    rows_z=[[z['step'],fmt(z['nll_seq'],3),fmt(z['ELBO'],3),fmt(z['kl_mean'],5),z['active_count'],fmt(z['js'],7)]
             for z in ll if z['arm']=='A3']
    report('posterior_collapse_analysis','后验坍塌',
      grid(['Step','NLL/序列','ELBO/序列','KL nat/序列','Active Units','Logit JS'],rows_z),
      f"Step2000 的 KL 分位点（min、P10、P25、P50、P75、P90、max）为 {', '.join(fmt(x,5) for x in m['kl_quantiles'])}。预定门为 KL 均值≥0.05、活跃维≥2。本次分别为 {m['kl_mean']:.5f} 和 {m['active_count']}。",
      '这是按预设门定义的后验坍塌。只凭 KL 无法判断 Decoder 对外部 z 扰动是否完全不敏感，因此分别检查 logits、周期图和 E3。')
    report('latent_utilization','潜变量对预测的影响',
      grid(['Token角色','样本位置','固定前缀换 z 的 JS','argmax改变比例'],
           [[k,v['n'],fmt(v['js'],7),fmt(v['argmax_flip'],5)] for k,v in m['js_roles'].items()]),
      f"实际 JS {m['js']:.7f}。活跃统计为 Var[(μq−μp)/σp]，阈值 .01。逐维均值、方差、KL 与 q/p 样本见 [数组](../latent_analysis/validation_summary.json)。组成分组（每组成≥3）内，组间方差比例 {m.get('formula_explained')}。组间比例和换 z 组成变化为描述性证据，不能诊断因果组成过编码。")
    report('prior_posterior_alignment','先验与后验对齐',
      grid(['方法','后验重构 NLL','后验均值 NLL','先验样本 NLL','先验均值 NLL','标准化 MMD²'],
           [[a,fmt(q['nll_seq']),fmt(q.get('qmean_nll_seq')),fmt(q.get('psample_nll_seq')),
             fmt(q.get('pmean_nll_seq')),fmt(q.get('mmd_squared'),7)] for a,q in finals.items()]),
      f"RBF 用聚合标准化协方差的联合中位距离带宽，报告无偏估计 MMD²（可为负）。先验离线同条件诊断为 {aligned['reason_left']}/{aligned['n']} 合理，后验 {aligned['reason_right']}/{aligned['n']}，差的配对区间 {ci95(aligned['reason_delta_ci'])}。低分布距离也可能由坍塌造成。")
    report('prior_sampling_results','实际先验采样',
      f"A3 C2 正式先验请求 {pp(a3['reasonable'],a3['requests'])} 合理，A3 C0 {pp(all_[('A3','C0')]['reasonable'],plan['n_C0'])}。此前向只读取条件 c。后验辅助和荒谬/超时结果均单列。",
      '配对先验/后验参数采用相同随机数；训练后的 q 和 p 虽可生成合理结构，仍按活跃维和 KL 判断是否学得结构相关分布。')
    report('latent_diversity_analysis','同条件下潜变量反事实',
      grid(['左/右条件策略','请求','合理左/右','E3不同/可比较','同组成','E2计数','原生几何差','同组成几何差','仅序列变化且E2相同'],
         [[k,v['n'],f"{v['reason_left']}/{v['reason_right']}",f"{v['e3'].get('DISTINCT',0)}/{v['pair_readout']}",
           v['same_formula'],str(dict(v['e2'])),fmt(v['geom']),fmt(v['geom_same_formula']),v['token_changes_only']]
           for k,v in ab.items()]),
      '主要语义检查为 A3/repeated 固定相同 c、token RNG、采样参数，仅换先验噪声。固定 z 组相同条件的 latent 值一致，沿用原自回归随机流。表内 E2 是周期商图，E3 是三维结构双向匹配。结构差异并不能代替多样性超过强基线的证据。')
    inter=ii['interpolation']
    report('latent_interpolation','四条先验潜空间插值',
      grid(['组','λ','晶系','合理','约分式','与前一 E2','与前一 E3','与前一几何距离'],
           [[x['panel'],x['lambda_'],x['system'],x['reasonable'],x['formula'] or '—',
             x['graph_to_previous'] or '—',x['match_to_previous'] or '—',fmt(x['geometry_to_previous'])] for x in inter]),
      '每组五个位置在同一条件下、固定 token 随机流；插值的端点和各格 z 落盘。不存在连续几何变化的理论保证。')
    co=ab['condition_low/condition_high']
    report('condition_latent_disentanglement','固定潜变量的条件响应',
      f"高低条件 {co['n']} 对，z 距离中位 {co['pair_z_median']:.8f}，同时合理且 E3 可评 {co['pair_readout']}，不同晶体 {co['e3'].get('DISTINCT',0)}，同组成 {co['same_formula']}。",
      f"同时有 P0 的 {co['proxy_pairs']} 对，高减低平均 {fmt(co['proxy_diff'],5)} eV/atom，正方向 {co['proxy_consistent_direction']}/{co['proxy_pairs']}。同方向可来自模板、组成或训练支持，真实形成能仍 INCONCLUSIVE。",
      '固定 c 换 z 的独立证据见 latent diversity 报告。')
    formal_table=grid(['方法','解码','n','严格语法','Parser','C2 replay','CIF重构','合理','合理唯一','严格库外','P0命中'],
      [[NAMES[q['arm']],q['decoder'],q['requests'],*[pp(q[k],q['requests']) for k in
        ('syntax_valid','parse_ok','c2_replay_pass','full_reconstruction','reasonable','unique','strict','hit')]] for q in episodes])
    report('generation_results','C0/C2 端到端指标',
      formal_table,
      f"全部 {rec['finished']}/{rec['total']} 请求。失败均纳入分母。执行状态 {dict(rec['by_status'])}。保存主、外部基准和诊断全部分母，不跨解码混合。",
      contrasts_text(':C2',c),contrasts_text(':C0',c))
    report('novelty_analysis','E2、E3 与严格训练暴露',
      grid(['臂','解码','n','E2已判/类','E2未知','E3唯一','旧库/严格','扩展','Matcher失败'],
           [[q['arm'],q['decoder'],q['requests'],f"{q['graph_known']}/{q['graph_count']}",q['graph_unknown'],q['unique'],
          f"{q['old']}/{q['strict']}",q['expanded'],q['s3_errors']] for q in episodes]),
      '参考 1,903 个可审计监督训练结构，扩展 23,583，正式几何只用合理、可匹配并去重后结构。请求组 bootstrap 为 4,000 次配对重抽，每次重建已缓存的双向 StructureMatcher pair 关系的贪心结构目录，库匹配与结构归并重计。有限参考库不能排除未知历史暴露。')
    report('diversity_analysis','几何、元素及周期图多样性',
      grid(['臂','解码','结构组成数','几何mean pair','最近邻','角度差','簇数'],
           [[q['arm'],q['decoder'],q['formula_count'],*[fmt((q['geometry'] or {}).get(k))
             for k in ('pair','nearest','angle','clusters')]] for q in episodes]),
      contrasts_text(':C2',c),
      f"主对照覆盖 {kg['count']} 层、经等样本数对齐每臂 {kg['n_each']} 个结构，达到预定覆盖的 bootstrap 有 {kg['valid_bootstraps']}/4,000。相对差 {fmt(None if kg.get('relative') is None else 100*kg['relative'],2)}%。对齐每层均匀子抽时，两两距离均值的期望可用全对均值精确积分。整体角度、最近邻与簇数使用等量采样点估计，详细值保存在 [配对 JSON](../metrics/statistics.json)。",
      grid(['目标','晶系','组成','A3/对照原数','每臂对齐数','A3 距离','A2 距离'],
          [[z['target'],z['system'],z['formula'],f"{z['n_left']}/{z['n_right']}",z['n_each'],fmt(z['left']),fmt(z['right'])]
            for z in kg['strata']]))
    report('property_control','冻结 P0 探索性指标',
      grid(['方法','解码','覆盖/所有请求','MAE eV/atom','命中/全部','命中/可评','严格库外联合命中/全部'],
           [[q['arm'],q['decoder'],pp(q['proxy_n'],q['requests']),fmt(q['electronic_proxy_mae']),
             pp(q['hit'],q['requests']),pp(q['hit'],q['proxy_n']) if q['proxy_n'] else '不可估',pp(q['joint'],q['requests'])]
              for q in episodes]),
      '目标窗为 ±0.35 eV/atom。逐公式聚合和全量代理分位数保留在 [JSON](../metrics/statistics.json)。P65 项目测试 MAE 0.1861，外部同组成样本 MAE 0.3066。生成分布中可能有误差尾部、组成捷径与势的训练重叠。P0 探索结果不支撑 DFT 或真实形成能条件控制，结论 INCONCLUSIVE。')

    brackets=[]
    lease=defaultdict(Counter)
    for ln in gpu['leases']: lease[ln['card']][ln['stage']]+=ln['reserved_s']
    for k in CARDS: brackets.append([k,CARDS[k],*[fmt(lease[k][q]/3600,5) for q in ('benchmark','train','generate')]])
    equal_rows=[]
    for j,a in enumerate(TRAIN,1):
        data=train[a]['equal']; tag=f'EQ{j}'
        if data is None:
            q=all_[(a,'C2')]
            sample=first100(a)
            equal_rows.append([a,2000,fmt(train[a]['total']['active_s'],4),train[a]['total']['tokens'],
                     pp(sample[0],100),pp(sample[1],100),'未到预定线，最终权重的 100 请求描述'])
        else:
            q=all_[(tag,'C2')]
            equal_rows.append([a,data['step'],fmt(data['active_s'],4),data['tokens'],pp(q['reasonable'],q['requests']),
                     pp(q['strict'],q['requests']),'首个过线 checkpoint'])
    report('compute_efficiency','GPU、CPU 与等时间对照',
      f"共 {gpu['gpu_h']:.6f} GPU·h，硬上限 4 GPU·h。GPU 驱动墙钟 {gpu['elapsed_wall_s']:.1f} 秒。CPU 结构队列墙钟 {rec['wall_s']:.1f} 秒（含等待和 32 冒烟），{rec['workers']} 个独立 worker，单候选 {rec['timeout_s']} 秒。已确认本次 GPU 会话释放 {read_release()}。",
      grid(['物理 GPU','UUID','冒烟 GPU·h','训练 GPU·h','生成 GPU·h'],brackets),
      f"预定 equal-active 目标 {choices['equal_active_seconds']:.5f} s。A1 在 Step2000 距该目标 {choices['equal_active_seconds']-train['A1']['total']['active_s']:.4f} s，未做过线补训。下表 A1 用其相同首 100 条作为近似对照；严格三臂等时结论未核查。",
      grid(['方法','Step','训练 Active s','有效 Token','C2合理','严格库外','口径'],equal_rows),
      grid(['方法','解码','训练参数','生成墙钟(s)','请求平均有效token','CPU执行和(s)','合理唯一/分钟(端到端队列)'],
           [[NAMES[q['arm']],q['decoder'],train[q['arm']]['params'] if q['arm'] in train else '外部固定',
             fmt(q['gpu_wall_s'],2),fmt(q['tokens']/q['requests'],2),fmt(q['eval_cpu_s'],1),
             fmt(60*q['unique']/q['throughput_wall_s'] if q['throughput_wall_s'] else None,2)] for q in episodes]),
      '训练 active 为完成前向、反向、优化且同步的净时间。持卡预算包含 import、校验与释放。端到端速率含共享 CPU 排队，同一进程的直接计时另存。复用下一 token KV，推理只有一次 prior 和 latent projection，每请求的时间差也受生成长度与系统负载影响。')
    questions=answers(m,aligned,matched,co,c,all_,decision)
    report('final_decision',f'P68 {decision}',
      f"单训练 Seed {SEED}。无论某些指标点估计的方向如何，本轮潜变量机制门的 KL 与活跃维均失败。A3 相对 A2 **同条件、同组成**覆盖 {kg['count']} 层，每臂 {kg['n_each']}，主差 {fmt(kg.get('delta'),5)}，95% {ci95(kg['ci95'])}。相对 A2 严格库外差 {fmt(rr['delta'],2)} pp，中心化 95% {ci95(rr['centered95'],2)}。",
      grid(['判定门','结果'],[[k,v] for k,v in gates.items()]+[['机制/'+k,v] for k,v in mot.items()]),
      '\n'.join(f'{i}. {z}' for i,z in enumerate(questions,1)),
      '固定模型的请求组区间不能替代跨 Seed 证据。保留标准 CVAE 作为机制复现与负结果，未放行 P69。')
    flat=[]
    for q in ss['summary']:
        r={k:v for k,v in q.items() if not isinstance(v,(dict,list))}
        r.update({f'geometry_{k}':v for k,v in (q['geometry'] or {}).items()})
        r.update(reason_pct=100*q['reasonable']/q['requests'],novel_pct=100*q['strict']/q['requests'],
                 real_formation_energy='INCONCLUSIVE',comparison_scope='single_seed_request_group')
        flat.append(r)
    table('reports/P68_experiment_summary.csv',flat)
    md('README.md',f'P68 条件 Transformer VAE · {decision}',
       f"在 Seed {SEED} 完成 MLE、确定性对照和 CVAE 各 2,000 更新；{rec['finished']}/{rec['total']} 请求全部保留；compute-1 物理 GPU 0–3，累计 {gpu['gpu_h']:.6f} GPU·h。GPU 已释放。",
       f"后验 KL {m['kl_mean']:.5f}，Active Units {m['active_count']}/32。C2 A3 合理 {pp(a3['reasonable'],a3['requests'])}，A2 {pp(all_[('A2','C2')]['reasonable'],a3['requests'])}。同条件同组成主终点覆盖 {kg['count']} 层／每臂 {kg['n_each']}。结论与 26 个问题见 [最终判定](reports/P68_final_decision.md)。",
       '[端到端结果](reports/P68_generation_results.md) · [全结果 CSV](reports/P68_experiment_summary.csv) · [潜变量对照](reports/P68_latent_diversity_analysis.md) · [训练](reports/P68_training_results.md) · [成本](reports/P68_compute_efficiency.md) · [预注册](reports/P68_preregistered_analysis.md) · [哈希](SHA256SUMS)')


def len_cell(all_,a,d):
    return all_.get((a,d),{}).get('requests','—')


def first100(arm):
    from stats68 import bootstrap,classes
    rows_=read(f'metrics/cells/{arm}_C2.json')['rows'][:100]
    w,x=bootstrap(sid('equal_prefix'),rows_,0)
    n,_=classes(rows_,w,x)
    return int(n['reasonable'][0]),int(n['strict'][0])


def answers(m,aligned,matched,co,c,all_,decision):
    k=c['A3−A2:C2']
    g=k['conditioned']
    def same(key):
        d=c[f'A3−{key}:C2']
        return f"合理差 {d['reasonable']['delta']:+.2f} pp，严格库外唯一差 {d['strict']['delta']:+.2f} pp"
    return [
        '本轮检索未核实兼容同一 MatterGPT/SLICES/C2 的成熟 Transformer VAE；Optimus 与 Con-CDVAE 提供不同路线先例。',
        '标准条件 ELBO 与潜变量解码在本地复现。其他工作各自的原实验为 PARTIAL。',
        '可以。使用既有属性通路和一层线性映射，旧词表、位置、C2 保持。',
        f"条件先验能够独立生成。q/p 离线 MMD² {fmt(m['mmd_squared'],7)}，低距离不足以证明学到条件结构模式。",
        f"后验能得到有限向量并计算重构，但训练后结构依赖的活跃维为 {m['active_count']}。结构信息门失败。",
        f"是，按预注册阈值 KL={m['kl_mean']:.5f}、Active Units={m['active_count']}。",
        f"固定前缀换 z 的 JS={m['js']:.7f}，仍有残余影响，未通过综合机制门。",
        f"同条件离线先验合理 {aligned['reason_left']}/{aligned['n']}，后验 {aligned['reason_right']}/{aligned['n']}。质量以合理性指标限定。",
        f"部分会。固定 token RNG 换 z 的 E3 不同 {matched['e3'].get('DISTINCT',0)}/{matched['pair_readout']} 对。",
        f"周期图读出 {dict(matched['e2'])}；等价重排且字符串不同 {matched['token_changes_only']} 对。",
        f"固定 z 两个条件在 P0 代理上平均差 {fmt(co['proxy_diff'],5)}，仅 {co['proxy_pairs']} 对有覆盖。",
        same('A2')+'；综合优越性未通过。',
        same('A1')+'；完整 C0/C2 见生成表。',
        f"主指标点差 {fmt(g.get('delta'),5)}，区间 {ci95(g.get('ci95'))}，同层覆盖 {g['count']}/{g['n_each']}。",
        f"相对 A2 {k['strict']['delta']:+.2f} pp，中心化 95% {ci95(k['strict']['centered95'],2)}。",
        f"相对 Frozen {same('A0')}，相对最强对照护栏见上表。",
        same('A5')+'；综合门未确认优势。',
        same('A4')+'；本轮样本的请求级比较。',
        f"聚合 MMD² {fmt(m['mmd_squared'],7)}，先验/后验 NLL 和结构诊断均留证。坍塌限制了语义层的失配诊断。",
        f"组成组间方差描述为 {m.get('formula_explained')}。不足以断言组成过度编码。",
        f"固定采样随机流下观测 E2 改变；系统学习拓扑模式的主张缺少独立证据。",
        f"等组成和等条件几何点差 {fmt(g.get('delta'),5)}，在报告给定覆盖和区间下判断。",
        f"固定 z 条件对照 P0 正方向 {co['proxy_consistent_direction']}/{co['proxy_pairs']}；保持探索性。",
        '是，真实形成能条件控制为 INCONCLUSIVE。',
        f'{decision}，本配置不进入三 Seed 正式复验。',
        '本轮未建立独立贡献。全局 CVAE、KL 退火和插值均为成熟算法机制；周期事件专用的潜变量建模未得到本轮证据放行。'
    ]

if __name__=='__main__':main()
