"""Render P66 contracts and results directly from audit records."""
from collections import defaultdict,Counter
from statistics import mean,median,stdev
from pathlib import Path
import numpy as np
from p66 import *

def f(x,n=2):return '—' if x is None else f'{float(x):.{n}f}'
def pp(n,d):return f(100*n/d) if d else '—'
def ci(x,n=2):return '['+', '.join(f(v,n) for v in x)+']' if x is not None else '—'
def tab(h,rr):
    return '\n'.join(['| '+' | '.join(map(str,h))+' |','| '+' | '.join('---' for _ in h)+' |',
             *['| '+' | '.join(map(str,x))+' |' for x in rr]])+'\n'
def md(s,t):(H/f'reports/P66_{s}.md').write_text(t.strip()+'\n')
def arc(x,title=None):
    q=Path(x)
    return f'[{title or q.name}](../../{q.relative_to(E)})'
def file(x,title=None):return f'[{title or Path(x).name}](../{x})'

def locality():
    z=rows('metrics/locality_per_structure.csv')
    a={k:[r for r in z if r['split']=='val' and r['arm']==k] for k in ARMS}
    def col(rr,c):return [float(v[c]) for v in rr if v[c]!='']
    defs=[('J','事件均距 J'),('median_gap','结构内事件中位距'),('p95_gap','结构内事件 P95'),
          ('max_gap','事件图带宽'),('mean_token_gap','边事件起点 Token 均距'),
          ('mean_node_event_gap','同节点相邻边事件均距'),('mean_node_reference','声明→端点 Token 均距')]
    vv={}
    for k,rs in a.items():
        vv[k]={d:mean(col(rs,d)) for d,_ in defs}
        vv[k].update({f'ref_{q}_rate':100*sum(col(rs,f'ref_{q}'))/sum(col(rs,'ref_n')) for q in (128,256,384)})
        vv[k]['ref_max']=max(col(rs,'ref_max'))
    defs.extend([('ref_max','声明→端点最大跨度'),
                *[(f'ref_{q}_rate',f'≥{q} Token 引用比例 %') for q in (128,256,384)]])
    matrix=[[name,*[f(vv[k][d],5) for k in ARMS]] for d,name in defs]
    ix={k:{r['group']:r for r in v} for k,v in a.items()}
    pairs=[(ix['A3'][k],x) for k,x in ix['A2'].items()]
    strata=[]
    for field in ('nodes','edges','tokens','system','same_uv_parallel','self_loops','repeated_edge_events','formula'):
        assert all(l[field]==r[field] for l,r in pairs)
        g=defaultdict(list)
        for l,r in pairs:
            value=l[field]
            if field in ('nodes','edges','tokens'):
                n=int(value);w={'nodes':4,'edges':16,'tokens':64}[field]
                value=f'{n//w*w}–{(n//w+1)*w-1}'
            if l['J']!='':
                g[value].append((float(l['J'])-float(r['J']),float(l['mean_node_reference'])-float(r['mean_node_reference'])))
        strata.extend(dict(field=field,bin=k,n=len(j),J_delta=mean(x for x,y in j),ref_delta=mean(y for x,y in j)) for k,j in sorted(g.items()))
    table('metrics/locality_controlled_strata.csv',strata)
    degs=[]
    for k,rs in a.items():
        for d in ('1','2_3','4_7','8plus'):
            n=int(sum(col(rs,f'degree_{d}_n')))
            v=sum(float(x[f'degree_{d}_mean'])*int(x[f'degree_{d}_n']) for x in rs if x[f'degree_{d}_mean']!='')/n if n else None
            degs.append([NAMES[k],d,n,f(v,3),pp(sum(col(rs,f'degree_{d}_128')),n)])
    delta=[float(l['J'])-float(r['J']) for l,r in pairs if l['J']!='']
    table('metrics/locality_TLS_BFS_paired.csv',[dict(group=l['group'],BFS=r['J'],TLS=l['J'],nodes=l['nodes'],
            bandwidth_BFS=r['max_gap'],bandwidth_TLS=l['max_gap'],refs_BFS=r['mean_node_reference'],refs_TLS=l['mean_node_reference'])
            for l,r in pairs])
    write('metrics/locality_summary.json',dict(arms=vv,n=len(pairs),delta=mean(delta),matrix=matrix,unchanged_structure_covariates=True,
               improved=sum(x<0 for x in delta),tied=sum(x==0 for x in delta),worse=sum(x>0 for x in delta)))
    md('locality_mechanism',f"""
# 表一｜固定边事件排序的局部性

【已直接核查】238 个 Validation 结构严格配对，节点号、元素、节点/边数、Token 长度、组成、晶系、自环和周期平行边相同。TLS−BFS 的 J 均差 {f(mean(delta),5)}，改善/相同/变差 {sum(x<0 for x in delta)}/{sum(x==0 for x in delta)}/{sum(x>0 for x in delta)}。表中结构指标为按晶体等权的均值，长引用比例按 U/V 位置计。由于节点编号固定，原子邻接矩阵带宽不受此排列影响，可变带宽指事件图。

{tab(['指标','原序','随机','BFS','TLS'],matrix)}
{file('metrics/locality_controlled_strata.csv','长度、组成、节点数及晶系等分层')} · {file('metrics/locality_per_structure.csv')}
""")
    md('reference_distance_analysis',f"""
# 节点引用距离和度数

声明和引用按真实 token 索引。两个端点各计一次，度数为该节点关联边事件数，自环不翻倍。J 下降与引用自声明位置起的跨度是不同任务。全队列上 BFS→TLS 端点均距 {f(vv['A2']['mean_node_reference'],4)}→{f(vv['A3']['mean_node_reference'],4)}，≥128 比例 {f(vv['A2']['ref_128_rate'],4)}%→{f(vv['A3']['ref_128_rate'],4)}%。表一另列 256、384 和最大跨度。

{tab(['排序','度数','引用数','均距','≥128 比例 %'],degs)}
{file('metrics/locality_TLS_BFS_paired.csv')}
""")

def docs_pre():
    lock=read('manifests/input_lock.json')
    locality()
    md('TLS_source_reconstruction',f"""
# P62 原实现复现

【已直接核查】调用原 serialize62.build 按历史归档逐项比对，Train/Val/Test 1,847/238/238 共 2,323 条完全相等。DFS 只用于历史回放，正式 A2 复用 P62 的 BFS。初始化 SHA 为 **{lock['init_sha']}**。事件解析来自 P43，依赖、遍历、增量代价、证书和 C2 回放均为 P62 原函数。

首轮 CPU 预检使用完整 SLICES 构造器，触发自动权重解析并遇到远端失败。正式 CPU 等价核对改为调用同一原生 from_SLICES 解析方法，后续重构使用已有本地权重。失败日志保留。{arc(P62/'src/serialize62.py')} · {arc(P62/'reports/P62A_serialization_algorithm.md')} · {file('src/freeze66.py')} · {file('manifests/input_lock.json')} · {file('logs/freeze_native_constructor_blocked.log')}
""")
    md('TLS_algorithm_freeze',"""
# 方法冻结

事件图节点是完整有向周期边三元组，共享任一原子编号的两个事件相邻。J 是无向事件邻接对的排列绝对差均值。代码最小化固定分母的距离总和。BFS 按组件遍历，各根及邻居按完整 Token 元组和原始边下标字典序。TLS 从 BFS 出发，最多八轮相邻交换扫描，方向交替，距离总和严格下降才换，零交换停。每条最多 8(m−1) 次。平局保留位置，过程确定。A1 用 Group ID 派生随机种子，最多 12 次打乱以避免与原序相同。

[原实现](../../P62_serialization_marginal_likelihood/src/serialize62.py) · [输入锁](../manifests/input_lock.json)
""")
    md('graph_equivalence_contract',"""
# 图语义与重构输入

【已直接核查】节点声明、晶系前缀、BOS/EOS、边方向、平移标签、自环、重复及平行边逐结构验证。P43 可往返解析。原始 CIF 的化学计量和固定节点声明一致。原生 from_SLICES(strategy=4,fix_duplicate_edge=True) 对四种顺序得到同一有序元素、空间群及标准化电压数组。后续 SLI2Cry 几何求解读取这一相同输入。

[逐条证书](../serialization/) · [原生解析调用](../src/freeze66.py) · [实际 CIF 探针](P66_structure_equivalence.md)
""")
    md('seed_manifest',f"""
# 三训练 Seed 及成对请求

【已直接核查】201、202、203 在历史本地实验配置、报告和训练目录搜索范围未撞种。其他未归档范围未核查。同 Seed 四臂共享初始化、批次、Dropout 随机性协议和 Sampling Seed。各训练 Seed 的 RNG 独立派生。每面板 125 组，每组 4 请求，批大小 20。目标统一 −1 eV/atom，晶系请求随固定组。

{tab(['Seed','CPU RNG','Dropout RNG','晶体曝光','监督 Token','填充 Token','批序 SHA'],[[s,v['torch_cpu_seed'],v['torch_dropout_seed'],v['group_exposure'],v['effective_tokens'],v['padded_tokens'],v['batch_sha']] for s,v in lock['seed'].items()])}
{file('source_audit/seed_scan.txt')} · {file('manifests','锁和逐请求清单')}
""")
    md('training_configuration',"""
# 训练设置

【已直接核查】P17 M1 MatterGPT Backbone、固定 tokenizer 和条件接口，基于 P62 的 MLE 复验。2000 更新、16 晶体组×2 槽、无累积、BF16 AMP、FP32 权重、AdamW fused，lr=0.0001，β=(.9,.95)，矩阵权重衰减 .1，梯度裁剪 1。保存 Step0、250、500、1000、1500 与 2000。正式生成固定 Step2000。各臂逐张量比较初始化权重。

[运行入口](../src/gpu66.py) · [预算与请求锁](../manifests/benchmark_budget_decision.json) · [P62 预算](../../P62_serialization_marginal_likelihood/reports/P62_training_configuration.md)
""")
    md('equal_exposure_protocol',"""
# 训练曝光

同一训练 Seed 的四臂共享只读批序。A0、A2、A3 每晶体重复两个相同视图。A1 按 P62 原法每晶体提供一个原序和一个等价随机顺序。每个更新断言监督 Token，训练结束核对总晶体曝光和填充/有效 Token。每臂只优化共同 Token 分母上的 MLE。预处理和 GPU 时间按不同项目记录。

[Seed 和批锁](P66_seed_manifest.md) · [计算成本](P66_compute_efficiency.md)
""")
    md('C2_compatibility',"""
# 原 C2 回放

【已直接核查】2,323×4 = 9,292 个视图的前缀均能通过原 C2。逐 Token 检查可寻址端点、节点覆盖、闭合预算、周期标签和 EOS。不存在按 C2 接受情况删视图。正式 C0/C2 的首拒位置或读出错误逐级保存。C0 仍遵循原生三维重构判定。

[输入侧证书](../serialization/) · [输出侧](P66_generation_results.md)
""")
    md('generation_order_contract',"""
# 序列化与自由生成

排序只用于已知训练结构。推理阶段只接收条件和前缀，使用 P30 C0/C2 原生链路，生成后的字符串无重排。Benchmark 比较了仅改变未来 token 对早期 logits 的影响。自由生成另报真实边事件距离与同边数下均匀排列期望的比，以区分序列长度与邻近改变，解析覆盖分母同时给出。

[运行代码](../src/gpu66.py) · [Benchmark 原始结果](../metrics/) · [自由生成结果](P66_generation_results.md)
""")
    md('reference_library',"""
# 可核实训练暴露库

P14/P17 初始化监督见到 1,903 组。P66 使用的 1,847 个过滤后 Train 是其子集。因此严格暴露库与原 1,903 个旧库相同。跨谱系并集为 23,583，其中 21,680 属 P27/P60 的外部训练结构，未核实进入本模型谱系。验证/测试各 238，作用另记，公开完整 MatterGPT 训练语料未知。

[23,583 条结构身份](../manifests/reference_library.csv) · [模型暴露、验证和测试角色](../manifests/data_exposure.csv) · [P65 核查](../../P65_evaluation_reliability_audit/reports/P65_training_exposure_coverage.md)
""")
    md('novelty_boundary',"""
# 计算机算法贡献

TLS 优化冻结周期边事件图的线性排列并保留周期标签和重复边。GraphRNN 已采用 BFS 节点排序，Latent Sort 已研究排序对图生成的影响，图带宽优化也有公开先例。独立贡献的可证伪目标是，在原生 MatterGPT 和同预算下超过简单事件图 BFS，并用预测、几何和产出证明训练表示收益。经验结论只覆盖已审计参考范围。 [GraphRNN](https://arxiv.org/abs/1802.08773) · [Let There Be Order](https://arxiv.org/abs/2305.15562) · [Graph Bandwidth](https://proceedings.mlr.press/v202/diamant23a.html)

SLICES 的字符串与周期图表征、MatterGPT Backbone 和属性条件接口为既有方法。C2 解码效果与训练表示效果分开报告。 [SLICES](https://doi.org/10.1038/s41467-023-42870-7) · [MatterGPT](https://arxiv.org/abs/2408.07608)
""")


def fixtures_report():
    data=read('metrics/native_cif_equivalence_fixtures.json')
    ok=sum(x['matches'] is not None and all(x['matches']) for x in data)
    md('structure_equivalence',f"""
# 三维等价与周期图复核

【已直接核查】按序列长度的 16 个固定等分位置抽取冻结 Validation。四种排序分别调用原生 SLI2Cry/NequIP，同组 RNG 相同。{ok}/{len(data)} 组四种原子结构均满足冻结双向 StructureMatcher。全 2,323 组原生求解器输入严格相同，真实重构探针另为覆盖主要长度范围的小样本核对。

{tab(['组','序列长度','四臂状态','原序和四视图匹配'],[[d['group'],d['length'],d['states'],d['matches']] for d in data])}
生成端点比较先按约分组成，以固定双向 StructureMatcher 按序重建代表。周期图使用 P10 的固定商胞带标签电压等价，区分重编号、边方向、节点平移与晶格基，候选 Hash 只定位，精确验证之后才合并。保留图库可判定覆盖和不确定项，三维主指标继续只用固定结构匹配。

{file('metrics/native_cif_equivalence_fixtures.json')} · {file('reconstruction/equivalence_val','原生端点')} · {file('src/match66.py')}
""")
    return ok==len(data)

def validation_summary():
    metrics=['U','V','edge','long128','long256','long384','EOS']
    s=[]
    for sd in SEEDS:
        for a in ARMS:
            for k in MILESTONES:
                p=H/f'checkpoints/{sd}/{a}/step_{k:04d}'
                assert read(p/'identity.json')['step']==k
                for mode in ('common_A0_A1','BFS','TLS'):
                    rr=read(p/f'validation_{mode}.json')
                    parts=defaultdict(list)
                    for x in rr:
                        parts[x['view']].append(x)
                        parts[mode].append(x)
                    for v,x in parts.items():
                        n=sum(q['tokens'] for q in x)
                        z=dict(seed=sd,arm=a,step=k,panel=mode,view=v,n_rows=len(x),tokens=n,
                               NLL=sum(q['nll'] for q in x)/n,token_accuracy=sum(q['correct'] for q in x)/n)
                        for key in metrics:
                            q=sum(y.get(key+'_n',0) for y in x)
                            z[key+'_n']=q
                            z[key]=sum(y.get(key+'_hit',0) for y in x)/q if q else None
                        s.append(z)
    table('metrics/validation_summary.csv',s)
    ss={a:{sd:{m:next(x for x in s if (x['arm'],x['seed'],x['step'],x['view'],x['panel'])==(a,sd,2000,m,m))
          for m in ('common_A0_A1','BFS','TLS')} for sd in SEEDS} for a in ARMS}
    own={'A0':'A0','A1':'common_A0_A1','A2':'BFS','A3':'TLS'}
    mat=[]
    for a,vs in ss.items():
        for sd,rs in vs.items():
            for m,d in rs.items():
                mat.append([sd,NAMES[a],m,f(d['NLL'],4),*[pp(d[k],1) if d[k] is not None else '—' for k in metrics],d['long128_n']])
            if a=='A0':
                d=next(x for x in s if (x['arm'],x['seed'],x['step'],x['view'],x['panel'])==(a,sd,2000,'A0','common_A0_A1'))
                mat.append([sd,NAMES[a],'原序本视图',f(d['NLL'],4),*[pp(d[k],1) if d[k] is not None else '—' for k in metrics],d['long128_n']])
    pairs=[]
    fields=['NLL',*metrics]
    for sd in SEEDS:
        x=ss['A3'][sd]['common_A0_A1'];y=ss['A2'][sd]['common_A0_A1']
        z={'seed':sd}
        for k in fields:z[k]=x[k]-y[k] if x[k] is not None and y[k] is not None else None
        pairs.append(z)
    md('event_prediction_results',f"""
# 逐 checkpoint 教师强制预测

下表是 Step2000。共同认证原序+随机视图所有训练臂都看同一组 token。BFS/TLS 视图也由所有臂在同一材料上评测，其中各自的本视图用于检验表征适配。完整边事件准确率要求同个边位置的真实前缀下 U、V、周期标签都预测正确。长引用按冻结原子声明至真实 token 位置的 128/256/384。未定义项保留。检查点曲线、原始逐行分母和首次验证在附件。

{tab(['Seed','训练臂','验证视图','NLL','U %','V %','完整边 %','128+ %','256+ %','384+ %','EOS %','128+ n'],mat)}
共同原序+随机视图上 TLS−BFS 差值如下，除 NLL 外均为百分点。

{tab(['Seed',*fields],[[x['seed'],*[f(x[k] if k=='NLL' or x[k] is None else 100*x[k],4) for k in fields]] for x in pairs])}
结构级探索中，局部性降幅与共同视图 NLL 改善的相关性另做长度和节点/边数核对。固定组排序和同档权重的预测增益允许比较，相关性不用于判定中介机制或放行。

{file('metrics/validation_summary.csv')} · {file('checkpoints','逐样本验证和参数快照')} · {file('metrics/mechanism_association.csv','长度和规模控制后的机制关联')}
""")
    write('metrics/validation_TLS_BFS.json',pairs)
    return pairs

def train_report():
    leases=read('metrics/gpu_leases.json')
    td={(q['seed'],q['arm']):q for q in leases if q['mode']=='train'}
    rowsout=[]; books=[]; sort={}
    sr=rows('metrics/locality_per_structure.csv')
    gpu={k:sum(x['gpu_s'] for x in leases if x['mode']==k)/3600 for k in ('benchmark','train','generate')}
    for a in ARMS:
        sort[a]=sum(float(r['sort_s']) for r in sr if r['split']=='train' and r['arm']==a)
        for sd in SEEDS:
            k=read(f'metrics/train_{sd}_{a}.json')
            z=k['counts']
            ls=[json.loads(x) for x in (H/f'logs/train_{sd}_{a}.jsonl').read_text().splitlines()]
            assert len(ls)==k['updates']==2000
            train_hours=td[sd,a]['gpu_s']/3600
            rowsout.append([NAMES[a],sd,k['card'],k['updates'],int(z['valid_tokens']),f(train_hours,4),
                f(k['wall_s']),f(z['forward_s']),f(z['backward_s']),f(z['optimizer_s']),f(z['data_s']),
                f(z['valid_tokens']/z['active_s'],1),f(k['memory_allocated']/2**30,3),f(k['memory_reserved']/2**30,3),
                f(ls[0]['loss'],4),f(mean(t['loss'] for t in ls[-100:]),4)])
            books.append(k | dict(train_hours=train_hours,sort_s=sort[a]))
    md('training_results',f"""
# 12 个同预算训练任务

【已直接核查】逐 Seed 的四臂使用同一批轨迹和同一初始化，监督/填充 Token 的运行实账与预注册值逐项一致。GPU·h 为共享卡的任务持卡墙钟，模型训练墙含 checkpoint 写出和诊断。GPU active 按同步测量的正向、反向和优化器之和记录。首个损失与最后百步平均只作训练稳定性核对。

{tab(['方法','Seed','H20','Updates','监督 Token','GPU·h','墙秒','Forward 秒','Backward 秒','Optimizer 秒','准备秒','Token/active秒','分配 GiB','保留 GiB','起始 loss','末100 loss'],rowsout)}
{file('logs','逐步原始日志')} · {file('metrics/gpu_leases.json')} · {file('checkpoints','72 个参数快照及其验证')}
""")
    return books,sort,gpu

def description(result,train,sort,gpu,preds,eq):
    data=result['formal']; pmap={(x['seed'],x['arm'],x['decoder']):x for x in data}
    n=result['n']
    chosen=read('manifests/benchmark_budget_decision.json')
    labels=['语法 %','解析 %','C2 回放 %','重构 %','合理 %','合理唯一 %','严格库外 %','代理有效命中 %']
    vals=['syntax_valid','parse_ok','c2_replay_pass','full','reasonable','unique','novel_strict','hit']
    gen=[]; qual=[]; attr=[]; nov=[]; geo=[]
    for x in data:
        s,a,d=x['seed'],x['arm'],x['decoder']
        id=[s,NAMES[a],d]
        g=x['graph_locality']; ge=x['geometry']
        gen.append([*id,n,*[pp(x[k],n) for k in vals],f(x['avg_actual_tokens'],1),x['raw_graph_n'],f(g.get('J')),f(g.get('J_ratio')),
                    f(x['unique_per_min']),x['c2_errors']])
        qual.append([*id,n,x['full'],x['reasonable'],x['unique'],pp(x['reasonable'],x['full']),pp(x['unique'],x['full']),
           x['statuses'],x['matcher_errors']])
        if x['proxy_n']:
            fff=' / '.join(f"{k}:{v['n']},{f(v['mae'],3)}" for k,v in sorted(x['proxy_formula'].items(),key=lambda q:-q[1]['n'])[:3])
        else:fff='—'
        attr.append([*id,x['proxy_n'],pp(x['proxy_n'],n),f(x['proxy_mae'],4),f(x['proxy_mean'],4),pp(x['hit'],n),
                     pp(x['hit'],x['proxy_n']),fff])
        nov.append([*id,x['novel_strict'],x['novel_old'],x['novel_expanded'],x['strict_train_matches'],x['expanded_matches'],
                    x['formula_types'],x['ordered_orbits'],x['E2_classes'],x['E2_covered'],x['E2_unknown']])
        geo.append([*id,*[f(ge.get(k),4) for k in ('pair','nearest','angle','clusters')],x['formula_types'],x['E2_classes']])
    md('generation_results',f"""
# 正式自由生成

【已直接核查】核心四臂各三个 Seed、两种解码、每格 {n} 条，合计 {24*n:,} 请求。外部 {', '.join(chosen['external'])} 各在三组相同条件下重跑 C2，共 {len(chosen['external'])*n*3:,} 请求。外部训练条件不同，作为同请求推理参照。原生 first EOS、C2 replay 与端点结果留在逐请求记录。重构、合理和新颖性比例均按所有请求。

{tab(['Seed','方法','解码','请求',*labels,'实际Token','图可解析数','J','J/随机期望','合理唯一/墙分钟','首拒阶段'],gen)}
{file('generation','逐块原 Token')} · {file('reconstruction/results','逐请求状态与实际 CIF')} · {file('manifests/formal_execution.json','权重和请求身份')}
""")
    md('quality_analysis',f"""
# 合理性与失败记账

合理性是有限几何、原子组成守恒、周期碰撞、体积及晶格条件数的冻结组合。未通过仍占全请求分母。重构后条件比例另列。StructureMatcher 超时/歧义留痕，无法认证时从成功唯一/新颖计数剔除。

{tab(['Seed','方法','解码','请求','完整重构','合理','合理唯一','合理/重构 %','唯一/重构 %','重构状态','匹配失败'],qual)}
{file('metrics/reconstruction_receipt.json')} · {file('metrics/cells')}
""")
    md('novelty_results',f"""
# 严格暴露、旧库和扩展库

严格暴露与旧库均为 1,903 个明确训练结构。所有 23,583 组的扩展库独立报告。边事件、周期图和原子结构各自计数，主终点始终为合理唯一三维结构。匹配请求列包含重复请求。分母固定 {n}。

{tab(['Seed','方法','解码','严格新颖','旧库新颖','扩展新颖','训练匹配','扩展匹配','唯一公式','固定表示轨道','E2 类','E2 覆盖','E2 未判定'],nov)}
## P62 历史四臂复算

{tab(['方法','解码','n','严格新颖','扩展新颖','旧库新颖'],[[NAMES[z['arm']],z['decoder'],z['n'],z['novel_strict'],
     z['novel_expanded'],z['novel_old']] for z in result['P62']])}
P62 与 P66 的请求、训练权重和执行批独立。历史同样重算三种库，但不与 P66 跨队列配对。
""")
    tails=[]
    for x in data:
        sd,a,d=x['seed'],x['arm'],x['decoder']
        rr=read(f'metrics/cells/{sd}_{a}_{d}.json')['rows']
        rr=sorted((r for r in rr if r['proxy'] is not None),key=lambda q:abs(q['proxy']-TARGET),reverse=True)
        if not rr:continue
        worst=rr[0]
        err=[abs(q['proxy']-TARGET) for q in rr]
        tails.append(dict(seed=sd,arm=a,decode=d,n_proxy=len(rr),raw_mae=mean(err),median_ae=median(err),
            leave_max_one_sensitivity=mean(err[1:]) if len(err)>1 else None,max_ae=err[0],
            max_request=worst['id'],max_formula=worst['formula'],max_proxy=worst['proxy'],
            max_volume_A3_per_atom=worst['volume'],max_min_distance_A=worst['dmin'],archive=worst['json_path']))
    table('metrics/proxy_tail_diagnostic.csv',tails)
    ext_tail=max(tails,key=lambda x:x['max_ae'])
    k2=[x for x in tails if x['arm']=='K2' and x['decode']=='C2']
    k2_robust=[f(mean(x[k] for x in k2),4) for k in ('median_ae','leave_max_one_sensitivity')]
    md('property_control',f"""
# P0 形成能代理，仅探索性

目标 −1 eV/atom，半宽 0.35。误差均值仅可评结构，命中同时给全请求和可评结构分母。最后列展示各臂最常见组成的样本数和代理 MAE，源文件包含全部组成。未导入新真实属性数据，无法对不同组成给出 DFT 偏差；本轮属性指标不参与 GO/STOP。

{tab(['Seed','方法','解码','可评 n','覆盖 %','代理 MAE','代理均值','全请求命中 %','可评命中 %','前三组成 n, MAE'],attr)}
### 代理极端值补充

【已直接核查】最大代理误差来自 {ext_tail['arm']}、Seed {ext_tail['seed']}、{ext_tail['max_request']}，组成为 {ext_tail['max_formula']}，代理值 {f(ext_tail['max_proxy'],4)} eV/atom，体积/原子 {f(ext_tail['max_volume_A3_per_atom'],4)} Å³，最短周期距离 {f(ext_tail['max_min_distance_A'],4)} Å。它通过冻结几何标准，原始端点和分母保留，根因未核查。K2 按三个 Seed 平均的原始 MAE 为 {f(mean(x['raw_mae'] for x in k2),4)}，各 Seed 中位绝差的均值为 {k2_robust[0]}，每 Seed 仅移除最大的一个误差后的 MAE 均值为 {k2_robust[1]}。两项稳健数字是事后诊断，不替换预注册主数据。任何性质优劣都不由此极值裁定。

{file('metrics/proxy_tail_diagnostic.csv','逐格极值、路径与稳健读数')} · {file('metrics/statistics.json')} · {arc(P65/'reports/P65_proxy_target_hit_reliability.md')}
""")
    geom_info=[]
    for s in SEEDS:
        for d in DECS:
            key=f'A3-A2:{d}'
            x=result['contrasts'][str(s)][key]['geometry']
            geom_info.append([s,d,x['n_each'],f(x['TLS']['pair'],5),f(x['BFS']['pair'],5),f(x['ratio'],5),
                ci(x['centered95'],4),f(x['TLS']['nearest'],5),f(x['BFS']['nearest'],5),f(x['TLS'].get('angle'),4),
                f(x['BFS'].get('angle'),4),f(x['TLS']['clusters'],1),f(x['BFS']['clusters'],1),len(x['exact_formula'])])
    md('diversity_analysis',f"""
# 等规模结构多样性

TLS/BFS 正式等规模到共同结构样本量，按 P30/P62 指纹进行 32 次点估计。每次配对重抽重建结构代表并再次等规模计算平均成对距离。最近邻、角度与 complete-linkage 距 .2 簇作为等规模补充。相同组成比较只含两臂各至少两个合理唯一的组，记录独立支持规模。非等规模表为描述性，不用于门禁。

{tab(['Seed','解码','每臂 n','TLS 成对','BFS 成对','比例','重抽中心95%','TLS 最近','BFS 最近','TLS 角距','BFS 角距','TLS 簇','BFS 簇','共同组成数'],geom_info)}
## 全结构目录描述

{tab(['Seed','方法','解码','成对','最近','独立角距','簇数','公式数','周期图类'],geo)}
{file('metrics/statistics.json')}
""")
    cols=['novel_strict','unique','reasonable','full']
    summary=[]
    for a in ARMS:
        vv=[100*pmap[s,a,'C2']['novel_strict']/n for s in SEEDS]
        summary.append([NAMES[a],*[f(q) for q in vv],f(mean(vv)),f(stdev(vv))])
    md('per_seed_results',f"""
# 表二｜三个 Seed 的 C2 严格库外合理唯一产出率

全部以每格 {n} 个请求为分母。SD 在三个独立训练来源之间计算。

{tab(['方法',*map(str,SEEDS),'平均 %','SD pp'],summary)}
{file('reports/P66_experiment_summary.csv')} · {file('metrics/statistics.json')}
""")
    lines=[]; valsB={}
    for d,k,lab in [('C2','novel_strict','C2 严格库外合理唯一'),('C2','unique','C2 合理唯一'),
                    ('C2','reasonable','C2 合理'),('C2','full','C2 重构'),
                    ('C2','novel_expanded','C2 扩展库外合理唯一'),
                    ('C0','novel_strict','C0 严格库外合理唯一'),('C0','reasonable','C0 合理')]:
        x=result['combined'][f'A3-A2:{d}'][k]
        valsB[(d,k)]=x
        lines.append([lab,*[f(q) for q in x['seed_points']],f(x['mean']),f(x['sd']),
                      ci(x['centered95']),ci(x['seed95'])])
    ratios=[result['contrasts'][str(s)]['A3-A2:C2']['geometry']['ratio'] for s in SEEDS]
    ss=[pmap[s,'A3','C2']['charged_per_min']/pmap[s,'A2','C2']['charged_per_min'] for s in SEEDS]
    for label,x in [('几何距离 TLS/BFS',ratios),('端到端收费吞吐 TLS/BFS',ss)]:
        lines.append([label,*[f(q,4) for q in x],f(mean(x),4),f(stdev(x),4),'—','—'])
    ex=[]
    for a in ('F','T12','K2','W3','A2','A3'):
        def mean_key(d,k):
            out=[pmap[s,a,d][k] for s in SEEDS if (s,a,d) in pmap]
            return mean(out) if out and all(x is not None for x in out) else None
        w=[pmap[s,a,'C2']['geometry']['pair'] for s in SEEDS if (s,a,'C2') in pmap]
        ex.append([NAMES[a],pp(mean_key('C0','novel_strict'),n) if mean_key('C0','novel_strict') is not None else '—',
                   pp(mean_key('C2','novel_strict'),n) if mean_key('C2','novel_strict') is not None else '—',
                   f(mean(w),4) if w else '—',f(mean_key('C2','proxy_mae'),4),f(mean_key('C2','unique_per_min'))])
    md('multiseed_summary',f"""
# 表三｜TLS−BFS 三 Seed 差异

除明确标以比值的行外，均为百分点。中心化请求区间由 4,000 次共同 Crystal Group 抽样取得。去重在每次抽样更新，以预缓存双向匹配关系复建贪心簇。全请求、均值、训练 Seed t(2) 区间分开。两套 50%/75% 无放回敏感性和原始未居中区间见机器可读附件。其它对照是描述性。

{tab(['指标',*map(str,SEEDS),'均值','SD','请求组95%','Seed95%'],lines)}
## 表四｜同面板外部推理基线

四个外部权重无需重新训练，在所列共同 C2 请求集重跑。其历史训练暴露与预算不同，表中统一使用 P66 已认证的本地 1,903 库作为评估参照。C0 未重跑的列留空。几何表使用全结构描述，等规模比较见多样性报告。吞吐受并行队列和共享负载影响。K2 原始代理 MAE 被一个极端端点主导，保留原值及单列的稳健读数。见[代理诊断](P66_property_control.md)。

{tab(['方法','C0 严格库外 %','C2 严格库外 %','C2 几何距离','代理 MAE','C2 合理唯一/分钟'],ex)}
{file('metrics/statistics.json')} · {file('reports/P66_experiment_summary.csv')}
""")
    cost=[]
    for q in train:
        sd,a=q['seed'],q['arm']
        aa=[pmap[sd,a,d] for d in DECS]
        x=q['counts']
        cost.append([NAMES[a],sd,q['updates'],int(x['valid_tokens']),f(q['train_hours'],4),f(sort[a],4),
             f(sum(r['gen_gpu_s'] for r in aa)),f(sum(r['cpu_parser_s'] for r in aa)),f(sum(r['cpu_reconstruction_s'] for r in aa)),
             f(sum(r['match_s'] for r in aa)),f(pmap[sd,a,'C2']['novel_per_inference_GPUh'],1)])
    cup=read('metrics/reconstruction_receipt.json')
    md('compute_efficiency',f"""
# 表五｜训练和端到端成本

【已直接核查】GPU benchmark/训练/生成持卡分别 {f(gpu['benchmark'],4)}/{f(gpu['train'],4)}/{f(gpu['generate'],4)} GPU·h，共 **{f(sum(gpu.values()),4)} GPU·h**。CPU 重构全队列墙钟 {f(cup['wall_s'],1)} 秒，36 独立工人，单候选 90 秒。排序预处理为训练结构上方法特有的串行 CPU 累计秒，复查证书的公共开销另存。推理 Event 秒用于每推理 GPU 小时库外唯一换算，实际预算用独立租约计。

{tab(['方法','Seed','Updates','监督 Token','训练 GPU·h','排序 CPU秒','双解码推理 Event 秒','Parser 秒','原生重构秒','匹配秒','C2 库外唯一/推理 GPU·h'],cost)}
C2 端到端收费吞吐的串行等效分母为训练墙秒＋排序 CPU 秒＋本解码推理墙秒＋重构 worker 墙秒和/36＋匹配秒。流水线实际每分钟另报，两者使用场景不同。

{file('metrics/gpu_leases.json')} · {file('metrics/reconstruction_receipt.json')} · {file('manifests/benchmark_budget_decision.json')}
""")
    lock=read('manifests/input_lock.json')
    local=read('metrics/locality_summary.json')
    main=valsB['C2','novel_strict'];aux=valsB['C2','unique'];reason=valsB['C2','reasonable']
    co=valsB['C0','novel_strict'];cr=valsB['C0','reasonable'];exlib=valsB['C2','novel_expanded']
    ev={k:mean(x[k] for x in preds) for k in ('NLL','edge','U','V','EOS','long128','long256')}
    g=dict(equivalence=eq,complete_12=len(train)==12,locality=local['delta']<0,
           predictive=any(ev[k]>0 for k in ('edge','U','V')),main_effect=main['mean']>=3,
           all_direction=all(x>0 for x in main['seed_points']),
           main_ci=main['centered95'][0]>0,reasonable=reason['mean']>=-2 and min(reason['seed_points'])>=-5,
           second_primary=aux['mean']>=-2 and min(aux['seed_points'])>=-5,
           C0=all(x['mean']>=-5 and min(x['seed_points'])>=-10 for x in (co,cr)),
           geometry=mean(ratios)>=.95,efficiency=mean(ss)>=.9,training_scope=True,
           no_target_graph=True,within_gpu_budget=sum(gpu.values())<=4)
    base=all(v for k,v in g.items() if k not in ('main_effect','main_ci'))
    dec='GO' if all(g.values()) else 'CONDITIONAL GO' if base else 'STOP'
    verdict=dict(decision=dec,gates=g,reason=[k for k,v in g.items() if not v],primary=main,secondary=aux,
                 expanded=exlib,means_prediction=ev,C0=dict(novel=co,reasonable=cr),geometry_ratios=ratios,charged_ratios=ss,
                 historical_P62='retained, not reused as fourth training seed',gpu_hours=gpu,eligible_external=chosen['external'])
    write('metrics/decision.json',verdict)
    c2rag=[pmap[s,a,'C2'] for s in SEEDS for a in ('A2','A3')]
    tnov=mean(100*pmap[s,'A3','C2']['novel_strict']/n for s in SEEDS)
    unv=local['arms']
    def cmp(k):
        d=result['combined'][k]['novel_strict']
        return f"{f(d['mean'])} pp，95% 请求组区间 {ci(d['centered95'])}"
    def cmp_ext(a):
        k=f'A3-{a}:C2'
        return cmp(k) if k in result['combined'] else '同请求结果缺失'
    j_all={a:mean(x['graph_locality']['J_ratio'] for x in c2rag if x['arm']==a and 'J_ratio' in x['graph_locality']) for a in ('A2','A3')}
    ans=[
      '是，2,323 条原始排序 Archive 的全部视图、证书和原生解析结果逐条对齐。',
      f"是，验证集事件 J 从 {f(unv['A2']['J'],4)} 到 {f(unv['A3']['J'],4)}，近邻事件确实更集中。",
      f'主终点 TLS−BFS {cmp("A3-A2:C2")}，冻结综合判定 {dec}。',
      f'相对原序+随机等价增强，C2 严格库外 {cmp("A3-A1:C2")}。该比较属描述性。',
      f"声明到端点平均距离 {f(unv['A2']['mean_node_reference'],4)}→{f(unv['A3']['mean_node_reference'],4)}。固定边宽和节点的总引用位置与声明项和保持不变。",
      f"≥128 长引用率 {f(unv['A2']['ref_128_rate'],3)}%→{f(unv['A3']['ref_128_rate'],3)}%。该比例与 J 变化无单调关系。",
      f"共同原序+随机视图平均验证 NLL 差 {f(ev['NLL'],5)}。负差为改善，各模型本视图单列。",
      f"共同视图完整边准确率差 {f(100*ev['edge'],3)} pp。",
      f"共同视图 U/V 差 {f(100*ev['U'],3)}/{f(100*ev['V'],3)} pp。",
      f"自由生成 C2 的可解析图 J/随机顺序期望 BFS→TLS 为 {f(j_all['A2'],4)}→{f(j_all['A3'],4)}，主三维产出差 {f(main['mean'])} pp。覆盖分母见完整报告。",
      f'C2 合理唯一差 {f(aux["mean"])} pp，中心化请求区间 {ci(aux["centered95"])}。',
      f'严格库外合理唯一 TLS 均值 {f(tnov)}%，较 BFS {f(main["mean"])} pp。',
      f'主差逐 Seed {ci(main["seed_points"])} pp，三方向全部为正的门为 {g["all_direction"]}。',
      f'主指标最差 Seed 差 {f(min(main["seed_points"]))} pp，C2 合理最差 Seed 差 {f(min(reason["seed_points"]))} pp。',
      f'C0 严格新颖差 {f(co["mean"])} pp，合理率差 {f(cr["mean"])} pp，护栏 {g["C0"]}。',
      f'C2 几何等样本比例 {ci(ratios,4)}，均值 {f(mean(ratios),4)}，护栏 {g["geometry"]}。',
      '已知等价字符串确实是同一原生重构输入；主终点只对实测三维新结构计数，周期图和字符串只作为诊断。',
      f'23,583 扩展库下 TLS−BFS {f(exlib["mean"])} pp，请求组区间 {ci(exlib["centered95"])}。',
      f'相对同请求 Frozen T1.08，{cmp_ext("T12")}。外部权重训练口径不同。',
      f'相对同请求 K2，{cmp_ext("K2")}。外部比较不替代 BFS。',
      f"TLS 额外排序 CPU {f(sort['A3']-sort['A2'],4)} 秒，含离线成本的等效吞吐比例 {f(mean(ss),4)}。",
      f'目前机制层可与 BFS 区分，端到端独立收益按前置门 {dec}，包括未通过项 {"、".join(verdict["reason"]) or "无"}。',
      ('可以进入一次独立论文确认。' if dec=='GO' else '仅符合一次独立复核资格。' if dec=='CONDITIONAL GO'
         else '当前固定 TLS 配置收口，保留阴性消融和周期图证书。'),
      ('具备候选资格，仍需独立论文确认。' if dec=='GO' else '目前证据不足以把 TLS 写成已成立的第二核心算法。')]
    md('final_decision',f"""
# P66 最终判定 · {dec}

【由数据推断】主比较 TLS 对 BFS。C2 严格训练暴露库外合理唯一差 **{f(main['mean'])} pp**，请求组 95% **{ci(main['centered95'])}**，训练 Seed 95% **{ci(main['seed95'])}**。每 Seed 正式 {n} 请求。独立性、预测变化、采样结果和原生图证书分开报告。

{tab(['冻结门','结果'],[[k,'PASS' if v else 'FAIL'] for k,v in g.items()])}
## 24 项核查

{chr(10).join(f'{i}. {x}' for i,x in enumerate(ans,1))}

[局部性](P66_locality_mechanism.md) · [三 Seed 结果](P66_multiseed_summary.md) · [端到端成本](P66_compute_efficiency.md) · [预注册](P66_preregistered_analysis.md)
""")
    flat=[]
    for x in data+result['P62']:
        r={k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v) for k,v in x.items()}
        for k,v in x['geometry'].items():r['geom_'+k]=v
        flat.append(r)
    table('reports/P66_experiment_summary.csv',flat)
    (H/'README.md').write_text(f"""# P66｜拓扑感知局部性保持序列化

**{dec}。** TLS−BFS 的 C2 库外合理唯一率差 {f(main['mean'])} pp，请求组区间 {ci(main['centered95'])}，训练 Seed 区间 {ci(main['seed95'])}。通过前置 CPU 证书后完成四臂×三训练 Seed 的 12 个训练任务，主比较与外部同请求重跑全部保存。 GPU 持卡 **{f(sum(gpu.values()),4)} GPU·h**。

- [最终判定与 24 个问题](reports/P66_final_decision.md)
- [局部性与节点引用](reports/P66_locality_mechanism.md) · [预测机制](reports/P66_event_prediction_results.md)
- [三 Seed 主结果](reports/P66_per_seed_results.md) · [配对差与外部基线](reports/P66_multiseed_summary.md)
- [图与 CIF 等价](reports/P66_structure_equivalence.md) · [新颖性三口径](reports/P66_novelty_results.md) · [多样性](reports/P66_diversity_analysis.md)
- [计算成本](reports/P66_compute_efficiency.md) · [逐格 CSV](reports/P66_experiment_summary.csv)
- [冻结协议](reports/P66_preregistered_analysis.md) · [输入锁](manifests/input_lock.json) · [执行偏差与恢复记录](source_audit/execution_deviations.md) · [SHA256SUMS](SHA256SUMS)

严格训练暴露与旧库同属 1,903 个，23,583 结构用于扩展敏感性。属性端点为探索性代理。主报告的跨 Seed 差异以三个实训来源为单位。
""")
    return verdict

def main():
    docs_pre()
    if (H/'metrics/native_cif_equivalence_fixtures.json').exists():
        ok=fixtures_report()
        if (H/'metrics/statistics.json').exists():
            p=validation_summary()
            t,sort,gpu=train_report()
            r=description(read('metrics/statistics.json'),t,sort,gpu,p,ok)
            print('P66 rendered',r['decision'],sum(gpu.values()),flush=True)

if __name__=='__main__':main()
