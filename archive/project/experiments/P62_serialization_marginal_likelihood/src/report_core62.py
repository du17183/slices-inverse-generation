"""Rebuild P62's source, data, mechanism, and training evidence tables."""
import math
import statistics

import numpy as np

from common62 import ARMS,E,H,read,sha,write


def md(key,title,body):
    (H/f'reports/{key}.md').write_text('# '+title+'\n\n'+body.strip()+'\n')


def tb(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def historical():
    md('P62_historical_mechanism_audit','历史机制复核',"""
| 阶段 | 与 P62 的关系 | 已核查记录 |
| --- | --- | --- |
| P20 | 官方随机视图 + 双向几何核查，多视图对比学习停止。 | [证书源码](../../P20_multiview_contrastive_cpu/src/views.py) · [判定](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) |
| P26/P27 | 先按晶体组隔离，P27 在 1,903 个旧祖先训练结构上做准入筛查。P62 只复用已筛的 1,847 个监督训练组，保守新颖参考包含旧 1,903 组。 | [P26 数据](../../P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv) · [P27 锁](../../P27_pretrain_transfer/data_manifest/data_lock.json) |
| P29 | 官方全随机 SLICES 视图由 P20 生成，P29 在此基础上隔离几何风险。P62 固定节点声明和周期基，只排列完整边。 | [P29 认证](../../P29_serialization_cfg/src/views29.py) · [判定](../../P29_serialization_cfg/reports/P29_decision.md) |
| P30/P35 | 冻结前缀动态节点与闭合预算，结构化预测头没有独立收益。P62 无预测头更改。 | [P30 Mask](../../P30_constrained_curriculum/src/mask30.py) · [P35 判定](../../P35_factorized_structured_head/reports/P35_decision.md) |
| P43/P44 | P43 提供无损事件回环，P44 用整事件去噪监督后停止。P62 保留事件边界但用原自回归训练。 | [解析器](../../P43_structured_sequence_research/scripts/event43.py) · [P44 判定](../../P44_grammar_aware_event_denoising/reports/P44_decision.md) |
| P46/P48 | K2 是通用辅助监督。W3 是开发选出的固定权重。P62 不叠加该机制。 | [P46 结果](../../P46_mtp_k2_replication/reports/P46_generation_results.md) · [P48 判定](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) |
| P53/P54 | 旧方法增加周期关系预测。P62 的事件依赖用于选择监督顺序。 | [P53](../../P53_periodic_graph_relation_prediction/reports/P53_decision.md) · [P54](../../P54_incremental_periodic_relation/reports/P54_decision.md) |
| P57 | GA-SRM 工程检测通过，但实际候选后来停止。P62 改排列以减少有效依赖距离，保留原主干。 | [工程阶段](../../P57_grammar_addressed_ssm_memory/reports/P57A_decision.md) |
| P60/P61-C | 改遮蔽去噪与采样约束的路线停止。P61-C 实际预算新增 A0/A4/A5=245/208/157。P62 改训练数据顺序与目标。 | [P60](../../P60_structure_aware_discrete_diffusion/reports/P60_decision.md) · [P61-C](../../P61C_structure_constrained_joint_denoising/reports/P61C_decision.md) |

## P29 的可比范围

【已直接核查】P20 的来源生成器是策略 4 的 structure2randomSLICES。核查中按元素对齐节点、同步端点编号，比较边多重集，边反向时取负平移向量，记录重编号和边排序。源码证据支持等价边方向变化引起的坐标标签符号改变。没有证据显示实验主动扫描不同整数晶胞基底。P29 还逐候选检查原生词表、周期图 witness、训练/验证边界、首尾视图等长、双向几何匹配和跨组匹配，隔离 11 对非传递几何异常，1,734/1,847 组有准入替代视图。

【已直接核查】相对规范序列训练，P29 A2 替代视图 NLL 4.78098→2.34810 nat/token，规范 NLL 1.49567→1.67220。C2 合理唯一 21/24→14/24，配对差 −29.17 pp [−50.00,−8.33]，C0 同为 2/24。动态相对固定随机的正向 C2 点差 3/24，其区间跨零。其它属性、多样性与终态指标使用原报告口径。P62-A1 使用固定节点声明的完整边事件重排，是窄等价操作。P62-B1/B2/B3 共同使用这一批 view，目标消融单独识别。

【已直接核查】P46 合并三训练种子，K2 对等曝光 MLE 的 C2 合理唯一 +9.67 pp [4.64,14.69]，C0 −4.20 pp [−8.94,0.54]，近似等活跃时间 C2 +8.80 pp [1.63,15.97]。对冻结 M0 的 C2 训练集外合理唯一 −8.67 pp [−16.21,−1.13]。K2 整体为 INCONCLUSIVE。P48 W3 当前只作外部配置参照。

[原随机源码](../../P20_multiview_contrastive_cpu/src/views.py) · [认证与历史隔离](../../P29_serialization_cfg/data/view_lock.json)
""")


def upstream():
    u=read('literature/upstream_identities.json')
    rows=[(a,x['commit'],x['license'] or '同级许可文件未核查到',x['probe']) for a,x in u.items()]
    table=tb(('仓库','固定提交','许可','机制测试'),rows)
    md('P62_source_code_audit','四个官方仓库与 CPU 机制级复现',f"""
{table}

- **AutoGraph** 的 Cython sample_sent 与 reconstruct_graph_from_sent 在原始 ndarray 及 nx 同构夹具实际回环通过。作者使用带邻域的随机轨迹（SENT），论文 Section 4.4 比较 SET/SENT 在 Planar 的验证 loss 和 VUN，另做采样 top-k 消融。它的公用去自环、去孤立点及 coalesce 不能直接用来重写带平移多重边的 SLICES。P62 复用完整边及局部邻域遍历的原则。[论文与消融](https://arxiv.org/html/2502.02216v3#S4.SS4) · [官方 wrapper](../official_repositories/AutoGraph/autograph/datamodules/data/sent_utils_wrapper.py)
- **G2PT** 的原始 bfs_with_all_edges 在含环及弦的夹具保留所有普通图边一次。源码同文件 randperm_node、to_seq_by_bfs、to_seq_by_degree 管理节点重编号和边次序。该过程将普通分子节点/边记录变成 next-token 目标，在分子生成上使用训练后自回归模型。P62 把 BFS 的搜索单位变为 SLICES 边事件并固定原有声明。[论文](https://arxiv.org/abs/2501.01073) · [官方 BFS 源码](../official_repositories/G2PT/datasets_utils.py:265)
- **Order Matters** 的原公式片段在双结构两顺序夹具准确返回 ELBO。官方 train.py 第 135 行扣除重复排列的 log multiplicity，第 145 行计算 log joint 对 log proposal 的差的期望。helper.py 的 sample_legal_perm 与 compute_repetition 分别体现可行排列提议及重复数估计。P62 使用去重后的显式有限字符串列表。[ICML 原文](https://proceedings.mlr.press/v139/chen21j.html) · [官方训练](../official_repositories/graph-generation-vi/train.py:135)
- **Graph Generation MLE** 公开的 _statistic 在可枚举分布精确返回 log mean exp(log joint−log proposal)，训练通过可学习排序提议和变分目标。发布仓库根目录未发现许可文件，P62 的训练代码独立实现数学目标。[JMLR 原文](https://jmlr.org/papers/v24/22-0337.html) · [官方估计器](../official_repositories/Graph-Generation-MLE/metrics/likelihood.py:45)

【已直接核查】测试覆盖抽象图和合成概率夹具。AutoGraph 首次缺 Cython，独立目录补充固定 wheel。第二次测试包装器误把返回的序列和映射当一个数组，按公开函数签名拆开后通过。完整官方训练或论文性能复现超出本阶段执行范围。[机制测试](../logs/upstream_cpu_final.log) · [原仓库身份账](../literature/upstream_identities.json)
""")
    md('P62_related_work_novelty_matrix','相关工作与可主张的新增部分',"""
| 已有机制 | 已核查的实质 | 与 P62 的新增边界 |
| --- | --- | --- |
| AutoGraph / G2PT | 随机轨迹嵌入、BFS 或度数图序列、AR 生成 | SLICES 已声明节点与周期事件约束下的局部目标和统一 C0/C2 的消融。 |
| GraphRNN / GraphGen | BFS 缩小有效节点上下文、最小 DFS 编码规范化 | 本次既不重新编号节点，也不改图表示格式；目标是共享节点的完整周期边事件平均位置差。 |
| Cuthill–McKee / RCM | 用排序降低矩阵带宽及相关 profile | 本次目标是线性排列平均绝对距离，优化器是有界的相邻交换，未把标准 RCM 改名。 |
| Latent Sort | 学习排序，按表示空间改善序列压缩与图生成 | P62 单纯优化输入图事件，零参数，严格不读取推理目标。 |
| CGTransformer | ESG 用周期商图的重心嵌入和拓扑信息改变原子排序与晶体序列。 | TLS 只对既有 SLICES 的周期边发生顺序优化，保留节点、格基和原模型。宽泛的「晶体拓扑排序」已有直接先例。 |
| Order Matters / Graph Generation MLE | 排列隐变量、变分排序和重要性似然估计。 | 显式固定有限同构证书集，比较逐视图平均 CE 与结构概率和，同曝光、同视图。未引入推断网络或全阶等价类计数。 |

【由数据推断】相邻交换、遍历、LogSumExp 及等价隐变量均已有先例。P62 的候选贡献集中在固定周期边语义的可比适配和真实结构级收益证据。没有实证生成增量时，数学和工程成立只能归档为受控研究。

[GraphRNN](https://arxiv.org/abs/1802.08773) · [GraphGen](https://arxiv.org/abs/2001.08184) · [Cuthill–McKee](https://doi.org/10.1145/800195.805928) · [Latent Sort](https://arxiv.org/abs/2305.15562) · [CGTransformer](https://arxiv.org/abs/2611.18303)
""")


def cpu_data():
    d=read('manifests/data_lock.json')
    rows=[]
    for phase,method in d['metrics'].items():
        for a,v in method.items():
            rows.append((phase,a,round(v['J'],4),round(v['max_gap'],3),round(v['mean_token_gap'],4),
                         round(v['mean_node_event_gap'],4),round(v['mean_node_reference'],4),
                         round(v['max_node_reference'],4),v['no_dependencies'],v['c2_accept_changed']))
    table=tb(('划分','排序','事件 J','最大间距均值','Token 间距','同节点相邻事件间距','声明→端点均距','声明→端点最大距均值','无依赖对','C2 变化'),rows)
    md('P62_dataset_and_model_freeze','固定数据、条件、共同初始化及参考',
       f"""
【已直接核查】P27 监督训练 1,847、验证 238、历史测试 238，均从冻结 A 清单读取。所有 view 同组，精确同格基固定声明的边事件轨道无跨划分冲突。继承 P26/P27 的几何隔离，原 P17 祖先监督训练 1,903 个进入保守新颖参考。本轮没有启用 B 外部训练。历史验证条件驱动新随机请求，不称作全新材料测试集。

初始化来自 P17 形成能 Seed42 M1，SHA256 {d['start_sha']}。原 Transformer 全 51,370,496 参数，16 层、hidden 512、183 词、415 上下文，形成能条件及晶系条件全部相同。训练随机 Seed62 与继承 checkpoint 训练种子分开。固定 C0 是 P28 首 EOS 截断，C2 是 P30，不读取目标图。周期属性代理是 P0 的同一结构后端。

[封存数据及 SHA](../manifests/data_lock.json) · [固定训练/验证视图](../equivalent_views/) · [跨划分记录](../metrics/split_collisions.json)
""")
    md('P62A_serialization_algorithm','TLS 固定声明下的事件线性排列',"""
P43 原 parser 产生各事件半开跨度。边事件为带身份的 (U,V,周期标签)，在事件图中若共享一个节点则相邻。此图只服务计分，输出保留所有带标签的原边、自环以及平行边。A2 BFS/DFS 在事件图遍历所有分量，起点和邻居按完整 Token 元组和原始序号字典序确定。开发集优先最小 C2 不接受数，再最小 J，选 BFS。

TLS 在 A2 上迭代至多 8 次交替方向完整扫描。相邻事件 a,b 的边权变化只来自它们与其他事件的邻接边，a↔b 的关联距离固定。计算 abs(pos(a)−pos(v)) 的增量，只有整数总距离严格下降才交换，扫描零成功即停。每条最多尝试 8(m−1) 次。TLS 无属性标签或随机调参，增量复杂度 O(度(a)+度(b))。随机对照使用基于 Group ID 的 SHA256 派生种子，对同值事件重试至多 12 次。原图只服务训练预处理，自回归生成沿用共同 decoder。

[实现](../src/serialize62.py) · [排序前后完整序列](../serialization/)
""")
    md('P62A_periodic_graph_equivalence','保留节点和周期边的认证',"""
【已直接核查】逐视图由冻结 P43 解析器 round-trip。声明、晶系前缀、BOS/EOS 同一，所有有向端点、周期平移整数和边多重性按 Token 元组 Counter 严格相等。编号与格基固定，因此是同标签周期商图的恒等映射，既不把翻转边的符号消掉，也不把重复、自环、平行边消掉。认证针对 SLICES 表示。CIF 重构依照统一后端检查，几何求解的同轨迹等价不从图证书推出。

缺 P43 已保存的 A_test 事件文件，初次读入失败保留。按冻结 P27 原始 A_test CSV 使用同一 parser 逐条获得了审计事件。测试集不参与选择 BFS 或 τ。训练与验证中两条独立字符串覆盖 1,847/1,847 和 238/238。单视图合同实现为 MLE，预留重复访问只匹配算力。

[证书细节](../serialization/) · [初次错误](../logs/build_and_certify.log) · [实际认证](../logs/build_and_certify_retry.log)
""")
    md('P62A_locality_analysis','离线局部性与声明距离',f"""
【已直接核查】开发选定 {d['traversal']}，对照数据含所有组。无依赖对情况单独列出，不参与均值。优化的主要量是共享节点事件间距，声明到引用距离为独立检查。

{table}

[逐组证据](../serialization/) · [相同语料上的校验汇总](../manifests/data_lock.json)
""")
    vals=[(phase,a,s['c2_fail'],s['c2_accept_changed']) for phase,rows in d['metrics'].items() for a,s in rows.items()]
    md('P62A_c2_compatibility','冻结 C2 逐 Token 接受情况',
      tb(('划分','排序','拒绝组','相对原顺序接受变化'),vals)+"""

【已直接核查】所有 view 均以真实剩余 415−i 预算检查，从每个状态调用 P30 原 Masks.allowed_ids。EOS 位置严格保留。认证使用完整已知训练视图，生成时 C2 并不提前接收图。所有替代行保留，包括任何拒绝时的位置和阶段账。[回放代码](../src/serialize62.py)
""")
    md('P62B_marginal_likelihood_math','有限认证视图上的概率目标',r"""
设不同合法字符串为 $s_k$，完整序列负对数似然记作 `ell_k = -sum_t log p(s_kt | s_k,<t, c)`，包含实际 EOS。均匀多视图 MLE 取 mean(ell)，EML 取 `-tau logmeanexp(-ell/tau)`。τ=1 的 LogMeanExp 和有限集合 event mass 的负对数只差与 θ 无关的 log K。τ≠1 是温度化目标，趋于 τ→∞ 时变为均匀 MLE。梯度系数是 softmax(-ell/τ)，按组求导后才以有效 Token 总量统一归一化。

枚举未覆盖的观点、图自同构和排序提议会改变全等价类概率。P62 避免重复字符串导致的质量重复计数，K=1 回退相同字符串 MLE。固定视图概率和只描述这组认证字符串。温度倍率基于初始化 checkpoint 在开发集上的完整 NLL 差，而所有生成采样设置独立冻结。

[损失源码](../src/loss62.py) · [概率合同](../reports/P62_preregistered_analysis.md)
""")
    md('P62B_loss_implementation','损失与同一装批原则',"""
A0/B0 用原始字符串，两位相同访问。A1/B1、B2、B3 读取同一对原始＋随机等价字符串。同一个 Group Schedule、共同初始化及随机种子只改变损失。A2/A3 分别重复 BFS 和相邻交换结果作为长度和视图曝光控制。K=1 只代表一个事件，若以 dropout 重复计算两次，则对两个同一序列估计量求均值。显式 padding label −100，组内分母为两个路径长度的均值，组间按有效 Token 权重合并。同元组 stable min anchor 避免绝对 NLL 较大导致下溢。

[损失代码](../src/loss62.py) · [装批源码](../src/train62.py) · [共享批次](../manifests/schedule.npy)
""")
    md('P62B_gradient_equivalence','训练目标的数学和 CPU/GPU 工程门',"""
【已直接核查】原概率参考、解析梯度、K=1 回退、τ=1、τ→∞、极端 NLL、重复视图、EOS、Padding，以及按共同总分母梯度累积等价均由 CPU 测试覆盖。排序增量在随机事件图单调且保持边身份。第五项专门模拟 90 秒机制的短时间版本，超时子 worker 被清除，下一任务由新 worker 正常结算。正式配置无分批梯度累积，因为 batch32 直接装入。GPU 24 更新前测实际观测有限梯度、参数更新、权重严格重载和因果前缀检查。这里只验证模型权重恢复，训练器 Optimizer/RNG 的整状态断点恢复尚无证据。

[5 项测试结果](../logs/cpu_all_checks.log) · [概率单测](../tests/test_p62.py) · [CPU timeout 单测](../tests/test_watchdog62.py) · [基准记录](../metrics/)
""")


def val_stat(raw,tau):
    slots=[s for r in raw for s in r['detail']]
    canon=[r['detail'][0] for r in raw]
    vals=np.array([[s['nll'] for s in r['detail']] for r in raw if len(r['detail'])==2])
    gaps=np.abs(vals[:,0]-vals[:,1])
    mass=np.logaddexp(-vals[:,0],-vals[:,1])
    a=0.5*np.tanh(gaps/(2*tau))+.5
    b=1-a
    entropy=-a*np.log(a)-b*np.log(b,out=np.zeros_like(b),where=b>0)
    score=lambda s,k,n:sum(r[k] for r in s)/sum(r[n] for r in s)
    return dict(avg_nll=score(slots,'nll','tokens'),canon_nll=score(canon,'nll','tokens'),
        top1=score(slots,'correct','tokens'),UV=score(slots,'uv_hit','uv_n'),
        edge=score(slots,'triplet_hit','triplet_n'),ref=score(slots,'long_hit','long_n'),
        eos=sum(r['eos_hit'] for r in slots)/len(slots),sum_view_log_nll=float(-mass.mean()),
        gap=float(np.median(gaps)),better=float(vals.min(1).mean()),worse=float(vals.max(1).mean()),
        ess=float((1/(a*a+b*b)).mean()),maxw=float(a.mean()),H=float(entropy.mean()),strong=float((a>.95).mean()),
        canonical_winner=float((vals[:,0]<vals[:,1]).mean()),tie=float((vals[:,0]==vals[:,1]).mean()),
        corr_length_gap=float(np.corrcoef(gaps,[r['detail'][0]['tokens'] for r in raw if len(r['detail'])==2])[0,1]))


def training():
    p=read('configs/formal_lock.json')
    n=p['updates']
    curves={}
    vals=[]
    equal=[]
    collapse=[]
    exp=[]
    by_group={}
    for arm in ARMS:
        stat=read(f'metrics/train_{arm}.json')
        exp.append((arm,stat['updates'],stat['cumulative']['crystal_groups'],stat['cumulative']['input_valid'],
                    stat['cumulative']['input_padded'],f"{stat['cumulative']['step_s']:.3f}",
                    f"{stat['peak_allocated']/2**30:.3f}",stat['physical']))
        curves[arm]={}
        by_group[arm]={}
        for step in [0,*[i*n//4 for i in range(1,5)]]:
            dat=read(f'checkpoints/{arm}/step_{step:04d}/validation.json')
            score=val_stat(dat,1. if arm!='B3' else p['tau'])
            curves[arm][step]=score
            if step in (0,n):
                vals.append((arm,step,*[f"{score[k]:.5f}" for k in ('canon_nll','avg_nll','top1','UV','edge','ref','eos','sum_view_log_nll')]))
            if arm in ('A0','A1','B2','B3'):
                post=val_stat(dat,1.)
                opt=score if arm in ('B2','B3') else dict(maxw=.5,H=math.log(2),ess=2.,strong=0)
                whole=[]
                for item in dat:
                    seq=[z['nll'] for z in item['detail']]
                    a=np.asarray(seq)
                    def normalized(tau):
                        if tau is None:
                            return np.repeat(1/len(a),len(a)).tolist()
                        mix=np.exp((a.min()-a)/tau)
                        return (mix/mix.sum()).tolist()
                    whole.append(dict(group=item['group'],nll=seq,probability_weight=normalized(1.),
                       optimization_weight=normalized(1. if arm=='B2' else p['tau'] if arm=='B3' else None)))
                by_group[arm][step]=whole
                collapse.append((arm,step,f"{score['gap']:.2f}",f"{post['maxw']:.4f}",f"{post['strong']:.3f}",
                                 f"{opt['maxw']:.4f}",f"{opt['ess']:.4f}",f"{opt['H']:.4f}",f"{opt['strong']:.3f}",
                                 f"{score['better']:.2f}",f"{score['worse']:.2f}",f"{score['corr_length_gap']:.4f}",f"{post['canonical_winner']:.4f}"))
        z=stat['equal']
        matched=val_stat(read(f"checkpoints/{arm}/{z['label']}/validation.json"),1.) if z else None
        equal.append((arm,z['step'] if z else '未达到',f"{z['active_s']:.5f}" if z else '未达到',
                      f"{100*(z['active_s']/p['equal_active_s']-1):.4f}%" if z else '未达到',
                      f"{matched['canon_nll']:.5f}" if matched else '未核查',f"{matched['avg_nll']:.5f}" if matched else '未核查'))
    assert len(set(tuple(x[1:5]) for x in exp))==1
    write('metrics/validation_view_weights.json',by_group)
    write('metrics/training_summary.json',dict(curves=curves,exposure=exp,clock=equal,view_collapse=collapse))
    md('P62_training_configuration','六臂冻结配置',
       f"""
【已直接核查】GPU 测速支持六臂各 {n} 更新。采用相同 MatterGPT 初始化、Seed62、批次、监督长度、AdamW fused lr=0.0001、β=(0.9,0.95)、矩阵权重衰减 0.1、全局梯度剪裁 1，warmup 0，BF16 autocast、FP32 权重。每批 16 结构组，每组两计算槽，合计 32 个序列。第 0%、25%、50%、75%、100% 权重保存。主比较固定末步。温度 τ={p['tau']} 由开发集的初始化视图差计算。

[正式冻结](../configs/formal_lock.json) · [执行源码](../src/train62.py) · [GPU 摸底](../metrics/)
""")
    md('P62_training_curves','共同验证集 H1、端点和有限质量',
       tb(('臂','步','原序列 NLL','多视图 NLL','Top1','UV 准确','整边正确','远引用正确','EOS 正确','有限集合负 log mass'),vals)+"""

【已直接核查】所有模型以同一组原始＋随机视图、teacher forcing、真实 EOS，不用各自的目标顺序作可比条件。长引用定义起点到端点相距至少 96 Token。中间四分点、训练损失、优势视图率等完整落盘。最终生成由冻结终点驱动。

[所有验证曲线](../metrics/training_summary.json) · [里程碑明细](../checkpoints/) · [逐步训练日志](../logs/)
""")
    md('P62_equal_exposure_comparison','组、真实词元、padding 和更新曝光',tb(
       ('臂','更新','组访问','真实 Token','padded Token','活跃同步秒','峰值 GiB allocated','物理卡'),exp)+"""

【已直接核查】六个主要实验臂的更新次数、晶体访问数、真实和补齐词元数全相等。两个同一序列访问不算两个独立晶体。K2/W3/冻结权重的训练曝光不相同，分别解释为外部基线。[逐批证据](../logs/)
""")
    md('P62_equal_training_time','共同活跃时间的独立快照',
       f"""
GPU 共享背景。下面的「活跃秒」为同步训练 step 从入批准备到更新末的总和，排除验证、保存和候选重构。共同目标 {p['equal_active_s']:.6f}s。计时估计不同物理卡的计算表现受共享负载影响。同时间快照走共同验证，端到端主比较使用同曝光末步。

{tb(('臂','跨越步','活跃秒','相对差','原序列 NLL','多视图 NLL'),equal)}

[快照身份](../metrics/training_summary.json)
""")
    md('P62B_view_collapse_analysis','视图训练权重与模型质量集中诊断',"""
权重有两个口径。固定 τ=1 的概率质量反映模型在当前认证组里的相对分布。训练梯度权重对 MLE 恒均匀，对 B2 用 τ=1，对 B3 使用校准温度。max>0.95 比例定义为集中。ESS 与熵仅对 K=2 组计算。最后两列比较容易与困难视图的完整 NLL，相同组两个序列长度逐位相等。长度与间隙的相关属于跨组描述，不代表长度偏置的因果证据。

"""+tb(('臂','步','NLL 间隙中位','概率 max','概率集中率','训练 max','ESS','训练熵','训练集中率','更好 NLL','更差 NLL','间隙与长度 r','原始视图概率占优比例'),collapse)+"""

【已直接核查】验证组的每个视图概率权重和训练目标权重单独保存。更新日志保留训练批统计，逐梯度更新的单视图向量未落盘。生成侧结构多样性单列。 [逐组权重](../metrics/validation_view_weights.json)
""")


if __name__=='__main__':
    historical()
    upstream()
    cpu_data()
    training()
