"""Render the P63 decision and keep the P64 design out of the execution queue."""
from statistics import mean

from entry_reports63 import report
from p63 import H,TRAIN_SEEDS,read,write
from result_reports63 import band,main as reports,md_table,pct,val


def main():
    panels,contrasts,gates,dyn,grad,formal,used,trained=reports()
    states={key:value['status'] for key,value in gates.items()}
    proceed=states['Replication']=='PASS' and states['Mechanism']=='PASS'
    if proceed and states['Deployment']=='PASS':
        decision='GO'
        reason='三道门均通过。支持把 EML 作为第二算法候选，下一阶段可申请独立联合训练。'
    elif proceed:
        decision='CONDITIONAL GO'
        reason='复现与机制通过，部署证据仍不足。可单独申请联合消融，论文先保留训练目标层面的证据。'
    elif states['Replication']=='FAIL' or states['Mechanism']=='FAIL':
        decision='STOP'
        reason='当前标准 EML 未取得预注册要求的复现或机制证据。P64 不放行。保留完整训练和负结果。'
    else:
        decision='INCONCLUSIVE'
        reason='现有证据无法确认预注册要求的收益或机制。P64 不放行。'
    note='预计下一阶段前重新冻结预算、随机种子和数据映射。' if proceed else '当前只有预案，执行入口未放行。'
    report('P64_execution_plan',f"""# P64 独立联合实验预案

现有 P63 判定 {decision}。{note}

| 臂 | 主任务 | 辅助任务 |
|---|---|---|
| MLE | 双 view 均值 MLE | 无 |
| EML | P63 标准有限边缘 NLL | 无 |
| K2 | 双 view 均值 MLE | K2 次 token |
| EML+K2 | P63 标准有限边缘 NLL | K2 次 token |

两种 K2 臂使用自然相同的原/替代视图与完全一致的辅助目标，才能估计主任务边缘化与辅助目标的交互。另保留 P46 原序标准 K2 和冻结 A0 作为部署外部参照。预案采用两视图等权辅助 loss，不反传软权重至辅助目标，不修改 C0/C2 和参考库。辅助项与主项各先按自身有效 token 归一化，系数继承标准 K2 1:1 的约定。训练初期在同一参数上比较共享主干梯度内积，再用等曝光和等活跃时间的端到端正式面板鉴别交互。未经独立预算和用户授权，不运行联合训练。

主要科学差分为 (EML+K2−K2)−(EML−MLE)。同一共同数据与 checkpoint，三个预先冻结 Seed，统一 C2 结构主指标、相同质量保护、C0 单报。记录完整训练时间和辅助头参数。不得根据 P63 或 P64 中间样本决定温度和最佳 checkpoint。
""")
    main_rows=[]
    qual=[]
    for r in formal:
        if r['decoder']=='C2':
            main_rows.append([r['seed'],r['arm'],pct(r['novel'],r['n'])])
        if r['arm'] in ('A0','A2','A3','A4','A5','A6'):
            qual.append([r['seed'],r['decoder'],r['arm'],pct(r['cif'],r['n']),pct(r['reasonable'],r['n']),
                pct(r['unique'],r['n']),pct(r['matched_requests'],r['n']),val(r['geometry_pair'],4),
                val(r['proxy_mae'],4),pct(r['hit'],r['n'])])
    c2=contrasts['A5-A2:C2']
    c0=contrasts['A5-A2:C0']
    e=[dyn[f'{s}:2000:validation'] for s in TRAIN_SEEDS]
    sw=[100*x['switch_vs_start'] for x in e]
    grad_max=max(g['A3']['all']['relative_l2'] for g in grad.values())
    min_cos=min(g['A3']['all']['cosine'] for g in grad.values())
    a5h=sum(r['wall_s'] for k,r in trained.items() if k.endswith(':A5'))/3600
    alltrain=sum(r['held_s'] for r in used['leases'] if r['phase']=='train')/3600
    ds0=panels['diagnostic_0000']['arms']['A0:C2']
    df=panels['diagnostic_2000']['arms']
    dx=panels['diagnostic_2000']['teacher_forced']
    by=lambda a,d='C2':contrasts[f'A5-{a}:{d}']
    explainer=lambda a: f"{by(a)['avg_pp']:+.2f} pp，条件 95% {band(by(a)['raw95'])}，Seed t(2) 95% {band(by(a)['seed_t95'])}"
    avgprop=c2['proxy_delta']
    a0=by('A0')
    comparisons=[]
    for a in ('A2','A3','A4','A1','A0','A6'):
        x=by(a)
        comparisons.append([a,' / '.join(val(s) for s in x['seed_pp']),val(x['avg_pp']),band(x['raw95']),
            band(x['seed_t95']),val(x['reasonable_diff_pp']),val(x['geometry_ratio'],4),val(x['proxy_delta'],5)])
    attrs='无法核查共同可评集' if avgprop is None else f'共同可评请求平均差 {avgprop:+.5f} eV/atom'
    f0=' / '.join(str(x['novel']) for x in (ds0,df['A1:C2'],df['A2:C2'],df['A3:C2'],df['A5:C2'],df['A6:C2']))
    match=' / '.join(str(x['matched_requests']) for x in (ds0,df['A1:C2'],df['A2:C2'],df['A3:C2'],df['A5:C2'],df['A6:C2']))
    ks=', '.join(f"{a} {q['kl_frozen_to_current']:.4f}" for a,q in dx.items())
    answer=[
        'P62 的封存计数与历史配对区间复算一致。结构输入倒序使 A1 改变 1 类。P62 只有一个训练 Seed。',
        '是。对两个已认证等长完整字符串做 τ=1 概率边缘化，CPU 损失与梯度逐位一致。',
        f"复现判定 {states['Replication']}。三个 Seed 的 A5−A2 C2 差为 "+'、'.join(f'{x:+.2f}' for x in c2['seed_pp'])+' pp。',
        '对多视图均值 MLE 的 C2 差为 '+explainer('A2')+'。',
        '对原序 MLE 的 C2 差为 '+explainer('A1')+'。',
        '对动态 Hard-Min 的 C2 差为 '+explainer('A3')+'。',
        '对 Fixed-Best 的 C2 差为 '+explainer('A4')+'。',
        '三个 A5 末步验证面板原序优胜率为 '+ '、'.join(f"{100*z['original']:.1f}%" for z in e)+
          '，平均 ESS 为 '+ '、'.join(f"{z['eff_views']:.5f}" for z in e)+'。',
        f'同参数梯度探针上，EML 与 Hard-Min 最小总体余弦 {min_cos:.9f}，最大相对 L2 {grad_max:.9f}。范围对应已锁定探针。',
        '从 Step 0 到 Step 2000 的验证胜者翻转比例为 '+ '、'.join(f'{x:.2f}%' for x in sw)+'。中间步翻转见权重报告。',
        f"独立机制门 {states['Mechanism']}，软边缘化的增量由 A3、A4、A1 三条预设对照共同约束。",
        'A5−A2 的训练结构匹配率差为 '+ '、'.join(f'{x:+.2f}' for x in c2['matching_delta_pp'])+' pp。参考范围是已审计训练库。',
        f"相对 A2 的等样本几何距离比 {val(c2['geometry_ratio'],4)}，护栏 0.90。其他对照见完整表。",
        '相对 A2 的'+attrs+'，护栏 +0.05。属性为形成能代理。',
        f"相对 A2 的 C0 主指标平均差 {c0['avg_pp']:+.2f} pp，条件区间 {band(c0['raw95'])}。C0 单列。",
        '相对 A2 的 C2 差为 '+explainer('A2')+'，全部失败计入 500 请求。',
        '对冻结 MatterGPT 的 C2 差为 '+explainer('A0')+'。',
        '对同起点、同主干曝光、同更新数 K2 的 C2 差为 '+explainer('A6')+'。等活跃时间小面板另列。',
        f'诊断组起点/A1/A2/A3/A5/A6 库外合理唯一数为 {f0}/100，训练匹配数为 {match}/100。仅 Seed 101 的开发诊断。',
        f'诊断末步固定上下文 KL(起点‖当前) 为 {ks}。是否减缓退化同时看新颖性与合格率轨迹。',
        f'三次 EML 训练任务累计 {a5h:.5f} GPU·h，18 次训练租约 {alltrain:.5f} GPU·h，含冒烟、生成合计 {used["total_gpu_h"]:.5f} GPU·h。',
        ('可另行申请 P64 联合消融。' if proceed else '不放行 P64 联合训练。'),
        reason,
    ]
    report('final_decision',f"""# P63 最终判定 · {decision}

{reason}

| 门 | 判定 |
|---|---|
| Replication | {states['Replication']} |
| Mechanism | {states['Mechanism']} |
| Deployment | {states['Deployment']} |

主终点为 C2 下训练集外合理唯一结构数除以全部 500 次请求。三次独立训练复用同一材料数据划分和初始化，使用独立的优化与生成 RNG。

"""+md_table(['对照','101 / 102 / 103 pp','均值 pp','请求组 CI','训练 Seed CI','合理率差 pp','几何比','代理 MAE 差'],comparisons)+"""

## 23 项证据结论

"""+'\n'.join(f'{i}. {x}' for i,x in enumerate(answer,1))+"""

## 交付索引

- [三 Seed 完整结果](P63_multiseed_summary.md) · [全部指标 CSV](P63_experiment_summary.csv)
- [逐 Seed 结果](P63_per_seed_generation_results.md) · [结构多样性](P63_diversity_novelty_analysis.md) · [形成能](P63_property_control.md)
- [视图概率](P63_view_probability_dynamics.md) · [硬选择](P63_hard_selection_equivalence.md) · [逐层梯度](P63_gradient_attribution.md)
- [分布变化](P63_finetuning_distribution_shift.md) · [等时间与耗时](P63_equal_compute_analysis.md)
- [复现门](P63_replication_decision.md) · [机制门](P63_mechanism_decision.md) · [部署门](P63_deployment_decision.md) · [P64 预案](P63_P64_execution_plan.md)
""")
    a6=by('A6')
    concise=dict(decision=decision,states=states,reason=reason,gpu_h=used['total_gpu_h'],
        seed_gains_pp=c2['seed_pp'],a2_c2=c2['avg_pp'],a2_c2_ci=c2['raw95'],a2_seed_t95=c2['seed_t95'],
        a2_c0=c0['avg_pp'],hard=by('A3')['avg_pp'],fixed=by('A4')['avg_pp'],frozen=a0['avg_pp'],
        k2=a6['avg_pp'],ess=[z['eff_views'] for z in e],sw=sw,cosine=min_cos,relative_l2=grad_max)
    write('metrics/final_decision.json',concise)
    (H/'README.md').write_text(f"""# P63 · 标准 EML 三 Seed 独立复验

**{decision}**。{reason}

完成 18 次固定 2000 步训练、21,000 条正式双解码请求、4,200 条等活跃时间请求与 2,100 条独立中间诊断请求。持卡 {used['total_gpu_h']:.6f} GPU·h。三层结果为复现 {states['Replication']}、机制 {states['Mechanism']}、部署 {states['Deployment']}。C2 对多视图 MLE 的主终点平均变化为 {c2['avg_pp']:+.2f} pp。

[最终判定](reports/P63_final_decision.md) · [完整结果](reports/P63_multiseed_summary.md) · [逐样本规模汇总](reports/P63_experiment_summary.csv) · [前置封存](configs/formal.sha256) · [生成封存](configs/generation.sha256) · [树哈希](SHA256SUMS)
""")
    print(concise,flush=True)


if __name__=='__main__':
    main()
