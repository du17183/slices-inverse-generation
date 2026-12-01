"""Write the final evidence narrative after confirmatory endpoints are frozen."""
from statistics import mean

from p64 import H,P63,SEEDS,read,write
from report_develop64 import report
from result_reports63 import val,band,md_table


def finish(hist,dev,response,means,mux,selected,decision,reason,gates,deployment,layer,used,cpu,core,front,entries):
    c=means['A5:C2']; f=means['A0:C2']; k=means['A2:C2']
    a5f=mux['A5-A0:C2']
    ctr=lambda cmp:(f"{mux[f'A5-{cmp}:C2']['novel']['delta']:+.2f} pp，居中 95% "+
                    band(mux[f'A5-{cmp}:C2']['novel']['centered95']))
    p0=read('metrics/proxy_gate.json')
    pref=read('metrics/prefix_distribution.json')
    phase={a:[x for x in hist if x['arm']==a and x['decoder']=='C2'] for a in ('A1','A2','A3','A5','A6')}
    f0=phase['A1'][0]['novel']
    details=[(name,x[1]['novel'],x[-1]['novel'],x[0]['matched'],x[-1]['matched'],x[0]['hits'],x[-1]['hits'])
             for name,x in phase.items()]
    avg_slope={a:mean(r['slope'] for r in response if r['arm']==a) for a in ('F','M','K')}
    tplot=md_table(['臂','Step250库外 %','Step2000库外 %','起点匹配 %','末步匹配 %','起点命中 %','末步命中 %'],
                    [[r[0],*[val(v,1) for v in r[1:]]] for r in details])
    stages=read('manifests/development_gate.json')
    stat=mux['A5-A0:C2']
    rescue=[mux[f'A5-A{x}:C2']['novel']['delta'] for x in (1,2)]
    prefix_m=lambda arm,mode,key:mean(pref[f'{s}:{arm}:2000']['prob'][mode]['all'][key] for s in SEEDS)
    mechanism=[
        ['训练时间','固定 101 诊断 Step0/250/2000，独立确认 A3 与 A5','观察到早期退化和晚期差距，训练步数干预仍缺反事实'],
        ['过度集中',f"冻结 raw 熵 {pref['start']['prob']['raw']['all']['entropy']:.3f}，MLE {prefix_m('A1','raw','entropy'):.3f}，K2 {prefix_m('A6','raw','entropy'):.3f}",'固定前缀变化，完整生成分布需用端点判断'],
        ['结构复现','训练匹配和重复与分母一起报告','相关证据，独立原因未分离'],
        ['属性与结构',f"条件斜率 F/M/K {avg_slope['F']:.3f}/{avg_slope['M']:.3f}/{avg_slope['K']:.3f}，三目标代理门 {p0['passed']}",'仅观察代理折中'],
        ['温度','固定权重 0.72/0.90/1.08 开发及独立 A4','温度是匹配的强对照，离线熵无法单独解释整体结果'],
        ['全局参数偏移','标准 WiSE-FT 0、.25、.5、.75、1 及两端逐位校验','机制验证通过，性能由正式门判断'],
        ['参数组','两个功能组的实际恢复，跨三个来源，比冻结/全量微调','LDWI '+layer],
    ]
    report('finetuning_degradation_analysis',f"""# 微调退化与机制证据

P63 旧确认队列的末步差距在本轮保持独立归档。时间曲线使用 Seed101 的同一诊断 cohort，冻结起点 C2 库外 {f0:.1f}%。新增 Step250 填补快照。相同诊断样本随步数变化，阈值外 C0 轨迹点留空。

{tplot}

{md_table(['机制','证据','边界'],mechanism)}

在固定前缀，报告条件掩码之前和合法集合内的 KL。晶体重复、训练引用、概率位移和条件响应都提供不同观测。当前无训练超参或数据量反事实，不能从这些观察区分窄数据、步数、学习率或灾难性遗忘中的独立贡献。K2 比 MLE 更接近冻结的 C2 结构结果，应以观察的匹配率和轨迹描述，不由此归因于主辅梯度的某个分量。[训练时间轨迹](P64_checkpoint_trajectory.md) · [概率](P64_probability_distribution_shift.md)
""")
    report('P65_training_plan',f"""# P65 独立训练预案

P64 判定 **{decision}**。标准 WiSE-FT 作为不训练的比较。当前仅预案。严格隔离下一轮数据、训练 Seed 和生成请求，是否执行由 P64 门决定。

- 标准 L2-SP 为 L_MLE + λ‖θ−θ₀‖²，训练时以固定初始主干为中心。
- K2+L2-SP 增加 β L_MTP，只约束实际共享主干，额外随机初始化的 K2 层单独统计。
- 分层正则各组使用 λg，须先通过模块恢复与匹配范数对照。当前分层准入 {layer}。
- 冻结权重、普通 MLE、标准 K2、L2-SP、K2+L2-SP、分层保持训练、WiSE-FT 为预案对照。先等曝光，再报告等时与绝对成本。
- 按既有三级样本量协议备案独立条件和失败规则。代理口径未跨目标闭合时，结构主指标按可测范围解释。

[算法来源](P64_source_code_audit.md) · [正式门](P64_preregistered_analysis.md)
""")
    q0=prefix_m('A1','raw','kl')
    qk=prefix_m('A6','raw','kl')
    e0=means['A5:C0']; ebase=means['A0:C0']
    evidence=[
        f'在同一诊断请求中观察到结构复现和去重产出的变化，固定前缀 MLE/K2 末步 raw KL 分别 {q0:.4f}/{qk:.4f}。当前设计未分离数据宽度、学习率和灾难性遗忘。',
        'Seed101 固定面板 Step250 各臂库外为 '+ '、'.join(f'{a} {phase[a][1]["novel"]:.1f}%' for a in phase)+f'，起点 {f0:.1f}%。这给出与首个恢复快照对应的时间范围。',
        '同一面板起点与末步的匹配率分别见机制表。C2 的匹配与生成重复独立记录。',
        f"三目标代理平均响应斜率冻结/MLE/K2 为 {avg_slope['F']:.3f}/{avg_slope['M']:.3f}/{avg_slope['K']:.3f}，评价门 {p0['passed']}。单目标命中与模型对条件的响应分开判断。",
        f'正式 C2 下 K2 库外 {k["novel"]:.2f}%，MLE {means["A1:C2"]["novel"]:.2f}%，冻结 {f["novel"]:.2f}%。匹配率、轨迹和 KL 提供关联证据。',
        f"开发固定 {stages['selected_early']}。正式 A5 相对 A3 库外差 {ctr('A3')}。",
        f'相对 MLE/K2 的库外产出差为 {rescue[0]:+.2f}/{rescue[1]:+.2f} pp。冻结基线对比单列。',
        f"开发选定 {stages['selected_global']}。三个来源和五个 α 的折中曲线保留，正式只确认预先选定的内部 α。",
        f"相对冻结 C2 库外 {ctr('A0')}，C0 差 {e0['novel']-ebase['novel']:+.2f} pp。",
        f"相对标准 K2 C2 库外 {ctr('A2')}。同时报告代理联合端点。",
        f"开发固定 {stages['selected_temperature']}，正式 A5 相对 A4 库外 {ctr('A4')}。独立命中对照在完整报告。",
        '显式属性投影与其余参数的模块恢复结果已保存。通过分层门须满足三源同向和代理可用条件。',
        f'分层准入 {layer}。未执行的分层整体端点记为未测。',
        '任务向量范数匹配已核算。若无分层候选进入确认，幅度混淆仍未经端点检验。',
        f"库外产出对冻结差 {a5f['novel']['delta']:+.2f} pp，结构路线通过 {gates['structure']['pass_']}。",
        f"全请求代理命中对冻结差 {a5f['hits']['delta']:+.2f} pp，居中 95% {band(a5f['hits']['centered95'])}。",
        f"联合产出差 {a5f['joint']['delta']:+.2f} pp，居中族区间 {band(a5f['joint']['centered975'])}，逆向路线通过 {gates['inverse']['pass_']}。",
        f"等规模配对几何保留比 {a5f['geometry']['ratio']:.4f}，门槛 0.95。共同代理误差差 {a5f['proxy']['mean']:+.5f}。",
        f"有限候选的正式 Pareto 集含 {', '.join(front['formal'])}。用两个预注册路线核对实际优势。",
        '按 P64 判定放行后才申请 L2-SP，完整对照见 P65 预案。',
        'K2+分层参数保持须先获得模块功能差异证据，以及对全局与范数匹配的独立增量。',
        f'当前论文证据等级为 {decision}。标准 WiSE-FT 作为机制适配和消融。独立算法贡献取决于机制与真实生成端点。',
    ]
    report('final_decision',f"""# P64-DPFT · {decision}

{reason}

{core}

| 路线 | 实际幅度 | 请求区间 | 质量护栏 | 属性门 | 简单对照 | 结论 |
|---|---|---|---|---|---|---|
| 逆向 | {gates['inverse']['effect_ok']} | {gates['inverse']['ci_ok']} | {gates['inverse']['guard_ok']} | {p0['passed']} | {deployment['inverse']} | {gates['inverse']['pass_']} |
| 结构 | {gates['structure']['effect_ok']} | {gates['structure']['ci_ok']} | {gates['structure']['guard_ok']} | 独立次要 | {deployment['structure']} | {gates['structure']['pass_']} |

## 22 项结论

"""+'\n'.join(f'{i}. {x}' for i,x in enumerate(evidence,1))+f"""

使用 {used/3600:.6f} GPU·h。完成 {cpu['develop']['n']} 条开发及轨迹补充请求、{cpu['formal']['n']} 条独立正式请求。三个独立微调权重来源已参与本轮选择。结果适用两个冻结采样器和同一个参考库。属性为形成能代理。

[完整生成结果](P64_generation_results.md) · [机制](P64_finetuning_degradation_analysis.md) · [等算力和耗时](P64_compute_efficiency.md) · [P65 预案](P64_P65_training_plan.md)
""")
    q=read('metrics/final_decision.json')
    q.update(gpu_h=used/3600,formal_n=cpu['formal']['n'],development_n=cpu['develop']['n'],selected=selected,
       delta_c2_novel=a5f['novel'],delta_joint=a5f['joint'],delta_hits=a5f['hits'],
       early_novel=mux['A5-A3:C2']['novel']['delta'],temperature_novel=mux['A5-A4:C2']['novel']['delta'],
       versus_mle=rescue[0],versus_k2=rescue[1],novel_c0_delta=e0['novel']-ebase['novel'],
       condition_slopes=avg_slope,n_reconstruct_timeout=sum(x['by_status'].get('WATCHDOG_TIMEOUT',0) for x in cpu.values()))
    write('metrics/final_decision.json',q)
    (H/'README.md').write_text(f"""# P64-DPFT · {decision}

{reason}

全局 WiSE-FT 开发选择 {stages['selected_global']}，早停 {stages['selected_early']}，温度 {stages['selected_temperature']}。C2 对冻结的库外差 {a5f['novel']['delta']:+.2f} pp，代理联合差 {a5f['joint']['delta']:+.2f} pp。累计 {used/3600:.6f} GPU·h。

[最终报告](reports/P64_final_decision.md) · [正式端点和区间](reports/P64_generation_results.md) · [指标 CSV](reports/P64_experiment_summary.csv) · [阶段轨迹](reports/P64_checkpoint_trajectory.md) · [折中图](figures/tradeoffs.pdf) · [SHA256](SHA256SUMS)
""")
    from figure64 import figures
    figures()
    print(decision, f"GPU·h {used/3600:.6f}",f"formal {cpu['formal']['n']}", flush=True)
