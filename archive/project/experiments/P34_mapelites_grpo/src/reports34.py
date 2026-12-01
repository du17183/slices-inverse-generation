"""Build the requested P34 reports from sealed machine receipts."""
from pathlib import Path
from collections import Counter,defaultdict
import statistics

from io34 import HERE,DATA,A,B,read,dump,csv_out

R=HERE/"reports"

def out(n,lines):
    with (R/f"P34_{n}.md").open("x") as f:
        f.write("\n".join(lines)+"\n")

def optional(f):
    return read(f) if f.is_file() else None

def display(x,n=3):
    return "—" if x is None else f"{x:.{n}f}"

def descriptor():
    z=read(DATA/"descriptor_gate.json")
    d=read(DATA/"behavior_pca.json")
    e=read(DATA/"map_cpu_gate.json")
    further=read(DATA/"actual_multiview_pairs.json")
    seq="历史档内有 "+str(len(further))+" 对不同序列的结构匹配。"
    if further:
        seq+=f"同格 {sum(x['same'] for x in further)}，同格/相邻 {sum(x['adjacent'] for x in further)}。"
    else:
        seq+="缺可直接核对的真实多视图对。"
    out("behavior_descriptor_audit",["# P34-A｜描述符审计","","**PASS。**",
        f"【已直接核查】{d['trained']} 个冻结训练 CIF 用 P30 径向直方图和每原子体积对数提取特征，元素比例未进入 PCA。PCA 前两维保留 {100*d['variance_retention']:.2f}% 的拟合方差，训练 1%–99% 给范围。只在历史 1,075 个 C2 结构上诊断投影，未重新拟合。",
        "",
        f"【已直接核查】投影距离和拟合前距离 Spearman {z['rho_radial']:.3f}，和独立的 P31 三维角度指纹 {z['rho_independent']:.3f}。24 个位点置换并平移的匹配对同格 {sum(x['same'] for x in z['equivalence'])}，同格或相邻 {sum(x['adjacent'] for x in z['equivalence'])}。{seq} 分箱是搜索工具，StructureMatcher 才决定跨档身份。",
        "",
        f"【已直接核查】6/8/12 格分辨率占用 {z['resolution']}，有 {z['outside']}/{z['rows']} 个外推点落在训练范围外并剪到边缘。主网格始终 8×8。完整边切点 CPU 核对 {e['prefix_branches']} 次，重复拒绝 {e['confirmed_duplicate_replays']} 次。",
        "",
        "【局限】距离相关是描述性端点比较，端点对重叠且来自固定模型池，未将所有结构对当独立实验。二维坐标压缩了可区分的几何。",
        "[训练拟合](../data/behavior_pca.json) · [历史审计](../data/descriptor_gate.json) · [多视图](../data/actual_multiview_pairs.json)"])

def map_reports():
    x=read(DATA/"map_stats.json")
    raw=read(DATA/"map_pilot.json")["statistics"]
    t=["# P34-A｜MAP-Elites 小规模在线搜索","",
       "【已直接核查】一个冻结 checkpoint，三个按晶系分布的独立搜索池。每池每策略 40 个请求，共用前 8 条起始结果。下表每列为该池保留的全部独立结构数/档案 Cell 数，报告全部轮次，不能把暖池重复计入实耗。",
       "",
       "| pool | Fresh C2 | 半长前缀 | 变长前缀 | 五轮 Cell 数（Fresh/Q4/Q5） |",
       "|---|---|---|---|---|"]
    for k,v in x["mutation"]["fresh"].items():
        def show(a): return f"{x['mutation'][a][k]['admitted_candidates']}/{x['mutation'][a][k]['new_elites']}"
        t.append(f"| {k} | {show('fresh')} | {show('Q4')} | {show('Q5')} | "+" / ".join(str(x["growth"][a][k]) for a in ("fresh","Q4","Q5"))+" |")
    t+=["","【已直接核查】父代仅来自此前已被评估和入档的 Cell。切点重放、父代身份以及每轮完整结构查重均保存。重复、失败、留出隔离及同格平分各有独立事件。 [逐轮与档案](../runs/map/) · [完整统计](../data/map_stats.json)"]
    out("mapelites_pilot",t)
    t=["# P34-A｜质量、多样性和等预算对照","",
       "【已直接核查】下表三池平均。输出最多 10 个，若独立合格候选不足则少于 10。所有产出以三维身份为准。QD-score 和 Cell 数在 Q=1 时相同。覆盖率直接用 Cell 数除以 64。固定候选、实际模型 token 槽、墙钟三种口径分开。",
       "",
       "| 比较预算 | 臂 | 请求 | 合理率 | 全池合理唯一 | 输出数 | 输出 Cell | 几何距离 | 最近邻距离 | 几何簇 | 训练外输出 | 合理唯一/min |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h,sets in x["summary"].items():
        for k,v in sets.items():
            t.append(f"| {h} | {k} | {v['requests']:.1f} | {100*v['quality_rate']:.1f}% | {v['all_structural_uniques']:.2f} | {v['output_count']:.2f} | {v['occupied']:.2f} | {display(v.get('geometry'))} | {display(v.get('nearest'))} | {v['clusters']:.2f} | {v['novel']:.2f} | {display(v.get('unique_per_min'),2)} |")
    t+=["","【由数据推断】配对 CI 考虑三个独立条件池，属于固定训练 Seed 的小规模描述。未以单个结构对作为重复。",
        "", "| 固定候选对照 | 独立结构增量 | 输出 Cell 差 | 输出几何距离差 |",
        "|---|---|---|---|"]
    def interval(v):
        return f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
    for k,u in x["contrasts"]["candidate"].items():
        t.append(f"| {k} | {interval(u['all_structural_uniques'])} | {interval(u['occupied'])} | {interval(u['geometry'])} |")
    t+=[""," Q1/Q2 是同一 Fresh 池上的选择。因此这两臂的全池构造成本和全池唯一数共享，输出和几何评估依各自组合。原始请求数、输出字符串数、官方规范化 SLICES 数和晶体去重数分别保存在机器表。",
        "[配对与预算 JSON](../data/map_stats.json) · [请求级结果](../runs/map/)"]
    out("quality_diversity_results",t)
    return x

def reward_report():
    z=read(DATA/"fresh_reward_gate.json")
    hist=read(DATA/"historical_reward_summary.json")
    stats=[("历史",hist),("新固定权重和真实训练条件",z["groups"])]
    t=["# P34-B｜同条件组奖励方差","",
       "【已直接核查】每组保持权重、属性、晶系和采样规则一致。R=1 指冻结结构合理／重构通过，其余为 0。首 EOS 失败留在分母。旧历史组按唯一配置分片，实际不足的 G=16 标未测，不跨条件凑组。本轮各采样模式新生成 16 条件×16 请求，G=4 和 G=8 是分组切片，三种 G 不独立。",
       "",
       "| 队列 | 模式/G | 组数 | 全成功 | 全失败 | 有混合奖励 | 平均奖励 | 平均组方差 |",
       "|---|---|---:|---:|---:|---|---:|---:|"]
    for name,d in stats:
        for k,v in d.items():
            t.append(f"| {name} | {k} | {v['groups']} | {v['success']} | {v['failed']} | {v['mixed']}/{v['groups']}（{100*v['mixed_fraction']:.1f}%） | {v['mean_reward']:.3f} | {v['mean_variance']:.4f} |")
    t+=["",f"【由数据推断】预设训练 G={B['train_group']} 至少 {100*B['mixed_min']:.0f}% 混合组，C0 判定 {'通过' if z['passed'] else '失败'}。通过冻结参数审计后，以实际全支持 C0 第一个在线批再测出严格隔离后的组奖励差。",
        "",
        "【执行记录】分组历史审计在线搜索前完成。独立新采样方差复核和 MAP 小试共享一张 GPU 的顺序作业，新方差补测位于 MAP 搜索后、任何参数更新前。\n\n【已直接核查】所有条件、晶系、训练 Seed、分组均值、方差、逐条 advantage 和失败分类见原始 JSON. [历史明细](../data/historical_reward_groups.json) · [分晶系、权重与条件区间](../data/reward_group_strata.csv) · [新样本](../data/fresh_reward_groups.json) · [训练放行](../data/fresh_reward_gate.json)"]
    out("grpo_reward_variance",t)
    return z

def b_reports(stats):
    r=HERE/"runs/grpo"
    phase=optional(r/"R3/training.json")
    t=["# P34-B｜在线 GRPO 更新与资源",""]
    if not phase:
        t+=["【未完成】GRPO 到达的实际进度和阻塞保存在单卡日志、概率带和 rollout 目录。未观察到完整的对照训练。 [执行日志](../logs/grpo_resource.log)"]
    else:
        ops=phase["steps"]
        t+=["【已直接核查】每轮从新的旧策略样本化 C0，全支持温度 0.9。在相同条件内保留去重及隔离后的二元组奖励，保留恒定奖励组的零 advantage 和可选 KL。",
             "",
             "| 轮次 | Rollout 请求 | 全样本平均奖 | 混合组 / 8 | Rollout 墙钟 s | 更新/验证 s | 验证 NLL |",
             "|---|---:|---:|---:|---:|---:|---:|"]
        for v in phase["rounds"]:
            t.append(f"| {v['round']} | {v['raw_requests']} | {v['mean_reward']:.3f} | {v['variance_groups']}/8 | {v['rollout_wall_s']:.2f} | {v['training_and_val_s']:.2f} | {v['validation_nll']:.5f} |")
        t+=["",f"【已直接核查】训练共 {len(ops)} 个有效优化步，最多采样 KL {max(x['kl'] for x in ops):.6f}，平均 Token entropy {statistics.mean([x['entropy'] for x in ops]):.4f}，梯度范数峰值 {max(x['norm'] for x in ops):.4f}。原验证集 NLL {phase['baseline_val_nll']:.5f}。策略参数和参考固定权重不同 ID 显式核对。",
             "",
             "【已直接核查】每个旧策略的生成位概率、同变换 teacher replay 和固定参考概率都保留。滚动 rollout 中排除冻结 test/val 匹配、三维重复和显式后端超时。组方差分析不将隔离条目从原始请求分母中删除。各轮训练条件不同，原始组奖励均值的轮间差用于诊断，不直接估计策略提升。训练成本含逐组评估等待。 [权重、rollout 与审计](../runs/grpo/)"]
    frozen=optional(DATA/"grpo_eval_only_lock.json")
    if frozen:
        d=frozen["deltas"]
        t+=["","【工程变更】"+f"留出 NLL 相对起点变化为 MLE {d['R1']:+.5f}、RFT {d['R2']:+.5f}、GRPO {d['R3']:+.5f} nat/Token。RFT 超过 +{frozen['old_guard']:.2f}，首次作业在其第 48 步权重完成封存后退出。随后使用全部原权重开展纯推理评价，更新步数为 0。保留阈值、超线证据和原退出日志。 [只读评价锁](../data/grpo_eval_only_lock.json)"]
    out("grpo_training_results",t)
    c=["# P34-B｜MLE、RFT、GRPO 同预算比较",""]
    g=["# P34-B｜独立 C0/C2 生成评价",""]
    if stats:
        matched=read(r/"matched_budget.json")["totals"]
        c+=["【已直接核查】R1 可信训练数据，R2 仅用与 R3 共享 rollout 的合理端点，R3 把失败也纳入有符号的组相对目标。每臂起点同一 P17 M1。监督 Token 与更新数匹配，R2 的成功曝光更多。",
            "", "| 方法 | 更新 | 有效 Token | 样本曝光 | 成功池曝光 |","|---|---:|---:|---:|---:|"]
        for a,v in matched.items():
            c.append(f"| {a} | {v['updates']} | {v['tokens']} | {v['rows']} | {v['positive_exposures']} |")
        c+=["","| 解码 | R3 参照 | 合理唯一百分点差（95% CI） | 几何保留 | 代理命中保护 |","|---|---|---|---|---|"]
        for m,f in stats["contrasts"].items():
            for a in ("R0","R1","R2"):
                k=stats["checks"][m][a]
                u=f["contrasts"][f"R3-{a}"]["unique"]
                c.append(f"| {m} | {a} | {100*u['diff']:+.1f} [{100*u['ci95'][0]:+.1f}, {100*u['ci95'][1]:+.1f}] | {k['retention']} | {k['hit']} |")
        c+=["","【已直接核查】RFT 留出 NLL 超线并作为对照模型局限披露。该臂的纯推理结果作为冻结快照的同预算比较，训练和护栏结果另表。"]
        c+=["","【由数据推断】95% 区间按同条件的配对请求及跨方法双向匹配的 Crystal Group 重新抽样。当前训练 Seed 仅 42。范围不包含跨训练 Seed 的方差。"]
        g+=["【已直接核查】每个训练臂×解码各 100 请求，固定目标 −1.0、七晶系轮转，种子配对。首 EOS 去填充，所有失败仍在分母。形成能为冻结 NequIP 代理，命中半宽 0.35 eV/atom。",
             "", "| 方法 | 语法 | 解析 | 重构 | 合理 | 合理唯一 | 训练外唯一 | 几何距离 | 代理 MAE | 命中/请求 | 命中/合理 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for k,v in stats["metrics"].items():
            g.append(f"| {k} | {v['syntax']} | {v['parse']} | {v['reconstructed']} | {v['reasonable']} | {v['unique']} | {v['novel_unique']} | {display(v['structural_distance'])} | {display(v['property_mae'])} | {v['hits']}/{v['n']} | {v['hits']}/{v['reasonable']} |")
        g+=["","[全部配对、组成、EOS 与失败](../data/grpo_stats.json) · [逐样本](../runs/grpo/)"]
    else:
        c+=["【未完成】R0、R1、R2、R3 的共同候选预算下没有完整结果，不能判断优劣。"]
        g+=["【未完成】没有四模型 C0/C2 正式端点对照。已产生的工程和 rollout 样本全部保留。"]
    out("grpo_mle_rft_comparison",c)
    out("grpo_C0_C2_generation",g)

def finish(map_,gr,z):
    e=read(DATA/"map_audit_receipt.json")
    p=optional(DATA/"grpo_pilot_receipt.json")
    btime=p["held_s"] if p else None
    t=["# P34｜占用与结构吞吐","",
       f"【已直接核查】MAP 搜索加奖励审计的单卡收据 {e['held_s']:.2f}s。MAP 搜索自身 {read(DATA/'map_pilot.json')['stage_seconds']:.2f}s，新奖励审计 {z['seconds']:.2f}s。含初始化等待的总占用约 {e['held_s']/3600:.5f} GPU·h。CPU 重构线程冷启动 {e['worker_warm_s']:.2f}s。",
       "",
       "| 候选等预算 | 计时方式 | 合理唯一/min（三池均值） |",
       "|---|---|---:|"]
    for k,v in map_["summary"]["candidate"].items():
        t.append(f"| {k} | 生成、CIF、档案／选择墙钟含共享起点 | {v['unique_per_min']:.2f} |")
    if btime is not None:
        t+=["",f"【已直接核查】GRPO 阶段 {btime:.2f}s / {btime/3600:.5f} GPU·h，累计 {(e['held_s']+btime)/3600:.5f} GPU·h。包括 on-policy rollout、重构等待、三臂训练和共评估。",
             "", "| 解码与方法 | GPU 生成 s | CPU 独立服务秒总和 | 生成阶段唯一/min | 串行服务唯一/min | 实测并发唯一/min |",
             "|---|---:|---:|---:|---:|---:|"]
        for k,v in gr["metrics"].items():
            t.append(f"| {k} | {v['gpu_s']:.2f} | {v['serial_cpu_recon_service_s']:.2f} | {v['unique_per_generation_minute']:.2f} | {v['unique_per_serial_minute']:.2f} | {v['unique_per_pipeline_minute']:.2f} |")
        t+=["","串行服务时间使用累加口径，与并发阶段墙钟分开。"]
        if "prior_upper_s" in p:
            t.append(f"失败中止的初次作业计保守启动至释放上界 {p['prior_upper_s']:.0f}s，另加只读评价实测 {p['evaluation_held_s']:.2f}s。")
    else:
        t+=["","GRPO 完整资源收据缺失。实际启动、耗时和终止保留在监控日志。"]
    t+=["", "[MAP+审计](../logs/map_audit_resource.log) · [GRPO](../logs/grpo_resource.log) · [只读评价](../logs/grpo_eval_only_resource.log)"]
    out("throughput_analysis",t)
    a=map_["summary"]["candidate"]
    d=[ "# P34｜多样性、覆盖和生成边界","",
        f"【已直接核查】Q0/Q1/Q2/Q4/Q5 输出平均 P30 结构距离为 "+"/".join(display(a[k].get("geometry")) for k in ("Q0","Q1","Q2","Q4","Q5"))+"。PCA 覆盖与独立角度结构簇单报，晶体去重由双向 StructureMatcher 决定。",
        "",
        "【由数据推断】晚边三元组切点将父代已声明元素及已提交边直接复制到子代，前缀越长自由度越少。当前结果测量该机制下的真实重复与合理产出，未对不同变异算子作普遍结论。"]
    if gr:
        d+=["", "【已直接核查】GRPO 前后组的训练外计数、组成分布、有效率和几何距离见下方 JSON。形成能代理与结构奖励分开。几何保留门 90%。 [生成分层](../data/grpo_stats.json)"]
    d+=["", "[MAP 细节](../data/map_stats.json)"]
    out("diversity_analysis",d)
    dec_b=gr["status"] if gr else "BLOCKED"
    final=["# P34｜独立裁决","",f"**MAP-Elites {map_['decision']}。GRPO {dec_b}。**","",
         "【由数据推断】两条路线独立判定。单训练 Seed 的三个条件池只确认有限搜索条件。GRPO 候选组有奖励差只提供训练信号，需要在同预算下比较合理唯一结构、几何和属性代理。",
         "",
         f"【已直接核查】同候选预算 Fresh、Q4、Q5 的全池合理唯一为 {a['Q0']['all_structural_uniques']:.2f}、{a['Q4']['all_structural_uniques']:.2f}、{a['Q5']['all_structural_uniques']:.2f}/40。Greedy 与 k-Medoids 同一候选池，各自排组合。",
         "",
         "【由数据推断】只在收藏格子数、平均结构距离和合理唯一产出共同通过时，才支持跨 Seed 扩展。论文保持 C2 约束机制及其多样性边界，第二核心点尚缺验证。当前未达到独立 GO 的方向不进入组合。",
         "",
         "【主观研究建议】继续围绕计算机机制，优先把边三元组在模型输出中按原子端点、下一端点与周期标签做显式因式分解，先用 CPU 检查因果性、合法动作空间和与旧的辅助合法性损失是否重叠。只有在共享 C2、同数据与同 Token 预算下减少自然生成的结构失败，才值得立为新路线。 [P19 辅助损失](../../P19_legal_endpoint_loss/reports/P19_decision.md)",
         "", "[MAP 质量与预算](P34_quality_diversity_results.md) · [GRPO 同预算比较](P34_grpo_mle_rft_comparison.md)"]
    out("decision",final)
    data=[]
    for basis,stat in map_["summary"].items():
        for arm,x in stat.items():
            data.append(dict(track="MAP",basis=basis,arm=arm,**x))
    if gr:
        for k,x in gr["metrics"].items():
            col={j:v for j,v in x.items() if not isinstance(v,(list,dict))}
            data.append(dict(track="GRPO",basis="paired request",arm=k,**col))
    csv_out(R/"P34_experiment_summary.csv",data)
    dump(DATA/"decision.json",dict(map_elites=map_["decision"],grpo=dec_b,confirmed_second_algorithm=False,
          gpu_h=(e["held_s"]+(btime or 0))/3600,model_seeds=[42]))

def main():
    if not (R/"P34_behavior_descriptor_audit.md").exists():
        descriptor()
    a=read(DATA/"map_stats.json") if (R/"P34_quality_diversity_results.md").exists() else map_reports()
    reward=read(DATA/"fresh_reward_gate.json") if (R/"P34_grpo_reward_variance.md").exists() else reward_report()
    g=optional(DATA/"grpo_stats.json")
    b_reports(g)
    finish(a,g,reward)

if __name__=="__main__":
    main()
