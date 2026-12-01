"""Render P16 decision, tables, and future causal comparison protocol."""
import json
import re
from datetime import datetime

from freeze import ARMS, P14, ROOT, TASKS


def read(path):
    return json.loads(path.read_text())


def write(name,title,*parts):
    with (ROOT/"reports"/name).open("x") as f:
        f.write("# "+title+"\n\n"+"\n\n".join(parts)+"\n")


def table(head,rows):
    def row(r):
        return "| "+" | ".join(str(x).replace("|","\\|") for x in r)+" |"
    return "\n".join(row(x) for x in [head,["---"]*len(head),*rows])


def frac(v,n):
    return f"{v}/{n} ({100*v/n:.1f}%)" if n else f"{v}/0"


def fmt(v,digits=3):
    return "—" if v is None else f"{v:.{digits}f}"


def ci(r):
    return f"{r['pp']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"


def optional_cpu():
    c=read(ROOT/"data/cross_attention_cpu.json")
    write("P16_cross_attention_interface_test.md","Cross-Attention 的 CPU 接口与因果检查",
      "**PASS，进入训练设计与预注册。** 独立模块通过原权重加载、关闭等价、因果和梯度检查。未进行参数更新或正式训练。",
      "接口把每个属性标量和属性 ID 变成单独的 memory token，用晶系向量形成独立有效 token。原 MatterGPT 的双因果流走到融合隐状态，以其当前时间位置做 query。Key 和 Value 均只读取条件 memory。标量 gate 取 sigmoid，融合为 h′ₜ = hₜ + σ(Wᵍhₜ+bᵍ)·MHA(LN(hₜ), M, M; mask)。复用原 LM head。没有输入未来 SLICES 的接口。关闭分支直接调用未改动的原 forward。",
      table(["检查","实测"],[
         ["Memory / Q",f"{c['memory_shape']} / {c['query_shape']}（含原生首个条件位置）"],
         ["Padding mask 改值最大偏差",c["padding_max_error"]],
         ["Gate 范围",f"{c['gate_min']:.6f}–{c['gate_max']:.6f}"],
         ["梯度范围",f"{min(c['gradients'].values()):.6g}–{max(c['gradients'].values()):.6g}，均有限且非零，padding 梯度为零"],
         ["真实权重 strict load",c["baseline"]],
         ["关闭最大差，桩／真实",f"{c['toy_off_max_error']} / {c['real_off_max_error']}"],
         ["前 7 位置最大因果差，桩／真实",f"{c['toy_prefix_max_error']} / {c['real_prefix_max_error']}"],
         ["扰动未来、生效输出及条件响应","未来输出发生变化，改变活动属性也改变输出"]]),
      "原 checkpoint 用真实 CPU 模型完成短序列推理等价性，改变未来 token 时前七位置的 logits 保持一致。另在 toy 尺寸反向检查条件、投影和 gate 梯度，没有优化步骤。当前 adapter 的 padding 只作用于新 memory，原生分支仍使用同一份完整有限条件。",
      "正式实验需冻结训练数据、额外参数量、更新预算、入口种子与目标干预。至少设原始条件注入、参数量对齐的标准 Cross-Attention、候选专门机制，各自 C0/C2。此处验证接口可行性，标准 Cross-Attention 本身与属性单调性都未作创新或收益判定。",
      "[独立模块](../src/cross_attention.py) · [测试](../src/test_cross_attention.py) · [原始数值](../data/cross_attention_cpu.json)")


def gpu_time(gpu):
    def stamp(when):
        raw = (ROOT/f"logs/gpu{gpu}_{when}.txt").read_text().strip().replace(",",".")
        return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+",r"\1",raw))
    return (stamp("end")-stamp("start")).total_seconds()


def main():
    result=read(ROOT/"data/results.json")
    plan=read(ROOT/"configs/design.json")
    index={(r["scope"],r["key"],r["arm"]):r for r in result["scoped"]}
    effects={(r["scope"],r["key"],r["arm"],r["baseline"],r["metric"]):r for r in result["effects"]}
    effect=lambda a,b,m="reasonable",scope="pooled",key="all": effects[scope,key,a,b,m]
    arms={r["arm"]:r for r in result["pooled"]}
    c0,c2,c3=(arms[a] for a in ("C0","C2","C3"))
    reconstruction=read(ROOT/"logs/reconstruction_wall.json")
    h=(gpu_time(3)+gpu_time(4))/3600
    contrasts=(("C1","C0"),("N1","C0"),("N2","N1"),("C2","N2"),("C3","C2"))
    d=result["decision"]
    write("P16_independent_validation.md","P16 独立采样批复核",
      f"**C2 放行判定 {d['C2']}。** 同一批冻结权重上，C2 合理结构 {c2['reasonable']}/300，C0 {c0['reasonable']}/300，配对差 {ci(effect('C2','C0'))} pp。",
      "9 个 task-specific checkpoint 使用训练 seed 42、43、44，见冻结 SHA。任务目标为形成能 −1.0 eV/atom、带隙 2.0 eV 或二者联合。每个任务复用 P14 相同的 100 个晶系请求槽位。各 checkpoint 三个新 RNG 批，总计 27 批。批宽 11 或 12，六臂的请求 ID、晶系、条件、RNG 起点、设备、415 前向逐批配对。没有用新的结果调整采样超参。独立性针对采样 RNG 和评估重放。",
      table(["臂","解析/全部","全覆盖/全部","图通过/全部","重构/全部","合理/全部","合理/重构","代理命中/全部","任一几何状态下代理命中/重构"],
            [[a,frac(r["parse"],r["n"]),frac(r["coverage"],r["n"]),frac(r["graph"],r["n"]),frac(r["reconstruct"],r["n"]),
              frac(r["reasonable"],r["n"]),frac(r["reasonable"],r["reconstruct"]),frac(r["hit"],r["n"]),
              frac(r["raw_hit_n_3d"],r["reconstruct"])] for a,r in arms.items()]),
      "代理命中/全部为原 P14 口径，分子须通过几何护栏。所有端点分母的代理命中直接使用目标窗口，因此可看到几何门的影响。汇总表附解析、覆盖、收敛等指标在两种分母下的对应列。代理 MAE 只对目标存在、有有限预测且满足选定端点分母的请求计算，保留有效数和缺失状态。",
      table(["臂","形成能 MAE (合理，有效 n / 全部 200)","带隙 MAE (合理，有效 n / 全部 200)",
             "形成能 MAE (所有重构，有效 n)","带隙 MAE (所有重构，有效 n)","代理错误条数"],
            [[a,*[f"{fmt(r[f'{p}_mae_{s}'])} (n={r[f'{p}_mae_{s}_predictions']})"
                  for s in ("reasonable","3d") for p in ("eform","gap")],r["proxy_failures"]] for a,r in arms.items()]),
      "NequIP OAM-S CPU BFGS 负责 P14 几何精化，OAM-L 能量与冻结元素参考产生形成能代理。带隙为 HTS ALIGNN。两个目标窗均为 ±0.35（分别使用 eV/atom 和 eV）。冻结 238 个测试 CIF 上的参考标签 MAE 为形成能 0.186083 eV/atom、带隙 0.232346 eV。预测只是代理评价，不含 DFT 验证。",
      table(["训练 seed","C0 合理/100","C2 合理/100","C2−C0 pp（95% CI）"],
            [[i,index["train_seed",str(i),"C0"]["reasonable"],index["train_seed",str(i),"C2"]["reasonable"],
              ci(effect("C2","C0",scope="train_seed",key=str(i)))] for i in (42,43,44)]),
      table(["任务","训练 seed","同组 N","C0 合理","C2 合理","C2−C0 pp（95% CI）"],
            [[t,i,index["checkpoint",f"{t}:{i}","C0"]["n"],index["checkpoint",f"{t}:{i}","C0"]["reasonable"],
              index["checkpoint",f"{t}:{i}","C2"]["reasonable"],ci(effect("C2","C0",scope="checkpoint",key=f"{t}:{i}"))]
             for t in TASKS for i in (42,43,44)]),
      f"两卡持卡作业共 {h:.4f} GPU·h，含现场对齐、I/O 和模型切换。两卡各自 {gpu_time(3):.1f} 秒和 {gpu_time(4):.1f} 秒。24 worker 的完整 CPU 流水线 {reconstruction['wall_s']:.1f} 秒，含等待 GPU 端点。每一臂共 11,205 次批前向。两卡首个 C0 批另各用原生入口重放一次，共 22 个已登记请求、830 次批前向，计入持卡时间。按臂 GPU 时间与 CPU 请求服务秒见 CSV。",
      "[逐臂及分层汇总](P16_experiment_summary.csv) · [固定权重锁](../configs/design.json) · [重构环境](../data/reconstruction_environment.json) · [代理环境](../data/proxy_environment.json) · [代理误差源](../../../data/metadata) · [独立重构证据](../data/independent_reconstruction.json)")
    write("P16_component_ablation.md","结构约束的配对组件消融",
      table(["预设策略差","合理结构 pp","重构 pp","全覆盖 pp","解析 pp","代理命中 pp"],
          [[f"{a}−{b}",*[ci(effect(a,b,m)) for m in ("reasonable","reconstruct","coverage","parse","hit")]] for a,b in contrasts]),
      "对比为控制同一反事实采样起点后的政策差。N2−N1 包含终止闭合、覆盖余量和 EOS 后尾 PAD。C2−N2 除全词集约束外，也体现语法状态得以持续跟踪的交互。P16 没有为这些步骤做全析因变体。",
      table(["预设策略差",*[f"{t} 合理差 pp" for t in TASKS]],
            [[f"{a}−{b}",*[ci(effect(a,b,scope="task",key=t)) for t in TASKS]] for a,b in contrasts]),
      table(["预设策略差",*[f"训练 seed {i} 合理差 pp" for i in (42,43,44)]],
            [[f"{a}−{b}",*[ci(effect(a,b,scope="train_seed",key=str(i))) for i in (42,43,44)]] for a,b in contrasts]),
      table(["臂","token 均值/中位/P95","EOS 中位","无 EOS","掩码触发","改变 argmax","死前缀","原始声明>20","原始 argmax 在上限仍想加元素","GPU 冻结推理秒"],
            [[a,f'{r["length_mean"]:.1f}/{r["length_median"]:.1f}/{r["length_p95"]:.1f}',r["eos_median"],r["no_eos"],r["masks"],
              r["changed_argmax"],r["dead"],r["above_20"],r["raw_argmax_at_cap"],fmt(r["gpu_infer_s"],2)] for a,r in arms.items()]),
      "超限按可识别声明段的实际采样计算。原始 argmax 记录基于约束路径已经走到的前缀，与无约束的超限次数含义不同。词表层的上限会改变所探索的组成和胞大小分布。当前词表没有给含超过 20 个声明节点的完整图提供可用输出路径。",
      table(["臂","声明节点数中位（全部）","合理端点节点数中位","路径达到恰好 20 节点"],
            [[a,r["prefix_node_median"],r["reasonable_node_median"],r["observed_prefix_size_distribution"].get("20",0)]
             for a,r in arms.items()]),
      "20,000 次分层 bootstrap 将任务×checkpoint 固定，以三个采样 RNG 批为单位重抽并保留配对。三个模型训练种子的比较由分层方向给出，区间没有包含未知训练权重的外推不确定性。组件对比为探索性，完整 task×seed 联合分层区间和全部指标在附表。",
      "[全部配对差](../data/P16_paired_bootstrap.csv) · [组件实现审计](P16_constraint_implementation_audit.md)")
    write("P16_diversity_analysis.md","结构去重、组合覆盖与吞吐",
      "每个输出已按结果文件重建离线结构对象，做 Niggli 约化、固定元素顺序和 primitive-cell StructureMatcher。比较设置 ltol=.2、stol=.3、angle_tol=5。以约化组成桶和固定请求顺序识别等价组。比较新颖性时复用冻结 P14 的 1,903 个训练代表。每臂跨任务去重，同时保存分层等价 ID。刚好落在 matcher 容差边界的结构可能受代表顺序影响。",
      table(["臂","重构唯一/重构","合理唯一/全部","训练集外的合理唯一","合理元素 Jaccard","重构元素 Jaccard",
             "合理/GPU 分钟","唯一/GPU 分钟","合理/串行服务分钟","唯一/串行服务分钟"],
            [[a,frac(r["unique_after_recon"],r["reconstruct"]),frac(r["unique_reasonable"],r["n"]),r["novel_unique"],
              fmt(r["diversity_jaccard_good"]),fmt(r["diversity_jaccard_3d"]),fmt(r["reasonable_per_gpu_min"],2),
              fmt(r["unique_per_gpu_min"],2),fmt(r["reasonable_per_service_min"],2),fmt(r["unique_per_service_min"],2)] for a,r in arms.items()]),
      table(["臂","实际晶系分布（合理结构）","组成数","最常见的五个组成","晶系和请求相符/合理"],
            [[a,", ".join(f"{k}:{v}" for k,v in sorted(r["realized_crystal_system"].items())),
              len(r["all_compositions"]),", ".join(f"{k}:{v}" for k,v in sorted(r["all_compositions"].items(),key=lambda x:(-x[1],x[0]))[:5]),
              frac(r["realized_matches_target"],r["reasonable"])] for a,r in arms.items()]),
      f"C2/C0 的元素集 Jaccard 比值 {fmt(d['composition_jaccard_ratio'])}，实际晶系分布 JS {fmt(d['crystal_system_js_bits'])} bit，完整组成分布 JS {fmt(d['composition_js_bits'])} bit。组成频率发生变化，元素集距离衡量的是该分布中的平均分散程度。全量分布及分任务记录在 CSV。元素距离在所有合理输出对上计算，重复元素集合按实际出现次数计入，晶系采用 spglib 路径，symprec .01 Å、角度容差 5°。",
      "串行服务口径是生成墙钟加逐请求 CPU 重构墙钟之和；每秒成本以此衡量算法和后端服务消耗。它并行运行时不能直接当作端到端交付墙钟。代理推理耗时已逐请求计量，包含代理后的标准化吞吐另列 CSV。新颖性范围为当前训练集及 matcher 口径。",
      "[完整分布与吞吐](P16_experiment_summary.csv) · [逐结构身份与失败](../data/P16逐样本结果.csv)")
    delta_wall=(c3["gpu_infer_s"]/c2["gpu_infer_s"]-1)*100
    write("P16_decision.md","P16 判定与后续公平比较合同",
      f"**C2 {d['C2']}。C3 {d['C3']}。** 端点结构和采样性能结论限于九个冻结权重及固定目标。" +
      ("C2 已放行作为统一强基线。" if d["C2"]=="PASS" else "C2 结构产出已独立确认，统一基线尚未放行。保留 C2 作为固定的强诊断对照，后续仍同时报告 C0。"),
      table(["C2 放行条件","结果","证据"],
            [["三个训练 seed 总体改善",d["C2_checks"]["all_train_seeds"],d["per_seed_pp"]],
             ["固定权重总体配对下界>0",d["C2_checks"]["paired_ci"],ci(effect("C2","C0"))],
             ["任务下降<5pp 以内",d["C2_checks"]["no_task_reversal"],d["per_task_pp"]],
             ["多样性护栏",d["C2_checks"]["diversity"],f"Jaccard 比 {fmt(d['composition_jaccard_ratio'])}，晶系 JS {fmt(d['crystal_system_js_bits'])} bit"],
             ["合理唯一的单位服务分钟产出≥1.10×",d["C2_checks"]["unique_throughput"],fmt(d["unique_throughput_ratio"])],
             ["独立重构",d["C2_checks"]["independent_reconstruction"],f"{d['independent_matched']}/{d['independent_matchable']} 匹配，{d['independent_geometry_disagreements']} 几何状态差异，{d['independent_selected']} 预设层"]]),
      f"C3−C2 合理产出差 {ci(effect('C3','C2'))} pp。本轮生成作业额外耗时 {delta_wall:.1f}%。C3/C2 单位服务分钟唯一结构产出分开为 {c3['unique_per_service_min']:.2f} 和 {c2['unique_per_service_min']:.2f}。C3 的额外图终止检查按两项共同门禁判定。P15 测到的 26% 仅作为先前参考。",
      f"C0/C2 的合理唯一输出分别为 {c0['unique_reasonable']} 和 {c2['unique_reasonable']}。生成批墙秒合计 {c0['gpu_infer_s']:.1f}/{c2['gpu_infer_s']:.1f}，CPU 重构服务秒合计 {c0['cpu_recon_service_s']:.1f}/{c2['cpu_recon_service_s']:.1f}。GPU 分钟唯一结构产出 {c0['unique_per_gpu_min']:.2f}/{c2['unique_per_gpu_min']:.2f}，串行服务分钟口径 {c0['unique_per_service_min']:.2f}/{c2['unique_per_service_min']:.2f}。端到端速度结论以预设串行服务门为准。独立的固定 worker 墙钟对照可另行回答并行部署吞吐。",
      "节点数门强化现有编号空间，学习主张需来自未受掩码时的端点预测和结构学习指标。C1、N1、N2、C2、C3 的差值会随前缀分布变化，第 21 个元素消失只说明选择空间受限。",
      "## 后续算法的同口径比较",
      table(["网络架构","C0 原始","C2 冻结"],[
          ["MatterGPT","必要","必要"],["MatterGPT + Cross-Attention","必要","必要"],
          ["MatterGPT + Graph Bias","必要","必要"],["两个模块","必要","必要"]]),
      "按同特征数或报告参数增量、冻结训练更新预算、同训练种子和同条件模板构造模型×解码器配对。网络增量比较同一解码器下的新旧模型。交互量为 (新模型 C2−原模型 C2)−(新模型 C0−原模型 C0)。同时报告固定每请求前向成本的产出和单位服务时间唯一有效图／结构，包含额外训练计算与推理开销。",
      "Cross-Attention 工程接口通过后可以进入独立的训练消融阶段。训练前须确定具体增强机制以及参数量对齐的标准 Cross-Attention 对照。后续目标包含多条件定位与单条件改变下的因果响应。当前结果属于解码约束验证。",
      "Graph Bias 保留但收窄到因果可见的边端点及 EOS 预测。当前约束已限制索引和词法，Graph Bias 的实质门槛是共同 C2、共同算力下改善合法唯一图/结构产出，或减少到达合格终点的 token 和计算。若仅在 C0 下减少不合法输出、共用 C2 后收益消失，停止把它当成独立算法线。",
      "[冻结判据](../configs/preregistered.md) · [接口单元测试](P16_cross_attention_interface_test.md)")
    optional_cpu()
    with (ROOT/"README.md").open("x") as f:
        f.write(f"""# SLICES P16 结构约束解码独立验证

**C2 {d['C2']}，C3 {d['C3']}。** 共 1,800 请求。C2 合理结构 {c2['reasonable']}/300 对 C0 {c0['reasonable']}/300，固定权重配对差 {ci(effect('C2','C0'))} pp。GPU 3、4 共 {h:.4f} GPU·h。

- [冻结条件与实现审计](reports/P16_constraint_implementation_audit.md)
- [独立验证及双分母](reports/P16_independent_validation.md)
- [五组组件消融和分层区间](reports/P16_component_ablation.md)
- [多样性、去重及吞吐](reports/P16_diversity_analysis.md)
- [放行判定与后续模型×解码对照](reports/P16_decision.md)
- [完整试验汇总 CSV](reports/P16_experiment_summary.csv)
- [Cross-Attention CPU 接口测试](reports/P16_cross_attention_interface_test.md)

[逐样本结果](data/P16逐样本结果.csv) · [配对区间全集](data/P16_paired_bootstrap.csv) · [独立重构](data/independent_reconstruction.json) · [原始采样、代理和结构](runs) · [SHA256 清单](SHA256SUMS)

P14 和 P15 为冻结只读资料。未启动训练、微调或更新。归档哈希排除本轮私有 `runtime/` 临时缓存。
""")


if __name__ == "__main__":
    main()
