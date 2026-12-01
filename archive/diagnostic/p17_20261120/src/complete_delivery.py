"""Close the thirteen requested research decisions from checked stage evidence."""
import csv
import json

from report_results import OUT, ROOT, csv_rows, fmt, interval, save, table


def load(name):
    return json.loads((OUT/(name+".json")).read_text())


def check():
    paths=sorted((OUT/"A_samples").glob("*/sample_progress.jsonl"))
    assert len(paths)==3
    outcomes=csv_rows("A_eval/request_outcomes")
    assert len(outcomes)==3000
    keys={}
    tokens=0
    for path in paths:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            assert len(row["token_ids"])==415
            tokens+=len(row["token_ids"])
            identity=tuple(row[k] for k in ("sampling_seed","target_eform","target_bandgap","crystal_system"))
            key=(row["train_seed"],row["pair_id"])
            keys.setdefault(key,{})[row["arm"]]=identity
    assert len(keys)==1500 and all(len(x)==2 and x["Base"]==x["Reserve"] for x in keys.values())
    phases=csv_rows("geometry_stage_observations")
    assert len(phases)==220 and len({r["candidate_id"] for r in phases})==44
    assert len(csv_rows("symmetry_transition"))==880 and len(csv_rows("symmetry_swaps"))==176
    assert len(csv_rows("geometry_stage_singlepoints"))==220
    assert len(csv_rows("adjacency_sensitivity"))==176
    assert len(csv_rows("cif_control_calibration"))==20
    for stage in ("symmetry_fitting_ablation","topology_refinement_ablation"):
        rows=csv_rows(stage)
        assert len(rows)==80 and len({(r["candidate_id"],r["arm"]) for r in rows})==80
        assert all(r["status"]=="PASS" or r.get("error") or r.get("reason") for r in rows)
    assert all((ROOT/f"logs/{s}_geometry_exit.txt").read_text().strip()=="0" for s in "BCDE")
    assert (ROOT/"logs/A_gpu_exit.txt").read_text().strip()=="0"
    assert (ROOT/"logs/A_cpu_exit.txt").read_text().strip()=="0"
    assert (ROOT/"logs/G3_repair_exit.txt").read_text().strip()=="0"
    assert "exit 0" in (ROOT/"logs/protected_P16_recheck.log").read_text()
    print("PASS 3000 requests, 1500 paired identities,",tokens,"retained tokens, 44 audited structures, 20 controls, both 80-row pilots.")


def report():
    a=load("reserve_decision")
    b=load("symmetry_audit_summary")
    c=load("symmetry_fitting_ablation_decision")
    d=load("adjacency_summary")
    e=load("topology_refinement_ablation_decision")
    status=lambda x: "PASS" if x else "FAIL"
    baseline=a["baseline"]
    a_delta=a["yield_effect"]["pooled"]
    d_final=next(row for row in d["rows"] if row["group"]=="生成" and row["stage"]=="S3")
    q=c["comparisons"]
    z=e["comparisons"]
    p_g1=q["G1"]
    p_g2=q["G2"]
    p_t2=z["T2"]
    p_t3=z["T3"]
    g2_ready=c["admitted"]["G2"] and p_g2["n_common"]>=10
    t2_ready=e["admitted"]["T2"] or e["admitted"]["T3"]
    entries=[
        ("M1-Reserve 跨训练种子稳定",status(a["stable"]),
         f"500 对/训练种子。完整结构率合并差 {fmt(a_delta['effect_pp'])} pp，分层 95% CI {interval(a_delta)}。逐种子结果见 A。"),
        ("新的强规则基线","PASS",f"后续固定为 {baseline}，继续 415 token。"),
        ("GFN-FF 原生拟合目标","PASS","周期边平方长度、带权局部角的内积和条件排斥。拟合轴长平方与 cocycle，角余弦固定，没有目标对称性保护项。"),
        ("S0 12→S1 8 的分解","PASS",f"生成组 .01 Å 实测 {b['hits']['0.01']}。归档 {len(b['losses'])} 个明确掉点。另列不能比较的检测记录。"),
        ("晶格或原子坐标归因","PASS",f"固定周期表示交叉替换的掉点分类为 {b['loss_cause']}。归因限定于这组反事实分类，不能拆开 S0 更早的因素。"),
        ("只约束晶格是否足够",status(c["admitted"]["G1"]) if p_g1["n_common"] else "INCONCLUSIVE",
         f"共同可比的 G1 .01 Å 命中 {p_g1['hits_before']}→{p_g1['hits_after']}。未命中的条件可能来自站点；这一结果按联合护栏判定。"),
        ("是否需要与原子轨道兼容的空间群操作","PASS" if g2_ready else "INCONCLUSIVE",
         f"精确 SG 是独立目标。G2 适用 {p_g2['n_common']}/20，晶系 {p_g2['hits_before']}→{p_g2['hits_after']}，精确 SG {p_g2['group_before']}→{p_g2['group_after']}。力超限 {p_g2['force_exceeds_guard']}，能量超限 {p_g2['energy_exceeds_guard']}。SG token 无法确定原子轨道。"),
        ("19/32 是否真实成键不稳定","INCONCLUSIVE",
         f"同一几何 .15/.20/.25 提图重现 {d_final['changes_core']}/32 条变化，全网格 {d_final['changes_full']}/32。识别敏感性直接可见，未据此确认真实成键失稳。"),
        ("邻接稳健损失","PASS" if e["admitted"]["T2"] else "FAIL" if p_t2["n_common"] else "INCONCLUSIVE",
         f"T2 相对原生跨阈值等价差 {fmt(p_t2['diff_topology'],3)}，各阈值净次数 {list(p_t2['topology_by_tolerance'].values())}。"),
        ("两种约束的联合收益","PASS" if e["admitted"]["T3"] else "FAIL" if p_t3["n_common"] else "INCONCLUSIVE",
         f"T3 跨阈值等价差 {fmt(p_t3['diff_topology'],3)}，晶系命中 {p_t3['hits_before']}→{p_t3['hits_after']}。按共同护栏和完整对照判定。"),
        ("批准学习式几何初始化网络","INCONCLUSIVE",
         "已定位 S0 偏差。在新增真实解码对照中还需拆开 S0 前的放置和缩放，并证明非学习的几何可实现性后再考虑监督学习。本阶段 NO-GO。"),
        ("批准学习式几何修正网络","INCONCLUSIVE",
         "跨容差的标签可靠性和从拟合目标到物理稳定性的迁移没有确认。先用可审计拟合验证预算内净收益。本阶段 NO-GO。"),
        ("两个后续候选研究方向","PASS","下述两个可证伪候选具有独立实验价值。本阶段尚未形成独立论文创新证据。"),
    ]
    lines=["# P1.7｜最终研究决定","",
           f"**{baseline} 是本阶段规则生成基线。学习式几何初始化和修正均暂不准入，PGPF 和 RAPO 保持 NO-GO。**","",
           table("问题","判定","证据"),table("---","---","---")]
    lines += [table(topic,flag,detail) for topic,flag,detail in entries]
    lines += ["","## 下一阶段的两个候选","",
              "1. 构造可验证原子轨道的晶系条件初始嵌入。先用原始 CIF 正控制核对 SG、坐标变换和图自同构匹配。生成端需要明确区分用户请求晶系与模型输出 SG token。在相同图、相同约束质量护栏和等求解预算下比较可实现率、0.01 Å 命中与精确 SG。优先验证正确轨道能否救回晶格单约束无法改善的样本。",
              "2. 基于局部距离裕度的周期邻接稳健拟合。把在多个阈值都稳定的目标边与仅在临界阈值出现的边区分，并独立比较阈值跨度内的等价率、晶系以及 OAM-S 力和 OAM-L 能量。用相同初始图做配对并保留失败。若收益只来自改变提图阈值或超过预设质控，停止该方向。",
              "",
              "这批几何样本是分层机制探针。能量和力来自 NequIP OAM MLIP；没有 DFT 验证。G2 使用的空间群操作只在已有几何能核验身份时接入。不能把已命中可用子集的 SG 保持写成生成阶段的普遍增益。",
              f"持卡 {a['elapsed_gpu_seconds']:.0f} 秒，约 {a['elapsed_gpu_seconds']/3600:.4f} GPU·h。A 配对生成在 compute-2 GPU0，执行前后的两个已有进程仍在。全请求解码与 B–E 使用 CPU。没有训练新模型或修改上游、既有 checkpoint 和 P1.6 封存件。",
              "",
              "B 的字段冲突和旧 CIF 元数据解析故障在写出审计前修复。G3 的原生边界参数顺序错误仅重跑 G3，保留原始 C 表和异常。所有科学判据与输入身份保持固定。E 的 M1-0152 因 S0 重合站点不能可靠确定局部尺度，T2/T3 都保留失败。详见 [CPU 恢复记录](../configs/recovery_note.md)。",
              "",
              "[A Reserve](P17A_reserve_multiseed.md) · [B 对称性来源](P17B_gfnff_symmetry_audit.md) · [C 对称性拟合](P17C_symmetry_constrained_fitting.md) · [D 邻接](P17D_periodic_adjacency_robustness.md) · [E 周期约束](P17E_topology_robust_refinement.md)"]
    save("P17_final_research_decision",lines)
    (ROOT/"README.md").write_text("\n".join(["# P1.7｜SLICES 几何重建与对称性","",
         f"规则生成基线为 **{baseline}**。几何机制由已登记的分层数据验证，学习式重建暂不准入。","",
         "- [最终判定](reports/P17_final_research_decision.md)",
         "- [执行与源文件锁](configs/reproduce.md)",
         "- [全量 SHA256](FILES_SHA256SUMS)",""]))


if __name__=="__main__":
    check()
    report()
