"""Write a concise index and result overview after sealing the decision."""
from io34 import HERE,DATA,read

def main():
    dec=read(DATA/"decision.json")
    r=read(DATA/"fresh_reward_gate.json")["groups"]
    a=read(DATA/"map_stats.json")["summary"]["candidate"]
    g=read(DATA/"grpo_stats.json")
    x=["# P34｜MAP-Elites 与 GRPO","","**MAP-Elites "+dec["map_elites"]+"。GRPO "+dec["grpo"]+"。**",
       "",
       f"【已直接核查】几何 PCA 前置门通过。每池 40 个请求，Fresh/Q4/Q5 平均得到 {a['Q0']['all_structural_uniques']:.2f}/{a['Q4']['all_structural_uniques']:.2f}/{a['Q5']['all_structural_uniques']:.2f} 个合理唯一结构。前缀变异末端保留了父代组成，同时重复数量明显增加。等 Token 与等墙钟分析方向一致。",
       "",
       f"【已直接核查】八候选组混合奖励，C0 {r['C0:8']['mixed']}/{r['C0:8']['groups']}，C2 {r['C2:8']['mixed']}/{r['C2:8']['groups']}。在线 GRPO 384 请求，保留 380 条、40/48 个混合组。R1/R2/R3 各 48 步、117,268 有效监督 Token。",
       "",
       "| 合理且唯一/100 请求 | R0 固定 M1 | R1 MLE | R2 RFT | R3 GRPO |",
       "|---|---:|---:|---:|---:|"]
    for mode in ("C0","C2"):
        x.append(f"| {mode} | "+" | ".join(str(g["metrics"][f"R{i}:{mode}"]["unique"]) for i in range(4))+" |")
    x+=["","【执行记录】按历史 C0/C2 队列先审计后做 MAP 小试。新方差样本在 MAP 后、训练前完成。首次训练作业在 RFT 最终权重封存后因对照臂 NLL 护栏退出，保留超线证据。四臂只读评价使用原封存权重，新增参数更新为零。两个方向均为单训练 Seed。",
        "",
        f"GPU 合计约 {dec['gpu_h']:.5f} GPU·h，含第一次 GRPO 作业启动至释放的保守上界。所有作业均在 compute-1 的单卡范围，释放证据见原日志。",
        "",
        "| 内容 | 交付 |",
        "|---|---|",
        "| MAP 理论与接口 | [来源](reports/P34_mapelites_source_audit.md) · [描述符](reports/P34_behavior_descriptor_audit.md) · [档案](reports/P34_archive_design.md) · [前缀变异](reports/P34_mutation_operator_analysis.md) |",
        "| MAP 试点与预算 | [搜索](reports/P34_mapelites_pilot.md) · [质量和覆盖](reports/P34_quality_diversity_results.md) |",
        "| GRPO 入口与分布 | [算法](reports/P34_grpo_source_audit.md) · [方差](reports/P34_grpo_reward_variance.md) · [训练](reports/P34_grpo_training_results.md) |",
        "| GRPO 公平对照 | [配对 CI](reports/P34_grpo_mle_rft_comparison.md) · [C0/C2 生成](reports/P34_grpo_C0_C2_generation.md) |",
        "| 综合 | [多样性](reports/P34_diversity_analysis.md) · [吞吐和总资源](reports/P34_throughput_analysis.md) · [判定](reports/P34_decision.md) · [汇总 CSV](reports/P34_experiment_summary.csv) |",
        "| 证据 | [数据与概率](data/) · [原始请求、训练和结构](runs/) · [日志](logs/) · [冻结合同](config/) · [SHA256](SHA256SUMS) |"]
    with (HERE/"README.md").open("x") as f:
        f.write("\n".join(x)+"\n")
if __name__=="__main__":
    main()
