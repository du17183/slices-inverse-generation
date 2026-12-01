"""Publish the final P80 index after the endpoint and budget audit succeeds."""
from common80 import OUT,read


def run():
    q=read(OUT/"manifests/integrity.json")
    assert q["status"]=="PASS"
    status=read(OUT/"manifests/decision.json")
    effects=read(OUT/"manifests/paired_results.json")
    s=effects["main"]
    lock=effects["allocation"]
    files=read(OUT/"manifests/selection.json")["selected"]
    same=s["LoRA25−Full25"]["ALIGNN"]["novel"]
    joint=s["LoRA25−Full100"]["ALIGNN"]["joint"]
    x=joint["training95"]
    text=[
        "# P80 固定秩 LoRA-K2 三组独立复验", "",
        f"**{status['verdict']}**。同数据的严格库外合理唯一率平均差 {same['mean_pp']:+.2f} pp，{same['positive_groups']}/3 组为正。"
        f"相对 Full100 的 ALIGNN 联合产出平均差 {joint['mean_pp']:+.2f} pp，训练组 95% CI [{x[0]:+.2f}, {x[1]:+.2f}]。"
        f"非劣效合同{'通过' if status['full_ni'] else '未通过'}。", "",
        f"compute-2 物理 GPU0 完成九个训练运行，各 2,000 步。GPU0 与 GPU6 分担 C2 评价。GPU 持卡 {q['spent_gpu_s']/3600:.6f} GPU·h。"
        f"已核查 {sum(z['audited_requests'] for z in q['endpoints']):,} 条生成请求及端点链，正式每逻辑臂 {lock['n_test']} 条。"
        "两个冻结模型各生成一次，共用到三组配对。", "",
        "- [最终裁决和 18 个问题](reports/P80_final_decision.md)",
        "- [正式生成结果](reports/P80_independent_generation_results.md) · [逐臂 CSV](reports/P80_experiment_summary.csv)",
        "- [训练与数据](reports/P80_data_split_and_training.md) · [封存选步](reports/P80_checkpoint_selection.md)",
        "- [等曝光与等时](reports/P80_equal_exposure_and_compute.md) · [数据效率](reports/P80_data_efficiency_analysis.md)",
        "- [未来候选](reports/P80_next_algorithm_recommendation.md) · [预先锁定的协议](reports/P80_protocol.md)", "",
        "P80 独立规定了三个数据与训练随机性的组合，跨训练组合结论以三个组为单位。新颖性是相对于冻结参考库，形成能来自 ALIGNN/P0 代理。", "",
        "[文件哈希](SHA256SUMS) · [审计收据](manifests/integrity.json) · [训练与生成持卡](logs/gpu_budget.json) · [释放后快照](logs/final_gpu_release.txt)",
    ]
    (OUT/"README.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    run()
