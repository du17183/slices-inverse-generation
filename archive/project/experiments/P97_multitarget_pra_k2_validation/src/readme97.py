"""Write one entry point after the complete result bundle has been verified."""
from common97 import *


def main():
    f=read(M/"final_decision.json")
    p=f["primary"]
    a=read(M/"analysis_summary.json")
    assert read(M/"verification.json")["status"]=="PASS"
    rows=[]
    for arm in ("MLE","K2","PRA-MLE","PRA-K2"):
        d=[x for x in a["by_seed"] if x["arm"]==arm]
        av=lambda k:sum(q[k+"_macro"] for q in d)/len(d)
        rows.append("| "+" | ".join((arm,*(f"{av(k):.2f}" for k in ("ALIGNN_joint","P0_joint","reasonable_unique_pct","common_novel_pct"))))+" |")
    headline=f'''# P97 PRA-K2 多目标条件验证

**{f["decision"]}**。{f["reason"]}

9,600 条配对生成及完整 CPU 评价已完成。PRA-K2 相对 K2 的 ALIGNN 四目标宏平均差 **{p["mean"]:+.2f} pp**，三训练 Seed 95% CI **[{p["CI"][0]:+.2f}, {p["CI"][1]:+.2f}]**。合计 **{f["gpu_hours"]:.5f} GPU·h**。所有判断以代理结果为限，未执行 DFT 或训练。

| 方法 | ALIGNN 联合宏平均 % | P0 联合宏平均 % | 合理唯一宏平均 % | 共同库外宏平均 % |
| --- | --- | --- | --- | --- |
'''+ "\n".join(rows)
    links='''

## 证据

- [最终裁决、结果表和 20 个问题](reports/P97_final_decision.md) · [三 Seed 和请求级区间](reports/P97_three_seed_analysis.md)
- [四目标生成](reports/P97_generation_results.md) · [形成能斜率与分布](reports/P97_multitarget_control_analysis.md) · [CPU 条件交换](reports/P97_condition_swap_results.md)
- [结构权衡](reports/P97_structure_property_tradeoff.md) · [双代理分歧](reports/P97_proxy_disagreement.md) · [耗时与预算](reports/P97_inference_and_evaluation_cost.md)
- [权重及输入准入](reports/P97_condition_input_admission.md) · [训练标签覆盖](reports/P97_training_label_support.md) · [原始冻结协议](reports/P97_protocol.md)
- [9,600 条请求、CIF 与代理索引](data/P97_request_index.csv) · [请求和配置 SHA](manifests/formal_requests.sha256) · [执行补充与首次失败](manifests/execution_deviations.md)
- [资源账本](manifests/resource_ledger.json) · [终态验证](manifests/verification.json) · [交付 SHA256](SHA256SUMS)

每格 200 条独立请求。三 Seed 的权重固定为 P93 已选定模型。P96 重构及两个代理都执行在 CPU。GPU0、GPU6 仅参与 compute-2 上的既有模型推理。全部未通过请求仍计入主要终点分母。
'''
    (H/"README.md").write_text(headline+links)
if __name__=="__main__":
    main()
