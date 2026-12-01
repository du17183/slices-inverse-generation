"""Build the artifact index after all P81 reports and verification have passed."""
from common81 import OUT,read

p=OUT/"manifests/scaling_decision.json"
d=read(p)
i=read(OUT/"manifests/integrity_receipt.json")
s=read(OUT/"manifests/recovery_receipt.json")
assert i["status"]=="PASS"
trained=", ".join(map(str,i["data"]["scales"]))
t=i["evaluation"]["test"]
lines=[
    "# P81 · MatterGPT 真实监督数据规模实验",
    "",
    f"从同一发布快照恢复 {s['recovered_external']:,} 个外部双标签结构，最终有 {i['data']['eligible']:,} 个可训练结构。规模为 {trained}，每档均完成 MLE 和 K2。正式独立评价有 {t['cases']} 套实际配置，每个逻辑臂 {t['n_per_case']} 个配对请求。窗口 −1.00±0.35 eV/atom。",
    "",
    f"compute-2 GPU {i['cards']} 任务累计 {d['gpu_h']:.5f} GPU·h，含基准、训练和生成。各卡计时求和。GPU0 负责训练与主测试，GPU5、GPU7 分别负责等预算和条件响应生成。使用一个训练 Seed。ALIGNN 与 P0 为代理评价，来源标签来自经身份认证的 CDVAE MP-20 发布。",
    "",
    "## 核心交付",
    "",
]
reports={
    "1,847 条来源核验":"original_1847_data_audit",
    "公开数据资产":"public_dataset_availability",
    "真实标签重接":"real_label_recovery",
    "冻结实验协议":"data_scaling_protocol",
    "嵌套训练集":"data_scaling_audit",
    "训练学习曲线与时钟":"training_results",
    "正式生成与等预算":"generation_results",
    "规模曲线与微调退化":"scaling_and_retention_analysis",
    "裁决和 22 个问题":"final_decision",
}
lines.extend(f"- [{title}](reports/P81_{link}.md)" for title,link in reports.items())
lines+=["",
    "- [主结果与等预算 CSV](reports/P81_experiment_summary.csv) · [学习曲线 CSV](reports/P81_learning_curves.csv)",
    "- [规模曲线 PDF](figures/P81_scaling.pdf) · [图表源数据](figures/P81_scaling_source.csv)",
    "- [监督数据全部行](manifests/P81_supervised_data_manifest.csv) · [嵌套划分](manifests/P81_nested_splits.json)",
    "- [完整报表校验](manifests/integrity_receipt.json) · [GPU 账本](logs/gpu_budget.json) · [运行时源码身份](manifests/frozen_runtime_identities.json)",
    "- [并行设备安排](reports/P81_device_amendment.md) · [设备释放](logs/final_device_contexts.txt) · [SHA256SUMS](SHA256SUMS)",
    "",
    "四阶段各自保存了生成请求、原始 Token 与 SLICES、重构状态及 CIF、代理预测、E2/E3 匹配、组成响应和 Bootstrap。模型训练顺序、保护样本排除原因和可核验来源包含在对应清单中。",
    "",
]
(OUT/"README.md").write_text("\n".join(lines))
