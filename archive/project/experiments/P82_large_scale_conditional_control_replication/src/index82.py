"""Index P82's checked reports, physical artifacts and figure QA."""
from core82 import OUT,read

m=OUT/"manifests"
r=read(m/"integrity_receipt.json")
z=read(m/"decision.json")
assert r["status"]=="PASS" and r["cards"]==[0,6]
f=OUT/"figures"
for stem in ("P82_response_curves","P82_property_distributions"):
    assert read(f/f"{stem}.alignment.json")["verdict"]=="PASS"
    assert read(f/f"{stem}.collision.json")["verdict"]=="PASS"
    assert read(f/f"{stem}.glyph.json")["below_minimum_count"]==0
names=(
    ("协议和冻结数据","protocol"),
    ("训练曲线和独立早停","training_and_checkpoint_selection"),
    ("主目标三 Seed 与配对区间","multiseed_generation_results"),
    ("等时间与等 Token","equal_time_and_token_analysis"),
    ("四目标分布、宏平均与覆盖","multitarget_condition_control"),
    ("平衡置换、独立 NLL 与 Token 阶段","condition_intervention_results"),
    ("组成 Ridge、周期图与固定组成边界","composition_and_topology_analysis"),
    ("第二算法准入和历史去重","next_algorithm_recommendation"),
    ("最终裁决与 22 个问题","final_decision"),
)
links=[f"- [{title}](reports/P82_{key}.md)" for title,key in names]
counts=sum(x["counts"]["count"] for x in r["panels"].values())
test=r["panels"]["test"]
d=[
    "# P82 · 监督训练规模复验与形成能控制",
    "",
    f"九组训练和三 Seed 复验完成。主目标按每逻辑臂 {test['n_per_case']} 条评价，实际 {test['physical_cases']} 套配置。所有生成面板共 {counts:,} 条物理请求，另有 238 条独立真实序列的条件 NLL 和 Token 干预。大数据规模门为 {z['verdict']['scale']}。所有生成属性结论按冻结代理口径。",
    "",
    f"仅 compute-2 物理 GPU0、6，共用硬上限 4 GPU·h，实际累计 {z['gpu_h']:.5f} GPU·h。保留全部失败请求。固定组成辅助因真实标签覆盖不足，未占用 GPU。",
    "",
    "## 交付",
    "",
    *links,
    "",
    "- [完整试验摘要 CSV](reports/P82_experiment_summary.csv) · [各快照曝光 CSV](reports/P82_training_exposure.csv)",
    "- [四目标响应与结构产出图](figures/P82_response_curves.pdf) · [属性分布图](figures/P82_property_distributions.pdf) · [图注](figures/P82_captions.md)",
    "- [逐 Seed／逐请求统计](manifests/primary_and_matched_comparisons.json) · [条件 Bootstrap](manifests/condition_bootstraps.npz)",
    "- [身份及证据核验](manifests/integrity_receipt.json) · [GPU 账本](logs/gpu_budget.json) · [CUDA 释放核对](logs/final_device_contexts.txt) · [SHA256SUMS](SHA256SUMS)",
    "",
    "独立测试分组保留原 P27 CSV 身份。因历史事件预处理仅保存 train/val，本轮直接按同一原始 SLICES 解析测试 Token 和角色，保留首次缺失路径的诊断日志。P81 文件及裁决均保留。",
    "",
]
(OUT/"README.md").write_text("\n".join(d))
