"""Render a browse-verified source inventory from run-local observations."""
import csv
from common43 import M,HERE

with (M/"literature.tsv").open() as f:
    entries=list(csv.DictReader(f,delimiter="\t"))
assert len(entries)==17 and len({r["repository"] for r in entries})>=10
out=["# P43 论文与开源代码核查","",
"【已直接核查】访问日期 2026-11-23。逐项查看论文或作者发布页、对应 GitHub 浏览页面以及相关 README/入口。权重状态指仓库里有公开链接或发布说明，未实际下载验证。L04 为第三方实现。成本是同项目 H20 上的小机制探针，按原 MatterGPT 的 5,137 万参数日志估算，未从外部论文的训练速度外推。","",
"概念区分为六组。MLM 用可双向的语境预测被遮位置；跨度恢复为连续空段的结构设计；DAE 从损坏输入恢复目标，可用不同网络；AR 用已见前缀因果地产生下一个单位；层次 AR 改变长程更新粒度并使用局部解码；图生成要明确图对象和等价，事件串保留序列化顺序。BART、T5、MASS 是 encoder–decoder，InCoder 是因果 decoder-only，GLM 的 blank 训练方案也不等同于普通 next-token。附件将 MASS 写作 ICML 2020，与 PMLR 的 ICML 2019 记录不一致，以 PMLR 为准。","",
"## 五个优先借鉴的设计","",
"1. **InCoder（L11）**。首选目标格式。保留因果解码器，把可见段放在左侧，把完整边答案移到提示后。P43 已导出 5,705 个等长打包测试。用原词表和位置适配器，以自由生成检验迁移。",
"2. **T5（L09）**。首选强阴性对照。把跨度长度和监督词元数固定，单独更换为事件掩码，区分通用恢复和 SLICES 事件收益。沿用本地架构，避免 encoder 增加成为混杂。",
"3. **GraphMAE（L14）**。结构依赖消融。需在 SLICES 上固定端点可见程度、度、槽位及缺失跨度分布，随机邻域的性能用于排除布局捷径。",
"4. **BLT（L02）**。层次设计参考。全局事件主干及局部原 Token 解码器分工。固定普通分块与同参数平坦模型是关键。当前 A 主门失败，未获可训练资格。",
"5. **Chemformer（L13）**。结构化化学序列的去噪与迁移先例。将分子字符串编辑换成周期三元组的完整遮盖，独立报告自由生成、几何与语法。不能声称已复现其论文数据或可直接载入其权重。","",
"## 核查条目","",
"| 编号、作者、发表 | 原任务和真实架构 | 训练、数据和权重公开状态 | SLICES 迁移、兼容性 | 首检 GPU·h（估计） |","| --- | --- | --- | --- | --- |"]
for r in entries:
    pubs=f"{r['id']} {r['authors']} · {r['venue']} · [{r['title']}]({r['paper']})"
    source=f"{r['training_and_assets']}。[GitHub]({r['repository']})"
    out.append(f"| {pubs} | {r['model_task']} | {source} | {r['transfer']}。{r['weight']}。 | {r['estimated_first_gpu_h']} |")
out+=["","外部代码均仅浏览。新方法脚本直接从本地语法和历史权重接口开发。什么叫可复用以形状、语义及真实目标三者共同成立为准。"]
(HERE/"reports/P43_literature_and_open_source_audit.md").write_text("\n".join(out)+"\n")
