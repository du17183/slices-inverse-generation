"""Reproducible analyst ranking; all evidence and trainable gates remain separate."""
import csv
from common43 import M,HERE,tab

def rows(path):
    with (M/path).open() as f:
        return list(csv.DictReader(f,delimiter="\t"))
refs={q["id"]:q for q in rows("literature.tsv")}
r=rows("candidates.tsv")
maxima=(25,20,20,15,15,5)
for q in r:
    s=list(map(int,q["scores"].split(",")))
    assert len(s)==6 and all(0<=x<=y for x,y in zip(s,maxima))
    q["total"]=sum(s)
r.sort(key=lambda q:(-q["total"],-int(q["scores"].split(",")[4]),q["id"]))
for i,q in enumerate(r,1):
    q["rank"]=i
assert len(r)==20
tab(M/"candidate_ranking.csv",r)
text=["# P43｜20 个候选的量化排序","",
"【主观估计】沿用户六项权重，分别赋予算法属性/开源便利/算力实现/独立性/可量化/答辩 25/20/20/15/15/5 的上限。同分时可量化分高者先，仍同分按 ID。仅排序价值，不覆盖实际放行。GPU 时为候选小规模适配单线，正式对照另计。每张卡链接对应已浏览的论文/仓库，训练与权重可得性取同源核查条目。","",
"| 排名 | 候选 | 分项 | 总分 | 可执行最小改动与权重复用 | 首检 GPU·h | 基线或消融 | 否决风险/停止规则 |","| ---: | --- | --- | ---: | --- | ---: | --- | --- |"]
for q in r:
    links=" / ".join(f"[{vid}](P43_literature_and_open_source_audit.md)" for vid in q["refs"].split(","))
    text.append(f"| {q['rank']} | {q['id']} {q['name']} · {links} | {q['scores']} | {q['total']} | {q['edit']}；{q['reuse']} | {q['gpu']} | {q['control']} | {q['stop']} |")
text+=["","## 前五名的取舍","",
"1. **B09 完整事件遮蔽。** InCoder 的因果重排能复用当前双流解码器，T5 用来提供跨度控制。CPU 主结果 ΔNLL −0.2803 nat、完整边 +6.15 pp。只改掩码分组，保留原词表，以 A 支持集只做复核。P44 比较等预算 D0、D2 与布局控制，失败即停止。","",
"2. **B12 图依赖恢复。** GraphMAE 的图遮蔽启发锚点边，但生成器只使用因果前缀。先作为 B09 的单一消融，遮盖带来的 layout 聚束需与真实图依赖剥离。D5 NLL 低于 D3，完整边恢复低于 D3。未通过匹配邻域消融不能独立放行。","",
"3. **B14 整边行为。** 一次隐藏两个端点与周期标签，可直接解释完整三元组恢复。禁止利用隐藏元素/端点真值做配置。与 B09 比较取消节点遮蔽是否更稳，收益相同则保留一条方法。","",
"4. **B11 结构依赖分级遮蔽。** 补查模型是使用端点邻域还是缺失位置相关性。测试匹配间隔下的边恢复、长序列和 EOS；把事件波及范围的规则作为掩码消融，避免作为独立论文点。","",
"5. **A02 全局事件 + 局部词元双层。** BLT/MEGABYTE 的层次模型提供对照；真实 SLICES 事件对应不同槽长，原 head 仅用在低层。若继续，先证明对同支持、同参数平坦模型的联合收益。本轮 A 主门 FAIL，停止进入训练。","",
"B09/B12/B14/B11 都属于一种训练机制的控制或替代，不能主张有四个独立创新。A02 有实质机制差别，但本轮没有正面结果。"]
(HERE/"reports/P43_candidate_ranking.md").write_text("\n".join(text)+"\n")
