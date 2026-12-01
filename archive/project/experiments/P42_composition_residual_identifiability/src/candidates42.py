"""Render auditable literature-backed candidate cards and fixed weighted ranks."""
import csv
from common42 import HERE,DATA,table

def load_tsv(p):
    with p.open(newline="") as f:return list(csv.DictReader(f,delimiter="\t"))

refs={r["id"]:r for r in load_tsv(DATA/"literature_registry.tsv")}
rows=load_tsv(DATA/"candidates.tsv")
weights=(25,20,20,15,15,5)
for r in rows:
    f=list(map(int,r["scores"].split("/")))
    assert len(f)==6 and all(0<=v<=5 for v in f)
    r["score"]=sum(a*b/5 for a,b in zip(f,weights,strict=True))
rows=sorted(rows,key=lambda r:(-r["score"],-int(r["scores"].split("/")[4]),r["id"]))
table(DATA/"ranked_candidates.csv",[dict(rank=i,**r) for i,r in enumerate(rows,1)])
add={
    "C11":"先报告留出组成的索引未覆盖率、成分键冲突与三维近重复。已知组成只允许 Train 图索引，目标候选同结构邻居剔除。低成本可作为统计或检索基线，在只有两个锚点的当前验证不能过门。",
    "C14":"索引键由已提交 prefix 构成，值为观测下一 Token。P42 只定位源码思路。若数据资格将来通过，必须单测排序、尾部重复、C2 合法集同形、零混合权重的样本一致和单位候选成本。与 P17 的额外可训练 cross-attention 路径分开。",
    "C13":"将独立原型的数量、来源与物性区间先冻结。图原型只编码周期与拓扑，不把验证结构引入。与 P41 粗节点—边计数不同，仍要验证结构信息在组内有代表性。多原型不会自动变成新颖晶体。",
    "A1":"给定 C 时 r 与 e 可逆，真正额外收益来自损失尺度或训练归纳偏置。强对照必须同条件、同数据和同架构；配对报告同组成的排序、生成命中与几何。CPU 未过门，未来工作量仅供规划。",
    "A2":"关闭时应逐位置恢复原 logits，正常时检查因果缓存与属性支路不泄露完整图。只训练新参数，配对同容量静态输入、原条件与增量 r；即使工程通过也不能借用 P17 或 P40 结果做生成证明。",
}
out=["# P42 十五个候选的加权筛查",
     "【主观估计】排序只用于文献匹配与工程筛查，P42 的正式 H1–H3 阶段均 BLOCKED。算法／开源／实现／可区分／可测／答辩六项 0–5，权重 25/20/20/15/15/5。同分看可测，末按 ID。全部算力为有独立放行时的单卡规划量级，参考 P40 的生成速度，未经实测、没有授权。",
     "| 排名 | 概念候选 | 六项分 | 总分 | 当前止损 |","|---:|---|---|---:|---|"]
for i,r in enumerate(rows,1):
    out.append(f'| {i} | {r["name"]} | {r["scores"]} | {r["score"]:.0f} | {r["stop"]} |')
for i,r in enumerate(rows,1):
    out.extend(["",f'## {i}. {r["name"]}',
       f'【由数据推断】迁移设想为{r["transfer"]}。涉及 {r["module"]}。训练与假设成本为{r["train_cost"]}。',
       f'待检验对照为{r["ablation"]}。主要风险为{r["failure"]}。停止条件为{r["stop"]}。'])
    if i<=5:out.append(add[r["id"]])
    for ref in r["ref"].split(","):
        a=refs[ref]
        code=f' · [代码]({a["code"]})' if a["code"] else ""
        out.append(f'原方法 {a["title"]}，{a["authors"]}，{a["venue"]}。{a["original"]}。{a["code_status"]}，训练 {a["train"]}，权重 {a["weights"]}。 [论文]({a["paper"]}){code}')
(HERE/"reports/P42_top_candidates.md").write_text("\n\n".join(out[:2])+"\n\n"+"\n".join(out[2:])+"\n")
