from common103 import *

TRANSFER={
"1802.08773":("图生成顺序","以 BFS 排列为序列基线","普通图的节点边序列没有周期电压"),
"2001.09382":("局部约束生成","部分图条件和价态检查与在线合法支持","价态和图概率不能定义周期图的 E3"),
"2102.01189":("离散图生成","用离散图概率建模并比较局部约束","可逆流的顺序合同不同于显式等价边际"),
"2212.01842":("置换不变生成","对照先天不变的图分布","连续时间逆扩散没有自回归前缀"),
"2001.08184":("规范序列生成","最小 DFS 码可作无学习规范化基线","非周期图且规范码的模型收益需另验"),
"1910.00760":("顺序边缘化","近似边缘的显式排序对照","普通有限图块不覆盖周期 chart 轨道"),
"2106.05234":("等变结构编码","最短路位置和边编码作为既有代表","完整图偏置会越过生成当前前缀"),
"2205.12454":("等变结构编码","局部消息与全局 Transformer 同容量对照","图编码不保证两个不同部分图等信息"),
"2209.14734":("置换不变生成","固定预算的图生成机制对照","离散去噪不同于轨道概率求和"),
"2109.05093":("合法前缀解码","对照不更新模型的独立 C2 合法集合","过滤 token 不能估计错误传播"),
"2408.07608":("晶体生成","共同词表、同样结构条件作原生基线","本轮只使用归档，无新训练或生成"),
"2312.03687":("晶体生成","用显式几何生成做表示域对照","独立的扩散字段不对应 SLICES 顺序"),
"2403.15734":("晶体生成","有约束变量的自回归可比较","Wyckoff 与几何变量不同于周期多重边"),
"2110.06197":("晶体生成","结构级去重和形成能参考","VAE 扩散与本轮序列目标不同"),
"2309.04475":("晶体生成","原子级和周期晶格等变参考","不优化多轨序列似然"),
"2406.04713":("晶体生成","周期黎曼流可作显式几何生成参照","无 autoregressive prefix exposure"),
"2307.04340":("晶体生成","CIF tokenization 的不同序列域可作对照","SLICES 周期图与 CIF 物理坐标信息不同"),
"2410.23405":("晶体生成","基分布与后续几何精修应分别对照","不同于用等价视图修复序列概率"),
"SLICES":("周期晶体表示","保留原生编码、边槽与 SLI2Cry 几何边界","可实证的编码逆映射受重构选择与几何容差限制")
}

def build():
    meta=read(D/"P103_literature_metadata.json")
    with (D/"P103_literature_notes.psv").open() as f:
        a=list(csv.DictReader(f,delimiter="|"))
    out=[]
    for q in a:
        j=q["id"]
        out.append(q|meta[j]|dict(identifier="arXiv:"+j,metadata_source="https://arxiv.org/abs/"+j,
                      source_scope="新核对",accessed="2026-11-29"))
    p=auth(102,"reports/P102_literature_catalog.csv")
    for r in rows(p):
        if r["id"] not in TRANSFER:continue
        a,s,d=TRANSFER[r["id"]]
        out.append(dict(id=r["id"],category=a,year=r["year"],venue=r["venue"],publication=r["publication"],primary_source=r["body"],
                     method_locator=r["locator"],official_code=r["official_code"],mechanism=r["mechanism"],same=a,different=d,transfer=s,
                     overlap="该先例的核心机制已经发表或公开，迁移需另证",
                     title=r["title"],authors=r["authors"],identifier=r["identifier"],metadata_source=r["metadata_source"],
                     source_scope="复用 P102 原文核查收据",accessed=r["accessed"]))
    assert len(out)==len({q["id"] for q in out})==44
    csvout(R/"P103_literature_catalog.csv",out)
    lines=["# P103 文献核查","","44 篇中 25 篇新核对，另 19 篇复用 P102 的原文核查并重新对照 P103。完整题名、作者、出版状态、标识符、实现入口、方法定位、相同点、区别、移植价值和重复创新风险见 [逐篇目录](P103_literature_catalog.csv)。无法确认作者代码的项目单列。",""]
    for c in dict.fromkeys(r["category"] for r in out):
        lines.extend([f"## {c}",""])
        for r in (q for q in out if q["category"]==c):
            lines.append(f"- **{r['title']}**（{r['year']}，{r['venue']}，{r['publication']}）。{r['mechanism']}。P103 可用于{r['transfer']}。边界是{r['different']}。 [原文方法 {r['method_locator']}]({r['primary_source']})")
        lines.append("")
    lines.extend(["## 决策相关的重复机制","",
       "REVA 对应已有结构增强和 P29。ECML 与精确图序列化的边缘化直接对照，P63 已验证针对该数据的有效视图权重塌缩。"
       "SACL 需要通过精确图对齐及同组成困难负例，GraphCL 和 P20 的对照已排除把朴素视图对比当成新算法。"
       "对自有前缀做蒸馏必须先有合法且定义完整的教师，DAgger、GKD 及 P37 是直接前作。"])
    (R/"P103_literature_review.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    build()
