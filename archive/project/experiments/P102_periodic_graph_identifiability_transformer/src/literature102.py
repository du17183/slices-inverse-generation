"""Assemble the primary-source catalogue and citations from verified text."""
from common102 import *

EXTRA={
"DL2":dict(title="DL2: Training and Querying Neural Networks with Logic",authors="Marc Fischer, Mislav Balunović, Dana Drachsler-Cohen, Timon Gehr, Ce Zhang, Martin Vechev",id="PMLR 97:1931–1941",pub="https://proceedings.mlr.press/v97/fischer19a.html"),
"SYSTRE":dict(title="Identification of and symmetry computation for crystal nets",authors="Olaf Delgado-Friedrichs, Michael O’Keeffe",id="10.1107/S0108767303012017",pub="https://doi.org/10.1107/S0108767303012017"),
"BORCEA":dict(title="Periodic Body-and-Bar Frameworks",authors="Ciprian S. Borcea, Ileana Streinu, Shin-ichi Tanigawa",id="10.1137/120900265",pub="https://doi.org/10.1137/120900265"),
"SLICES":dict(title="An invertible, invariant crystal representation for inverse design of solid-state materials using generative deep learning",authors="Hang Xiao, Rong Li, Xiaoyang Shi, Yan Chen, Liangliang Zhu, Xi Chen, Lei Wang",id="10.1038/s41467-023-42870-7",pub="https://doi.org/10.1038/s41467-023-42870-7"),
}

def build():
    meta=read(D/"P102_literature_metadata.json")
    with (D/"P102_literature_notes.psv").open() as f:
        source=list(csv.DictReader(f,delimiter="|"))
    result=[]
    for row in source:
        i=row["id"]
        source=row["body"]
        a=EXTRA.get(i) or (meta[i]|dict(id="arXiv:"+i,pub="https://arxiv.org/abs/"+i))
        url=row["official_code"]
        result.append(dict(**row,title=a["title"],authors=a["authors"],identifier=a["id"],metadata_source=a["pub"],
           code_status="公开入口" if url.startswith("https://") else url,accessed="2026-11-29"))
    assert len(result)==len({r["id"] for r in result})>=40
    csvout(R/"P102_literature_catalog.csv",result)
    buf=["# P102 文献核查","","共核查 "+str(len(result))+" 篇。逐篇完整作者、标题、年份、出版状态、实现入口、证据定位及机制见 [文献目录](P102_literature_catalog.csv)。"
         "题名作者与出版原件或 arXiv 核对，机制根据正文的方法或定理归纳。Systre 的方法依据原论文元数据及作者项目资料交叉核对。DGL 的 DGMG 是公开实现入口。未核查的代码状态单列。核查日期 2026-11-29。",""]
    for cat in dict.fromkeys(r["category"] for r in result):
        buf.extend([f"## {cat}",""])
        for r in [s for s in result if s["category"]==cat]:
            buf.append(f"- **{r['title']}**（{r['year']}，{r['venue']}，{r['publication']}）。{r['mechanism']}。{r['p102_boundary']}。"
                       f" [正文 {r['locator']}]({r['body']})")
        buf.append("")
    buf.extend(["## 对候选的约束","",
        "CST 的图状态编码已有图 Transformer 和神经算法状态学习作先例。独立贡献需要一个从输入真实可得、对失败有新增解释力的观测状态。"
        "ICD 若只按连通性或闭合预算屏蔽下一 Token，最接近已有文法约束和 P73/P74 的可达性检查。"
        "周期刚性和全局刚性定理提供了严谨的命题前提，其秩作用于观测映射的导数。固定框架的坐标或边长条件在历史 SLICES 中缺失。"
        "直接生成晶格与坐标的晶体模型使用信息更丰富的输出表示，提出新观测表示时应当同时对照这些方法。"])
    (R/"P102_literature_review.md").write_text("\n".join(buf)+"\n")

if __name__=="__main__":
    build()
