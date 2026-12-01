"""Build the paper-by-paper audit from primary-source receipts and P105 comparisons."""
from common105 import *

arch={x["id"]:x for x in rows(asset(103,"reports/P103_literature_catalog.csv"))}
curated=[x.split("|") for x in (D/"P105_prior_curated.psv").read_text().splitlines() if x]
fresh=[x.split("|") for x in (D/"P105_new_literature.psv").read_text().splitlines() if x]
direct={"1910.00760","2106.06189","22-0337","10.1186/s13321-019-0393-0"}
theory={"1312.6114","1509.00519","1705.11140","1705.09279","physics/9803008","1802.04537","1810.04152"}
output=[]
for ident,math,pop,same,difference in curated:
    l=arch[ident]
    output.append(dict(identifier=l["identifier"],paper_id=ident,title=l["title"],authors=l["authors"],year=l["year"],
        venue=l["venue"],publication_status=l["publication"],primary_url=l["primary_source"],method_location=l["method_locator"],
        code=l["official_code"],core_algorithm=l["mechanism"],math_target=math,probability_space=pop,
        equivalence_domain=pop,estimation_method=l["mechanism"],same=same,different=difference,
        overlap="直接机制先例" if ident in direct else "部分重叠或对照",source_status="P103 原文收据复核 + P105 目标对照",
        access_date=l["accessed"]))
for ident,title,au,year,venue,pub,link,section,code,mechanism,space,same,diff in fresh:
    output.append(dict(paper_id=ident,identifier=("arXiv:"+ident if "." in ident and len(ident.split(".")[0])==4 and ident[:4].isdigit() else ident),
       title=title,authors=au,year=year,venue=venue,publication_status=pub,primary_url=link,method_location=section,code=code,
       core_algorithm=mechanism,math_target=mechanism,probability_space=space,equivalence_domain=space,estimation_method=mechanism,
       same=same,different=diff,overlap="直接机制先例" if ident in direct else ("通用估计先例" if ident in theory else "部分重叠或对照"),
       source_status="P105 查原文，期刊元数据与预印本分开",access_date="2026-11-29"))
assert len(output)==len({x["title"] for x in output})>=30
emit(R/"P105_literature_catalog.csv",output)
note=["# P105-G · 文献与机制重复",f"共 {len(output)} 篇，{len(fresh)} 篇新增原文核查，{len(curated)} 篇复核 P103 的原文收据并从边际目标重新归类。ICML 2021 Order Matters 与 JMLR 2023 扩展共享研究路线，不能当作两个独立算法发现。代码未能确认的保留未核查。"]
for title, selection in (("对象边际与顺序",direct),("概率估计和下界",theory)):
    note.append("## "+title)
    for x in output:
        if x["paper_id"] in selection:
            note.append(f'- **{x["title"]}**（{x["venue"]} {x["year"]}）。{x["same"]}。{x["different"]}。 [{x["method_location"]}]({x["primary_url"]})')
note+=["## 材料、相邻方向及定位", "MatterGPT 对条件 SLICES 教师强制，SLICES表示使用周期商图和电压；MatterGen、CDVAE、DiffCSP、FlowMM 则原生在周期结构空间建模。后者发表的结构评价不构成任何 SLICES 字符串估计器的有效性证明。CrystalFormer 的空间群/Wyckoff 序列、CrystalLLM 与 FlowLLM 也提供不同表示的生成对照。 [MatterGPT](https://arxiv.org/abs/2408.07608) · [SLICES](https://www.nature.com/articles/s41467-023-42870-7) · [FlowMM](https://arxiv.org/abs/2406.04713)",
"**查重结论** 普通图的顺序边际化和自动同构修正、分子的有限 SMILES 概率求和、变分和重要性边际各有直接先例。当前以已知排列集合做 logsumexp 的实现还与 P63 完全对应。潜在独立贡献需要可审计的周期电压等价域完整性证明和高效估计器，并给出超出已有方法的产出证据。",
"[逐篇目录与代码出处](P105_literature_catalog.csv)"]
(R/"P105_ecml_related_work.md").write_text("\n\n".join(note)+"\n")
print(len(output),len(fresh),len(curated))
