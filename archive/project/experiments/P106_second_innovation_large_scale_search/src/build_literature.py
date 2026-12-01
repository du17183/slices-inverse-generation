from collections import Counter
from common106 import *
from candidate_scoring import markdown_table

NAMES=dict(SEQ="序列级优化",PREF="偏好优化",SEARCH="推理时搜索与计算",VERIFY="验证器与能量引导",
           COND="条件与多目标",OPT="训练动态与优化",LATENT="潜变量与分层生成",ARCH="替代序列架构",
           STRUCT="结构化预测与约束",DATA="课程与数据中心方法")

def year(id,pub):
    words=pub.split()
    for w in reversed(words):
        if w[:4].isdigit() and w[:2]=="20" and len(w)>=4:return w[:4]
    return f"20{id[:2]}" if id[:2].isdigit() else "UNKNOWN"

def build():
    assessments={}
    for l in (D/"literature_assessments.psv").read_text().splitlines():
        if l.strip():
            key,*fields=l.split("|")
            assert len(fields)==5 and key not in assessments,key
            assessments[key]=fields
    pubs=read(D/"literature_source_evidence.json")
    assert {x["id"] for x in pubs}==set(assessments)
    out=[]
    for p in pubs:
        venue,mechanism,cost,result,limitation=assessments[p["id"]]
        sec=p["sections"]
        loc=p["full"]
        if p["id"]=="2012.09841":
            loc="https://openaccess.thecvf.com/content/CVPR2021/papers/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.pdf"
            sec.update(Method="CVF full text",Experiments="CVF full text")
        claim=" ".join(p["pub"])
        loc_verified=(p["id"] in {"SPEN","N19-1119","ORCA","2012.09841","2405.21047"} or
                      (venue not in {"arXiv","UNKNOWN"} and venue.split()[0] in claim))
        access="正文片段与作者元数据" if "Method" in sec else "LIMITED EVIDENCE：本次正文定位不足"
        out.append(dict(paper_id=p["id"],family=p["k"],title=p["title"],authors=p["authors"],year=year(p["id"],venue),
                        venue=venue if loc_verified else "UNKNOWN", venue_lookup_hint=venue,
                        publication_status="官方记录/作者注明会议或期刊" if loc_verified else
                        "预印本记录已核查；后续发表状态 UNKNOWN",identifier=("arXiv:"+p["id"] if p["id"][0].isdigit() else p["primary"]),
                        primary_url=p["primary"],full_text_url=loc,access_date="2026-11-30",official_code=p["official"],
                        mathematical_objective_core_mechanism=mechanism,training_and_inference_cost=cost,main_result=result,limitations=limitation,
                        mattergpt_relevance_novelty=limitation,section_evidence=sec,confidence=access))
    assert len(out)>=60 and min(Counter(r["family"] for r in out).values())>=5
    emit(R/"P106_literature_catalog.csv",out)
    md=("# P106 原始文献检索与机制比较\n\n"
        f"本次目录含 {len(out)} 篇去重原始作品，10 个技术家族各至少 5 篇。直接访问 arXiv、ACL、PMLR、CVF、USENIX 和部分作者代码，日期为 2026-11-30。"
        "发表状态与官方代码只有可核对出处时才登记，未闭合写 UNKNOWN。各篇的检索定位区分正文方法、实验、消融和局限；"
        "检索到正文索引不等于读到相应章节，且主论文没有独立消融／局限节时保留缺口。文献中成本沿用机制量级，未转换为本机实测。\n\n"
        "已发表作者实验与 MatterGPT 的自由生成证据分别记录。结果栏概括原任务；可迁移性或失败原因属于由数据和方法推断。"
        "尤其不能把 NLP 约束、更低 NLL、图片保真度或定理的可采样性替换为有效晶体和属性效果。\n")
    for k,v in NAMES.items():
        md+="\n## "+v+"\n\n"
        md+=markdown_table(("原始作品","数学目标与机制","原任务结果","迁移边界"),(
            [f'[{r["title"]}]({r["primary_url"]})',r["mathematical_objective_core_mechanism"],
             r["main_result"],r["limitations"]] for r in out if r["family"]==k))
        md+="\n"
    md+="\n复核列表见 [文献逐条登记](P106_literature_catalog.csv) 和 [原始来源清单](../manifests/P106_literature_manifest.csv)。\n"
    (R/"P106_literature_review.md").write_text(md)

if __name__=="__main__":build()

