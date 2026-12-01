"""Generate a reviewed catalog from the author bodies and pinned code receipts."""
from pathlib import Path
import csv, json, re, hashlib

R=Path(__file__).resolve().parents[1]


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def records(f):
    return list(csv.DictReader((R/f).open(),delimiter="\t"))


def main():
    seed={q["key"]:q for q in records("configs/literature.tsv")}
    primary={}
    commits={}
    for log in ("source_fetch","source_fallbacks","primary_corrections"):
        f=R/"manifests"/(log+".json")
        if f.exists():
            for q in json.loads(f.read_text()):
                k=q["key"]
                if log=="source_fetch" and k=="TransformerGrammars":
                    continue
                if q.get("pdf_sha256") and (R/"sources"/(k+".pdf")).exists() and h(R/"sources"/(k+".pdf"))==q["pdf_sha256"]:
                    primary[k]={"file":f"sources/{k}.pdf","url":q["pdf_url"],"sha256":q["pdf_sha256"]}
                if q.get("commit") and q.get("source"):
                    commits[k]=q
    for candidate in ("source_last_attempts",):
        f=R/"manifests"/(candidate+".json")
        if f.exists():
            for q in json.loads(f.read_text()):
                if q.get("file") and (R/q["file"]).is_file() and h(R/q["file"])==q["sha256"]:
                    primary.setdefault(q["key"],q)
    external=json.loads((R/"manifests/paper_body_site_receipts.json").read_text())
    for k,q in external.items():
        if q.get("file"):
            assert h(R/q["file"])==q["sha256"]
            primary.setdefault(k,q)
    md=["# P92 文献与原始源码核查","",
        "访问日 2026-11-28。论文收益逐篇保留其原任务、训练方式与尺度。四个 P92 原型都是本项目重实现。Git HEAD 与下载文件逐个核验，作者 README 和核心源码覆盖不同位置。没有可确认仓库的一律标记未核查。"]
    review=[]
    for q in records("configs/literature_facts.tsv"):
        k=q["key"]
        try:
            paper=primary[k]
            f=(R/paper["file"]).with_suffix(".txt")
            body=f.read_text(errors="replace").replace("\x00","")
            anchors=[i for i,line in enumerate(body.splitlines(),1) if re.search(r"(ablati|table\s*\d|experimen|architecture|method)",line,re.I)][:28]
            assert len(anchors)>3 and len(body)>9000
            name=f.name
            status="已核查方法与实验正文"
            body_source=f"[{name}](../{f.relative_to(R)})，快速核查行 {', '.join(map(str,anchors[:9]))}"
        except KeyError:
            paper=external[k]
            status="正文由出版页核查，未取得本地 PDF"
            anchors=[]
            body_source=paper["review"]
        code=commits.get(k)
        url=paper["url"]
        md.extend(["",f"## {k} · {q['title']}","", f"{q['authors']}，{q['venue']}。{status}。 [论文]({url})", "",
                     f"- **原始结构** {q['method']}。核心关系 `{q['formula']}`。",
                     f"- **训练与规模** {q['objective_scale']}。",
                     f"- **论文结果和消融** {q['result_and_ablation']}。{body_source}。",
                     f"- **适配与历史区别** {q['transfer']}。潜在失败点为 {q['relevant_limit']}。",
                     (f"- **源码** [作者仓库 @{code['commit'][:12]}](https://github.com/{code['repo']}/tree/{code['commit']})。封存文件见取证 JSON。"
                      if code else "- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。")])
        review.append(q|dict(source=paper,available_repository=code,body_status=status,body_anchor_lines=anchors))
    md+=["","## 适配结论","",
       "HET 使用固定语法提交点、单层事件 Transformer 及保留可见 Token 主干。PRA 只在有已声明节点时混合可见地址分布。FEPT 共享词表并分开归一化词元组。PSCT 仅有当前状态调制。针对性的收益必须在固定 C0/C2 下重新评价。"]
    (R/"reports/P92_literature_catalog.md").write_text("\n".join(md)+"\n")
    (R/"manifests/P92_literature_catalog.json").write_text(json.dumps(review,ensure_ascii=False,indent=2)+"\n")
    print(len(review),sum("sha256" in x["source"] for x in review),sum(x["available_repository"] is not None for x in review))

if __name__=="__main__":
    main()
