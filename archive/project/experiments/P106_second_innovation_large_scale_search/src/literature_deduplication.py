from common106 import *

def run():
    lib=rows(R/"P106_literature_catalog.csv")
    assert len({r["primary_url"] for r in lib})==len(lib)>=60
    assert len({r["paper_id"] for r in lib})==len(lib)
    candidates=rows(R/"P106_algorithm_candidate_catalog.csv")
    names={"novelty":"缺少不被已核查先例覆盖的机制",
           "supervision":"监督或效应的可靠性缺口","effect":"历史池可检验的生成/吞吐增益不足或未知",
           "C2":"与 C2 局部合法性机制重叠","compute":"资源合同未认证"}
    items=[]
    for c in candidates:
        flags=c["blocked_gates"].split(";") if c["blocked_gates"] else []
        items.append(dict(id=c["candidate"],name=c["name"],provenance=c["source_urls"],history=c["prior_work"],
            formula=c["objective"],mechanism=c["mechanism"],C2=c["with_C2"],K2=c["with_K2"],PRA=c["with_PRA"],
            blocked_gates=c["blocked_gates"],reason="；".join(names[x] for x in flags),decision=c["admission"]))
    emit(R/"P106_novelty_comparison.csv",items)
    emit(M/"P106_literature_manifest.csv",({k:r[k] for k in ("paper_id","primary_url","full_text_url","access_date","official_code","section_evidence")} for r in lib))

if __name__=="__main__":run()

