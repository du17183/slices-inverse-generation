"""Explore replay of the N2 realized call caps with the unchanged N3 loss."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from objective import Energy,read_terms
from p21_common import gkeys
import recover as p21_recover
from competition_run import fit
from p22_data import OUT,arm_data,calibration,cohort,read,save,store


def one(mat):
    a,b=mat
    cid=a["candidate_id"]
    lim=[q["budget_used"] for q in a["optimizer_rounds"]]
    s,_,g,es,bundle,bands,ratio=arm_data(cid)
    owner=Energy(s.species,es,read_terms(bundle) if bundle else None,bands,ratio)
    t,meta=fit(s,g,owner,"N3",eval_limits=lim)
    gm,_,pred=p21_recover.endpoints(t,g)
    assert all(q["budget_used"]<=max(1,k) for k,q in zip(lim,meta["optimizer_rounds"],strict=True))
    return dict(id=cid,subset=a["subset"],N2=a["relation"],N3_original=b["relation"],
                N3_capped=gm["relation"],N2_evals=a["evals"],N3_original_evals=b["evals"],
                N3_capped_evals=meta["evals"],forced_cap_total=sum(map(lambda x:max(1,x),lim)),
                N2_false=len(a["competing_false"]),N3_original_false=len(b["competing_false"]),
                N3_capped_false=len(gkeys(pred)-gkeys(g)) if pred is not None else None,
                cap_meta=meta)


def main():
    assert read(OUT/"C_gate.json")["pass"]
    ids,focus,old,controls=cohort()
    calibration()
    t={(r["candidate_id"],r["arm"]):r for q in ("pilot","scale") for r in read(OUT/(q+"_C_results.json"))}
    with ProcessPoolExecutor(max_workers=6) as pool:
        out=list(pool.map(one,[(t[i,"N2"],t[i,"N3"]) for i in focus+controls],chunksize=1))
    store(OUT/"realized_budget_sensitivity.csv",out)
    agg={}
    for g in ("control","generated"):
        subset=[q for q in out if q["subset"]==g]
        agg[g]={a:sum(q[a]=="EQUIVALENT" for q in subset) for a in ("N2","N3_original","N3_capped")}
        agg[g].update(N2_calls=sum(q["N2_evals"] for q in subset),N3_capped_calls=sum(q["N3_capped_evals"] for q in subset))
    save(OUT/"budget_sensitivity_summary.json",agg)
    print(agg)


if __name__=="__main__":
    main()
