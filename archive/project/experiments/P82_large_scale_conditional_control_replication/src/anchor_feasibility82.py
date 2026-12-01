"""Assess the predeclared support needed to run the P71 continuation diagnostic."""
from collections import defaultdict
from pymatgen.core import Composition
from core82 import OUT,rows,dump,save_csv

def main():
    doc={}
    ledger=[]
    for n in (1847,20000):
        for kind in ("formula","formula_nodes","formula_nodes_system"):
            groups=defaultdict(list)
            for r in rows(n):
                if not -2.35<=r["energy"]<=-.15:
                    continue
                k=(Composition(r["composition"]).reduced_formula,)
                if kind!="formula":
                    k+=(r["nodes"],)
                if kind=="formula_nodes_system":
                    k+=(r["system"],)
                groups[k].append(r)
            cohort=[]
            for k,rs in groups.items():
                if len(rs)<2:
                    continue
                lo=min(rs,key=lambda r:r["energy"])
                hi=max(rs,key=lambda r:r["energy"])
                cohort.append(dict(data_n=n,mode=kind,formula=k[0],nodes=k[1] if len(k)>1 else "",
                        system=k[2] if len(k)>2 else "",count=len(rs),low=lo["energy"],high=hi["energy"],
                        span=hi["energy"]-lo["energy"],low_group=lo["group"],high_group=hi["group"]))
            ledger.extend(cohort)
            doc[f"{n}_{kind}"]=dict(groups=len(groups),repeat_groups=len(cohort),
                    span_max=max((r["span"] for r in cohort),default=0.),
                    support_by_span={s:sum(r["span"]>=s for r in cohort) for s in (.1,.15,.2,.25,.35,.5)})
    rule=dict(min_groups=20,min_span=0.2,require_fixed_node_count=True,
              rationale="Two distinct labeled groups at same formula and cell node count; signal span >=0.20 eV/atom (roughly twice the 0.0909 eV/atom D1 ALIGNN MAE). Global target support and P71 no-future-edge prefix remain fixed.")
    eligible=doc["20000_formula_nodes"]["support_by_span"][.2]
    dump(OUT/"manifests/fixed_composition_feasibility.json",
         dict(rule=rule,summary=doc,eligible=eligible,outcome="FEASIBLE" if eligible>=20 else "INCONCLUSIVE_COVERAGE"))
    save_csv(OUT/"manifests/fixed_composition_label_spans.csv",ledger)
    print(doc,flush=True)

if __name__=="__main__":
    main()
