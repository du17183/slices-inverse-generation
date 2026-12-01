from core112 import *
from analysis112 import selection,averages
def main():
    ident={r["target_id"]:r for r in read(P111/"manifests/test_targets.json")}
    raw=[p for p in read(P111/"data/test/pools.json") if p["policy"]=="default"]
    results=[]
    all_rows=[]
    for k in (4,6,8):
        dd=[next(r for r in selection(p,k,3) if r["method"]=="D4-Fallback") for p in raw]
        for r in dd:
            w=ident[r["target"]]
            assert w["composition"]==r["composition"]
            r.update(atoms=len(w["atom_symbols"]),element_n=len(set(w["atom_symbols"])),target_energy=w["target"],system=w["system"])
        all_rows.extend(dd)
        for label,fn in [
            ("all",lambda r:"all"),("element count",lambda r:str(r["element_n"])),("system",lambda r:r["system"]),
            ("target eform",lambda r:"≤−1.5" if r["target_energy"]<=-1.5 else "≤−.75" if r["target_energy"]<=-.75 else ">−.75"),
            ("nodes",lambda r:"2–6" if r["atoms"]<=6 else "7–12" if r["atoms"]<=12 else "13–20"),
            ("P0 eligible count",lambda r:str(r["eligible_n"]))]:
            bin=defaultdict(list)
            for r in dd:bin[fn(r)].append(r)
            for c,g in sorted(bin.items()):
                results.append(dict(K=k,attr=label,bin=c,targets=len({r["target"] for r in g}),blocks=len(g),
                   fallback=sum(r["fallback"] for r in g),selected_slots=len(g)*3,
                   fallback_rate=sum(r["fallback"] for r in g)/(len(g)*3),P0_MAE=averages([r["pool_mean_P0_MAE"] for r in g])))
    emit(D/"history/D4_fallback_strata.csv",results)
    emit(D/"history/D4_pool_attribution_by_target.csv",all_rows)
    assert sum(r["fallback"] for r in all_rows if r["K"]==8)==525
    print([r for r in results if r["attr"]=="all"])
if __name__=="__main__":main()
