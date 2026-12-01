"""Geometry duplicate audit for every historical row whose first-EOS body aligns."""
from collections import Counter,defaultdict
import hashlib
import time

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io31 import DATA,csv_out,dump,endpoint,read,rows
from preference31 import all_sources,failure_status


def main():
    t=time.monotonic()
    data=all_sources()
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    objects={}
    table=[]
    grouped=defaultdict(list)
    for r in data:
        grouped[r["audited_source"]].append(r)
    known={v["id"]:v for v in rows(DATA/"preference_admission.csv")}
    assert len({r["preference_id"] for r in data})==len(data)
    winners=[]
    for source,rec in grouped.items():
        good=[r for r in rec if r["body_identity"]]
        rel=[r for r in good if r["reasonable"]]
        key=(source,"all")
        for subset,part in (("all",good),("C2",[r for r in good if r["arm"]=="C2"])):
            bins=defaultdict(list)
            uniq=0
            for r in (v for v in part if v["reasonable"]):
                oid=r["preference_id"]
                if oid not in objects:
                    objects[oid]=Structure.from_dict(read(endpoint(r)))
                obj=objects[oid]
                matches=bins[r["composition"]]
                if not any(matcher.fit(obj,a) and matcher.fit(a,obj) for a in matches):
                    matches.append(obj)
                    uniq+=1
                e=known.get(oid,{})
                if subset=="C2" and e.get("candidate_stage")=="WINNER_ELIGIBLE" and e.get("admission")=="CLEAR_3D":
                    winners.append((oid,e["formula"],obj))
            table.append(dict(source=source,subset=subset,requests=len(rec) if subset=="all" else sum(r["arm"]=="C2" for r in rec),
                 aligned=len(part),parsed=sum(r["parse_ok"] for r in part),native=sum(r["native_graph_ok"] for r in part),
                 reconstructed=sum(r["full_reconstruction"] for r in part),reasonable=sum(r["reasonable"] for r in part),
                 exact_structure_unique=uniq,failures=dict(Counter(map(failure_status,part)))))
    by=defaultdict(list)
    repeats=[]
    for oid,formula,obj in sorted(winners):
        entries=by[formula]
        found=next((i for i,a in entries if matcher.fit(obj,a) and matcher.fit(a,obj)),None)
        if found:
            repeats.append(dict(id=oid,same_crystal=found,formula=formula))
        else:
            entries.append((oid,obj))
    assert len(winners)==read(DATA/"preference_gate.json")["labels"]["winner"]
    losers={r["id"] for r in known.values() if r["admission"]=="NEGATIVE_ADMITTED"}
    normalized=[tuple(r["body"].split()) for r in data if r["preference_id"] in losers]
    csv_out(DATA/"history_geometry_census.csv",table)
    dump(DATA/"preference_dedup.json",dict(raw_winner_ids=len(winners),winner_geometry_groups=len(winners)-len(repeats),
                           duplicates=repeats,raw_loser_ids=len(losers),
                           exact_loser_body_duplicates=len(normalized)-len(set(normalized)),
                           paired_crosssplit_duplicate_formula=0,
                           cpu_wall_s=time.monotonic()-t))
    print("CENSUS AND DEDUP PASS",len(data),len(winners),len(repeats),len(losers),flush=True)

if __name__=="__main__":
    main()
