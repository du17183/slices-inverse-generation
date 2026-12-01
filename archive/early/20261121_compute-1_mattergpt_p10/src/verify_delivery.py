"""Audit every final table against the locked inputs and request ledger."""
import math
import re
from collections import defaultdict

from shared import OUT, csv_rows, read_json


def main():
    rows=csv_rows(OUT/"equivalence/request_endpoint_classes.csv")
    raw=csv_rows(OUT/"Request_Endpoint_Mapping.csv")
    assert len({r["candidate_id"] for r in raw})==len(raw)==len(rows)==5200
    assert all(all(r[k]==s[k] for k in r) for r,s in zip(raw,rows,strict=True))
    assert sum(bool(r["E2"]) for r in rows)==4917
    endpoints=[r for r in rows if r["final_cif"]]
    assert len(endpoints)==3832
    assert len({r["final_cif"] for r in endpoints})==2449
    assert len({r["final_cif_sha256"] for r in endpoints})==2425
    assert sum(r["convergence_recorded"]=="True" for r in endpoints)==3294
    assert all(r["composition_match"]=="True" and r["E3_within_E2"] for r in endpoints)
    e1=defaultdict(set)
    byte_classes=defaultdict(set)
    for r in rows:
        if r["E1"]:
            e1[r["E1"]].add(r["canonical_slices"])
        if r["final_cif_sha256"]:
            byte_classes[r["final_cif_sha256"]].add(r["E2"])
    assert len(e1)==3485 and all(len(x)==1 for x in e1.values())
    assert all(len(x)==1 for x in byte_classes.values())
    assert len({r["E2"] for r in rows if r["E2"]})==3474
    assert len({r["E3_within_E2"] for r in endpoints})==2418
    assert sum(r["terminal_bandgap_alignn_eV"]!="" for r in endpoints)==373
    assert all(r["PROPERTY_LABEL_INDEPENDENT"]=="False" for r in csv_rows(OUT/"Request_Data_Quality.csv"))
    assert len(csv_rows(OUT/"equivalence/E3_within_E2_pairs.csv"))==7
    assert len(csv_rows(OUT/"equivalence/stage_geometry_pairs.csv"))==21
    assert read_json(OUT/"equivalence/correctness_summary.json")["directional_cases"]==704
    costs=csv_rows(OUT/"replay/physical_stage_costs.csv")
    assert len(costs)==len({r["decode_physical_identity"] for r in costs})==2502
    assert math.isclose(sum(float(r["decode_seconds"]) for r in costs),12556.616621000692)
    replay=csv_rows(OUT/"replay/EqualBudget_Replay.csv")
    picks=csv_rows(OUT/"replay/Replay_Selected_Request_IDs.csv")
    assert len(replay)==36
    totals=defaultdict(float)
    for r in picks:
        totals[r["cohort"],r["arm"],r["budget_fraction"]]+=float(r["seconds_charged"])
    for r in replay:
        assert float(r["budget_seconds"])+1e-7>=float(r["spent_seconds"])
        assert math.isclose(float(r["spent_seconds"]),totals[r["cohort"],r["arm"],r["budget_fraction"]])
    for arm in ("exact_raw_cache","E2_round_robin"):
        observed=[r["legacy_qualified_proxy_unique"] for r in replay if r["cohort"]=="historical_legacy_1000" and r["arm"]==arm]
        assert observed==["3","6","11","32"]
    assert (OUT/"audit/p9_before.sha256").read_text()==(OUT/"audit/p9_after.sha256").read_text()
    for source in OUT.rglob("*.md"):
        for link in re.findall(r"\]\(([^()]+)\)",source.read_text()):
            if link.startswith(("http://","https://","#")):
                continue
            path=source.parent/link.split("#",1)[0]
            assert path.is_file(),(source,link,path)
    print("PASS: 5200 joined requests; 3832 endpoints; E1/E2/E3 cardinalities; 704 tests; 2502 physical jobs; 36 replay arms; links; P9 archives")


if __name__=="__main__":
    main()
