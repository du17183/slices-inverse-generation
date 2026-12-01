"""Cross-check stage-level C2 evidence and causal prefix histories with no decoding."""
from collections import Counter,defaultdict
import time

from common102 import *
from periodic_graph_analysis import parse,chronological


def main():
    t=time.monotonic()
    p73=rows(auth(73,"reports/P73_per_request_failure_attribution.csv"))
    historical=[]
    for arm in ("C0","C2"):
        a=[q for q in p73 if q["arm"]==arm]
        assert len(a)==1500
        historical.append(dict(arm=arm,n=len(a),eos=sum(r["S1"]=="EOS" for r in a),
            native_pass=sum(r["S4"]=="PASS" for r in a),cif_written=sum(r["S5"]=="CIF_AVAILABLE_VERIFIED" for r in a),
            geometry_reasonable=sum(r["S7"]=="PASS" for r in a),known_disc_among_native=sum(r["S4"]=="PASS" and
                (r["graph_components"].isdigit() and int(r["graph_components"])>1) for r in a),
            missing_comp_among_native=sum(r["S4"]=="PASS" and not r["graph_components"].isdigit() for r in a)))
    prefix=[]
    for tag in ("P96_P92","P96_P93","P101","D20000"):
        out=[]
        with (D/f"{tag}.jsonl").open() as f:
            for line in f:
                r=json.loads(line)
                if tag!="D20000" and r["native"] is not True:
                    continue
                e,g=parse(r["raw"])
                d=chronological(e,g)
                assert d["components_final"]==r["k"]
                out.append(dict(sample_id=r["sample_id"],nodes=len(e),edges=len(g),**d))
        csvout(D/f"P102_prefix_{tag}.csv",out)
        connected=[r for r in out if r["nodes"]>1 and r["components_final"]==1]
        prefix.append(dict(cohort=tag,n=len(out),k=Counter(r["components_final"] for r in out),connected=len(connected),
              first_connection_after_half=sum(r["first_connected_edge"]>r["edges"]/2 for r in connected),
              first_connection_final_edge=sum(r["first_connected_edge"]==r["edges"] for r in connected),
              first_connection_median_fraction=sorted(r["first_connected_edge"]/r["edges"] for r in connected)[len(connected)//2]))
    classes=[]
    mixed=[]
    for p in sorted((P[101]/"data/analysis").glob("*_requests.json")):
        g=defaultdict(list)
        for q in read(p):
            if q["status"]=="UNIQUE_CIF" and q["e2_group"] is not None:
                assert q["E3_rep"] is not None
                g[q["e2_group"]].append(q)
        for k,v in g.items():
            by=defaultdict(list)
            for q in v:
                by[q["E3_rep"]].append(q)
            classes.append(dict(case=p.name,graph_group=k,n=len(v),geometry_group_count=len(by)))
            if len(by)>1:
                reps=[x[0] for x in by.values()]
                mixed.append(dict(case=p.name,graph_group=k,e3_representatives=[
                    dict(sample_id=r["sample_id"],raw_sha256=r["input_sha256"],geometry_sha256=r["cif_sha256"],
                         cif=r["cif"],unresolved_pairs=r["pair_unknown"],e2_unresolved=r.get("e2_unknown",[])) for r in reps]))
    csvout(D/"P102_historical_c2_funnel.csv",historical)
    csvout(D/"P102_prefix_summary.csv",prefix)
    write(D/"P102_same_E2_differing_E3.json",dict(reused_graph_catalogue=True,E2_classes=len(classes),
        multi_endpoint_classes=sum(r["n"]>1 for r in classes),different_E3_groups=len(mixed),witnesses=mixed))
    write(D/"P102_c2_audit_cost.json",dict(wall_s=time.monotonic()-t,source="frozen receipts, no model evaluation"))
    print("P102 C2 and prefix evidence complete",flush=True)

if __name__=="__main__":
    main()
