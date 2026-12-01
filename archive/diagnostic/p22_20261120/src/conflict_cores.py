"""Try dropping each bound from a representative conflict's finite local core."""
from collections import Counter
import json

from p22_data import OUT,read,rows,save,store
from certify import EPS,lift_paths


def local_reproof(c,edges,allowed):
    if c["kind"].startswith("LIFT_"):
        key=list(sorted(allowed))
        sub=[tuple(edges[i][:2])+ (tuple(edges[i][2]),edges[i][3]-.02,edges[i][4]+.02) for i in key]
        for start,end,shift,total,path in lift_paths(sub):
            if (start,end,shift)!=(c["path_start"],c["path_end"],tuple(c["path_translation"])):
                continue
            if total + EPS < c["required_lower_A"]:
                return [key[q[0]] for q in path]
        return None
    raise ValueError("no path for this proof kind")


def main():
    out=[]
    receipt=[]
    for row in rows(OUT/"feasibility_status.csv"):
        if row["status"]!="BOUNDED_CONFLICT":
            continue
        pack=read(OUT/row["proof_path"])
        by={}
        for c in pack["proofs"]:
            # Cover one strongest observed certificate of each type for each case.
            if c["kind"] not in by or by[c["kind"]]["gap_A"]<c["gap_A"]:
                by[c["kind"]]=c
        for c in by.values():
            scope=[]
            if c["kind"].startswith("LIFT_"):
                support={a[0] for a in c["path"]}
                initial=sorted(support)
                for k in initial:
                    path=local_reproof(c,pack["edge_order"],support-{k})
                    scope.append({"drop":k,"certified_alternate":path})
                    if path:
                        support=set(path)
                remaining=sorted(support)
                assert all(local_reproof(c,pack["edge_order"],support-{k}) is None for k in support)
                role="LOCAL_IRREDUCIBLE_WITH_FIXED_ENDPOINT_AND_ACTIVE_CONTEXT"
            else:
                initial=c["constraints"]
                remaining=initial
                role="ANALYTIC_TWO_BOUND_CONTRADICTION"
            receipt.append(dict(id=row["id"],kind=c["kind"],original=initial,remaining=remaining,
                deleted_tests=scope,original_proof=c,scope=role))
            out.append(dict(id=row["id"],kind=c["kind"],original=json.dumps(initial),core=json.dumps(remaining),
                     n_removed=len(initial)-len(remaining),status=role))
    store(OUT/"conflict_local_cores.csv",out)
    save(OUT/"conflict_local_cores.json",receipt)
    print(len(out),Counter(x["status"] for x in out),sum(x["n_removed"] for x in out))


if __name__=="__main__":
    main()
