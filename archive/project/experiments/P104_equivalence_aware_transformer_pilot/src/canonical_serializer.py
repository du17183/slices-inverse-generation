"""Diagnostic representative for a fixed chart; exact broader E2 is a separate requirement."""
from collections import defaultdict
import time
from common104 import *
from equivalent_view_validator import parse, text, syntax
from equivalence_validator import render, general, Recorded
from periodic_graph_canonicalizer import same_chart_code

def diagnostic(text_value, cap=1000):
    g=parse(text_value)
    if g is None:
        return "INVALID_INPUT", None
    q=same_chart_code(g,cap)
    if q["status"]!="CERTIFIED":
        return "UNKNOWN_PERMUTATION_BOUND",None
    sg,e,edges=json.loads(q["canonical_bytes"])
    raw=text_value.split()
    header=raw[:len(raw)-len(g.elements)-3*len(g.edges)]
    a=render(header,Recorded(tuple(e),tuple(tuple(x) for x in edges),sg))
    b=parse(a)
    if b is None or syntax(a)!="PASS":
        return "PARSER_OR_C2_REJECT",a
    if general(g,b)["verdict"]!="EQUAL":
        return "GRAPH_MISMATCH",a
    return "SAME_CHART_CERTIFIED",a

def main():
    vals=load(asset(62,"equivalent_views/val.json"))
    out=[]
    for row in vals:
        a,b=[diagnostic(text(row[k])) for k in ("A0","A1")]
        assert a==b
        out.append(dict(group=row["group"],diagnostic_status=a[0],
                        canonical_slices=a[1],E3="NOT_VERIFIED",
                        general_E2_representative="NOT_CERTIFIED"))
    emit(R/"P104_canonical_dry_run.csv",out)
    from collections import Counter
    save(D/"canonical.json",dict(decision="BLOCKED_OPTIONAL_ARM", n=len(vals), statuses=dict(Counter(r["diagnostic_status"] for r in out))))
if __name__=="__main__":
    main()
