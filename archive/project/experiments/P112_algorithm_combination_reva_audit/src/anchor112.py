"""Matched-MaxMin diagnostic with exactly the same quality anchor."""
import sys
from core112 import *
from analysis112 import cond,selection
from select111 import measure

def main(stage):
    path=P111/"data/test/pools.json" if stage=="history" else D/stage/"pools.json"
    outcome=[]
    for p in read(path):
        if p["policy"]=="greedy":continue
        r=selection(p,8,3)
        observed=next(z for z in r if z["method"]=="D4-MaxMin")
        ordinary=next(z for z in r if z["method"]=="D4-Random")
        good=[i for i,row in enumerate(p["rows"]) if row["valid"] and row["fingerprint"] and row["P0_error"] is not None and row["P0_error"]<=.35]
        order=sorted(good,key=lambda i:key112("selector",p["seed"],p["target_id"],i))
        anchor=observed["selected_draws"][0] if good else None
        idx=([anchor]+[k for k in order if k!=anchor][:2]) if good else []
        stub=dict(id=None,valid=False,parsed=False,native=False,relax=False,eform_hit=False,gap_hit=False,
                  joint=False,fingerprint=False,eform_error=None,gap_error=None)
        padding=8+3
        q=p|dict(rows=p["rows"]+[stub]*3,
           distance=[*(row+[0.]*3 for row in p["distance"]),*([[0.]*padding]*3)],
           angle_distance=[*(row+[-1.]*3 for row in p["angle_distance"]),*([[-1.]*padding]*3)])
        stat=measure(q,idx+list(range(8,8+3-len(idx))),8)
        outcome.extend([ordinary,observed,dict(model=p["policy"],seed=p["seed"],target=p["target_id"],method="D4-Random-Anchor",**stat)])
    fields=["geometry","unique_ratio","angle_geometry","valid","eform_hit","gap_hit","joint"]
    output=[]
    for a in sorted(set(z["model"] for z in outcome)):
        for first,last in (("D4-Random","D4-Random-Anchor"),("D4-Random-Anchor","D4-MaxMin")):
            for metric in fields:
                z=cond(outcome,[(a,first,-1),(a,last,1)],metric)
                output.append(dict(model=a,comparison=f"{last}−{first}",metric=metric,**z))
    emit(D/stage/"D4_anchor_diagnostic.csv",output)
    print(stage,len(outcome),flush=True)
if __name__=="__main__":main(sys.argv[1])
