"""Independent full K pool comparison before any selector is applied."""
from core112 import *
from analysis112 import cond,averages
from select111 import measure,QUALITY

def main():
    rr=read(D/"test/pools.json")
    out=[]
    for q in rr:
        k=len(q["rows"]);assert k==8
        values=[x["P0_error"] for x in q["rows"] if x["P0_error"] is not None]
        x=measure(q,list(range(k)),k)
        out.append(dict(model=q["policy"],method="pool",target=q["target_id"],seed=q["seed"],eligible=sum(v<=.35 for v in values),
                        P0_mae=averages(values),**x))
    assert len(out)==936
    emit(D/"test/full_pool_by_target.csv",out)
    effects=[]
    metrics=(*QUALITY,"geometry","unique_ratio","angle_geometry","cluster_coverage","eform_mae","gap_mae","eligible","P0_mae")
    for arm in ("K2","PRA"):
        for met in metrics:
            z=cond(out,[("MLE","pool",-1),(arm,"pool",1)],met)
            effects.append(dict(model=arm,metric=met,**z))
    emit(D/"test/full_pool_vs_MLE.csv",effects)
    print("Full pools",len(out),flush=True)
if __name__=="__main__":main()
