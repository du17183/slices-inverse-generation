"""Decision contract and shared-request alignment checks without running evaluation."""
from pathlib import Path
from unittest import mock
import numpy as np
import report86 as r

def outcome(gain,low,high):
    return dict(delta_pp=gain,ci95=[low,high])

def sample(gain,low,high,novel=0,reasonable=0,p0_high=1):
    return {"ALIGNN":{"joint":outcome(gain,low,high),"novel":outcome(novel,-4,4),
                      "reasonable":outcome(reasonable,-4,4)},
            "P0":{"joint":outcome(0,-3,p0_high)}}

def main():
    a=np.linspace(0,1,r.BOOT)
    q,d=r.pair(6,1,a+5,a)
    assert q["delta_pp"]==5 and q["ci95"]==[5,5] and len(d)==r.BOOT
    assert r.above(outcome(3,.001,4)) and not r.above(outcome(3,0,4))
    assert r.guards(sample(3,1,4,novel=-2,reasonable=-2))
    assert not r.guards(sample(3,1,4,novel=-2.1))
    assert not r.guards(sample(3,1,4,reasonable=-2.1))
    assert not r.guards(sample(3,1,4,p0_high=-.1))
    names=("MLE","K2","DepthAttention","SATFormer","M3Former","DCA")
    scores={m:{"metrics":{"ALIGNN":{"joint":66-i,"novel":80},"P0":{"joint":30}}} for i,m in enumerate(names)}
    training={m:dict(status="TRAINED") for m in names}
    groups={"selected":{"MLE":"MLE","K2":"K2","DepthAttention":"DepthAttention","SATFormer":"SATFormer",
                         "M3Former":"M3Former","DCA":"DCA"}}
    c={"selected":dict(DepthAttention={"MLE":sample(5,1,8)},SATFormer={"MLE":sample(4,1,6)},
                     M3Former={"MLE":sample(4,1,6)},DCA={"MLE":sample(5,1,8,reasonable=-3)})}
    test={m:dict(step=250) for m in names}
    with mock.patch.object(r,"METHODS",names),mock.patch.object(r,"manifest",lambda _:test),\
         mock.patch.object(r,"metrics",lambda _:scores),mock.patch.object(r,"read",lambda _:training),\
         mock.patch.object(Path,"exists",lambda _:False):
        d=r.adjudicate(groups,c)
    assert d["shortlist"]==["DepthAttention","M3Former"] and d["arms"]["DCA"]["status"]=="STOP"
    assert d["diagnostic_focus"]=="DepthAttention" and d["arms"]["SATFormer"]["paths"]==["selected"]
    print("Decision and paired CI tests PASS")
if __name__=="__main__":
    main()
