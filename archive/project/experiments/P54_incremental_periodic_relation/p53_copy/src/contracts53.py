"""Isolated CPU tests for graph features and set-assignment mechanics."""
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from common53 import DATA, dump, readlines
from features53 import candidate_features
from graph53 import Graph, chart_transform

def features(g,c,t):
    e=g.edges
    state={"symbols":g.elements,"committed":e,"index":t,"coverage":sorted({u for row in e for u in row[:2]})}
    return {(u,v):row["B3"] for u,v,row in candidate_features(state,c)}

def run():
    rng=np.random.default_rng(530042)
    selected=sorted((c for c in readlines(DATA/"graphs_and_witnesses.jsonl.gz") if c["status"]=="CANONICAL_PROBE"),
                    key=lambda c:c["group"])[:64]
    checked=0
    for c in selected:
        init=Graph(tuple(c["elements"]),tuple(map(tuple,c["edges"][:8])))
        before=features(init,c,len(c["elements"])+3*len(init.edges))
        for i,U in enumerate((np.eye(3,dtype=int),np.array([[1,1,0],[0,1,1],[0,0,1]]),
                     np.array([[0,1,0],[1,0,0],[0,0,1]]))):
            n=len(init.elements)
            node=rng.permutation(n)
            changed,_=chart_transform(init,node,U,rng.integers(-2,3,size=(n,3)),rng.permutation(len(init.edges)),
                         rng.integers(0,2,size=len(init.edges)))
            after=features(changed,c,len(c["elements"])+3*len(init.edges))
            for (u,v),x in before.items():
                assert x==after[tuple(sorted([node[u],node[v]]))],(c["group"],i,u,v)
                checked+=1
    true=np.array([1,1,3,0,0])
    probs=np.array([[.05,.85,.05,.05],[.75,.15,.05,.05],[.1,.3,.1,.5],
                     [.05,.8,.05,.10],[.9,.03,.03,.04]])
    def assigned(labels):
        d=-np.log(probs[:,labels])
        row,col=linear_sum_assignment(d)
        return float(d[row,col].sum())
    original=assigned(true)
    for _ in range(100):
        assert abs(assigned(rng.permutation(true))-original)<1e-12
    assert abs(assigned(np.array([1,0,3,0,0]))-original)>1e-5
    duration={}
    for k in (20,60,100,138):
        times=[]
        for _ in range(20):
            m=rng.random((k,k))
            begin=time.perf_counter()
            linear_sum_assignment(m)
            times.append(time.perf_counter()-begin)
        duration[str(k)]=float(np.median(times)*1000)
    dump(DATA/"feature_and_set_contracts.json",dict(graphs=len(selected),transforms_per_graph=3,pair_checks=checked,
          slot_target_order_tests=100,duplicate_cardinality_negative=True,median_assignment_ms_synthetic=duration,
          note="Tests graph-derived features and Hungarian slot/cardinality, not any SLICES generation or Transformer."))
    print(len(selected),checked,duration,flush=True)

if __name__=="__main__":
    run()
