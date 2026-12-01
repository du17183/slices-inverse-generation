"""Independent CPU fixtures for the pair ranking used in the frozen evaluator."""
import numpy as np
from scipy.stats import spearmanr
import torch

from common52 import DATA, dump
from train52 import rank_truth

def main():
    case=[
        ([2,9,5,40,2],[1,-1,0,-1,2]),
        ([4,4,1,2,3],[0,1,2,3,4]),
        ([1,1,1,1,1],[0,1,-1,2,3]),
        ([1,2,3,4,0],[4,3,2,1,0]),
        ([2,9,1,3,6],[-1,-1,0,-1,-1]),
    ]
    q,d=map(torch.tensor,zip(*case))
    p,n,rho,keep=rank_truth(q,d)
    for i,(score,distance) in enumerate(case):
        ordered=sorted([j for j in range(len(score)) if distance[j]>=0],key=lambda j:distance[j])
        finite=[score[j] for j in ordered]
        expected=[1 if a==b else 2 if a>b else 0 for k,a in enumerate(finite) for b in finite[k+1:]]
        assert int(p[i])==sum(expected) and int(n[i])==len(expected)
        valid=len(set(finite))>1
        assert bool(keep[i])==valid
        if valid:
            np.testing.assert_allclose(float(rho[i]),spearmanr(finite,-np.arange(len(finite))).statistic,atol=1e-7)
    dump(DATA/"rank_metric_tests.json",{"status":"PASS","fixtures":len(case),"order":"independent pairs and SciPy Spearman"})
    print(f"PASS {len(case)}/{len(case)}",flush=True)

if __name__=="__main__":
    main()
