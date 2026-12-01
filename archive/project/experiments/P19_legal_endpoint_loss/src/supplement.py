"""Matched-weight probability contrasts and source-head ranking receipts."""
from collections import Counter
import numpy as np

from analyze import ARMS, PLAN, SELECTION, contrast, prediction
from objectives import candidate_mask
from p19_common import HERE, codebook, dump


def main():
    data=[prediction(p,f"confirm{p}") for p in (1,2)]
    ids={a["label"]:i for i,a in enumerate(ARMS)}
    metrics=("subset_ce","acc","mrr","mass","vocab_ce","prob_gold","prob_vocab_gold")
    comparisons={}
    for w in PLAN["weights"]:
        a,b=(ids[f"{f}_{w:g}"] for f in ("L2","L1"))
        comparisons[f"{w:g}"]={m:contrast(data,a,b,"nontrivial",m) for m in metrics}
    chosen=["L0",SELECTION["picked"]["L1"]["label"],SELECTION["picked"]["L2"]["label"]]
    pre={name:{m:contrast(data,ids[name],ids["M1_init"],"nontrivial",m) for m in metrics}
         for name in chosen}
    token_vocab=codebook()
    idx=np.array([token_vocab[str(k)] for k in range(20)])
    rank_count=Counter()
    for f in sorted((HERE/"data/cache").glob("*.npz")):
        split="train" if f.name.startswith("train") else "val"
        with np.load(f,allow_pickle=False) as z:
            roles=z["roles"]
            endpoint=roles>0
            tgt=z["gold"][endpoint]
            lp=z["logits"][endpoint]
            sub=lp[:,idx]
            bits=z["mask_bits"][endpoint]
            may=(bits[:,None]&(1<<np.arange(20))[None])!=0
            node=(tgt[:,None]==idx[None]).argmax(-1)
            size=may.sum(-1)
            scores=sub[np.arange(len(node)),node]
            rank=1+np.sum(may&((sub>scores[:,None])|((sub==scores[:,None])&(np.arange(20)[None]<node[:,None]))),axis=1)
            assert (rank<=size).all()
            for r,k,rank0 in zip(roles[endpoint],size,rank):
                rank_count[split,int(r),int(k),int(rank0)]+=1
    dump("data/complementary_analysis.json",dict(same_lambda=comparisons,vs_initial=pre,
         cached_M1_rank_counts=[dict(split=s,role=r,n_legal=k,rank=rank,n=n) for (s,r,k,rank),n in sorted(rank_count.items())]))
    print("PASS: four matched-lambda comparisons, frozen M1 ranking and pre-continuation contrasts",flush=True)


if __name__=="__main__":
    main()
