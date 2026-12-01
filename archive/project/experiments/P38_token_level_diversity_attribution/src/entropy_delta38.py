"""Same-prefix paired summaries of the two final truncated distributions."""
from collections import defaultdict
import numpy as np
from core38 import BLOCKS,DATA,seed_for,dump,stream


def main():
    stats=defaultdict(lambda:defaultdict(lambda:np.zeros(2,dtype=float)))
    for block,config in BLOCKS.items():
        for row in stream(DATA/"decision_metrics"/"C2"/f"{block}.jsonl.gz"):
            d=row["C2_entropy"]-row["C0_entropy"]
            classes=["ALL",row["decision_class"],f"progress{row['progress_quartile']+1}"]
            if row["state"]["eos_legal"]:
                classes.append("EOS")
            for k in classes:
                stat=stats[k][block]
                stat[0]+=d
                stat[1]+=1
    out={}
    for key,blocks in stats.items():
        by_cp=defaultdict(list)
        for block,array in blocks.items():
            by_cp[BLOCKS[block]["run"]].append(array)
        rng=np.random.default_rng(seed_for("entropy-pair",key))
        samples=np.zeros((5000,2))
        for values in by_cp.values():
            a=np.array(values)
            picked=rng.integers(len(a),size=(len(samples),len(a)))
            samples+=a[picked].sum(1)
        n,k=np.sum(list(blocks.values()),axis=0)
        dist=samples[:,0]/samples[:,1]
        out[key]=dict(n=int(k),mean=float(n/k),ci=np.quantile(dist,[.025,.975]).tolist())
    dump(DATA/"same_prefix_entropy_delta.json",out)


if __name__=="__main__":
    main()
