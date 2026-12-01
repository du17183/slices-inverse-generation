"""Recompute P53 headline statistics from sealed rows, including native prefix replay."""
from collections import Counter
from pathlib import Path
import subprocess

import numpy as np
from sklearn.metrics import average_precision_score

from common53 import DATA, dump, load, readlines
from graph53 import bag, transport
from prefix53 import commit_events, grammar, tail_checks
from probe53 import IMAGES, LOOP_OK

def main():
    work=Path(__file__).resolve().parents[1]
    historic=work.parent/"P53_periodic_graph_relation_prediction"
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=historic,check=True)
    for name in ("probe_sensitivity.json","r3_terminal_prior.json"):
        assert (DATA/name).read_bytes()==(historic/"data"/name).read_bytes(), name
    references={}
    target={}
    for row in readlines(DATA/"future_relation_targets.jsonl.gz"):
        if row["key"].endswith(":8"):
            target[row["key"]]=Counter(dict((tuple(e),n) for e,n in row["remaining"]))
    g=grammar()
    total=0
    counts=Counter()
    for row in readlines(DATA/"graphs_and_witnesses.jsonl.gz"):
        status=row["status"]
        if status not in ("CANONICAL_PROBE","UNIQUE"):
            continue
        state,_=commit_events(g,row["body"],row["edges"])
        total+=tail_checks(g,row["body"],state)
        if status=="CANONICAL_PROBE":
            references[row["group"]]=row
            continue
        counts["views"]+=1
        ref=references[row["group"]]
        alt=transport(row["edges"],row["alt_to_canonical"])
        assert bag(alt)==bag(ref["edges"])
        hits=0
        for k in (2,8,16):
            if len(alt)>=k:
                actual=bag(alt[:k])==bag(ref["edges"][:k])
                assert actual==next(item["same_committed"] for item in row["events"] if item["k"]==k)
                hits+=actual
        counts["strict_events"]+=hits
        counts["matched_views"]+=bool(hits)
    from collections import defaultdict
    score=defaultdict(list)
    exact={}
    for row in readlines(DATA/"probe_validation_predictions.jsonl.gz"):
        if row["event"]!=8 or row["arm"] not in ("Graph","Count"):
            continue
        a,group,u,v=row["arm"],row["group"],row["u"],row["v"]
        ref=references[group]
        y=target[f'{group}:{ref["view"]}:8']
        score[a,group].append((row["actual"],row["R2"]))
        good=exact.get((a,group),True)
        exact[a,group]=good and all(y[(u,v,*image)]==(q>=0.5)
            for j,(image,q) in enumerate(zip(IMAGES,row["R1"],strict=True)) if u!=v or LOOP_OK[j])
    macro={}
    match={}
    old=load(DATA/"probe_results.json")
    for arm in ("Count","Graph"):
        m=[]
        for (a,_),vals in score.items():
            if a==arm:
                truth,probs=map(np.asarray,zip(*vals))
                if truth.any():
                    m.append(average_precision_score(truth,probs))
        macro[arm]=float(np.mean(m))
        match[arm]=sum(x for (a,_),x in exact.items() if a==arm)
        assert abs(macro[arm]-old["arms"][arm]["R2"]["8"]["macro_ap"])<1e-7
        assert match[arm]==0 and len(m)==235
    assert (total,counts["views"],counts["matched_views"],counts["strict_events"])==(142645,7788,202,237)
    result=dict(legacy_tail_reexecution=total,counts=dict(counts),macro_AP=macro,delta=macro["Graph"]-macro["Count"],
        R1_exact_match=match,positive_val_groups=235,p53_results_integrity="PASS")
    dump(work/"data"/"p53_reproduction.json",result)
    print(result,flush=True)

if __name__=="__main__":
    main()
