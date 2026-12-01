"""Describe formula overlap without changing the locked crystal-group split."""
from collections import Counter
from math import gcd

from common43 import M, data, write, stream, splitpath
from event43 import VOCAB


def formulas(key, keep=None):
    counts=Counter()
    for r in stream(splitpath(key)):
        if keep is not None and r["group"] not in keep:
            continue
        composition=Counter(VOCAB[event[4][0]] for event in r["events"] if event[1]=="NODE")
        divisor=gcd(*composition.values())
        formula=tuple(sorted((symbol,count//divisor) for symbol,count in composition.items()))
        counts[formula]+=1
    return counts


def main():
    train=formulas("B_external_train")
    holdout=formulas("B_external_validation")
    selected=formulas("B_external_train",set(data(M/"probe_train_ids.json")))
    shared=train.keys() & holdout.keys()
    used=selected.keys() & holdout.keys()
    result=dict(B_train_distinct_formulas=len(train),B_val_distinct_formulas=len(holdout),
        shared_distinct_formulas=len(shared),B_val_groups_with_seen_formula=sum(holdout[x] for x in shared),
        probe_train_shared_distinct_formulas=len(used),B_val_groups_with_probe_train_formula=sum(holdout[x] for x in used))
    write(M/"formula_overlap.json",result)
    print(result)


if __name__=="__main__":
    main()
