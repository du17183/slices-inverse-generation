"""Audit addressable history prefixes and dry-run order-only curricula."""
from collections import Counter
import csv
from itertools import chain
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from common import DESIGN,HERE,lines,records,write
from difficulty_analysis import auc,auc_difference_ci,history_design,oof_classifier


def history_extension():
    all_c0=[r for r in lines(HERE/"data/history_features.jsonl") if r["arm"]=="C0"]
    t=DESIGN["graph"]["primary_history_step"]
    eligible=[r for r in all_c0 if str(t) in r["observations"]]
    rows=[r for r in eligible if 1<=r["observations"][str(t)]["nodes"]<=20 and
          not r["observations"][str(t)]["phase_unknown"]]
    x=history_design(rows,t,True)
    baseline=x["P0"]
    basic=np.asarray([[r["observations"][str(t)][p] for p in ("nodes","edges","covered","pending")] for r in rows])
    restricted=np.c_[baseline,basic]
    y=np.asarray([not r["reasonable"] for r in rows],dtype=int)
    groups=np.asarray([r["group"] for r in rows])
    p0,_=oof_classifier(baseline,y,groups)
    p1,_=oof_classifier(restricted,y,groups)
    p2,_=oof_classifier(x["P2"],y,groups)
    report=dict(scope="exploratory on already addressable, non-corrupt t=40 prefix",
        n=len(y),positive=int(y.sum()),available=len(eligible),
        excluded_early_state=len(eligible)-len(y),
        levels=dict(length=auc(y,p0),length_nodes_edges_coverage=auc(y,p1),length_graph=auc(y,p2)),
        added_over_length=auc_difference_ci(y,p0,p2,groups),
        added_over_simple_observations=auc_difference_ci(y,p1,p2,groups))
    write("data/history_addressable_sensitivity.json",report)
    print("PASS: restricted addressable history comparison",flush=True)


def schedule_validation():
    corpus=records()
    feature={x["group"]:x for x in lines(HERE/"data/graph_features.jsonl") if x["split"]=="train"}
    ids=sorted(feature)
    token_counts={x:len(corpus[x]["words"])+1 for x in ids}
    oof={}
    with (HERE/"data/teacher_models_predictions.csv").open() as f:
        for r in csv.DictReader(f):
            if r["metric"]=="nll" and r["split"]=="train_oof":
                oof[(int(r["seed"]),r["arm"],r["group"])]=float(r["prediction"])
    manifest={}
    checksum={}
    for seed in DESIGN["seeds"]:
        rng=np.random.default_rng(2112200+seed)
        p0=np.asarray([oof[(seed,"P0",group)] for group in ids])
        p2=np.asarray([oof[(seed,"P2",group)] for group in ids])
        graph=np.asarray([oof[(seed,"P1",group)] for group in ids])
        length=np.asarray([token_counts[group] for group in ids])
        nodes=np.asarray([feature[group]["n_atoms"] for group in ids])
        seq_difficulty=rankdata(length)
        hybrid=(seq_difficulty+rankdata(p2-p0))/2
        scores={"S1":seq_difficulty,"S2":rankdata(graph),"S3":hybrid,"Snode":rankdata(nodes)}
        stage_orders={k:[] for k in ("S0",*scores)}
        stats={k:[] for k in stage_orders}
        fixed_batches=[]
        for epoch in range(3):
            old=rng.permutation(len(ids)).tolist()
            sort_by_length=sorted(old,key=lambda i:length[i])
            batches=[]
            for offset in range(0,len(sort_by_length),128):
                sub=sort_by_length[offset:offset+128]
                shuffle=rng.permutation(sub).tolist()
                batches.extend([shuffle[i:i+16] for i in range(0,len(shuffle),16)])
            fixed_batches.append([[ids[i] for i in row] for row in batches])
            order=rng.permutation(len(batches)).tolist()
            for arm in stage_orders:
                if arm=="S0" or epoch==2:
                    chosen=order.copy()
                else:
                    values=scores[arm]
                    ranked=sorted(order,key=lambda i:mean(float(values[j]) for j in batches[i]))
                    if epoch==0:
                        chosen=ranked
                    else:
                        # Interleave quartiles in ascending order before settling on the shared shuffle.
                        bins=np.array_split(ranked,4)
                        chosen=[int(b[k]) for k in range(max(map(len,bins))) for b in bins if k<len(b)]
                assert sorted(chosen)==list(range(len(batches)))
                stage_orders[arm].append(chosen)
                flat=[ids[pos] for idx in chosen for pos in batches[idx]]
                assert Counter(flat)==Counter(ids)
                n=len(batches)
                stats[arm].append(dict(updates=n,sequence_count=len(flat),
                    effective_tokens=sum(token_counts[g] for g in flat),
                    padded_tokens=sum(len(batches[i])*max(int(length[j]) for j in batches[i]) for i in chosen),
                    mean_top_quarter_length=mean(float(length[j]) for i in chosen[:n//4] for j in batches[i]),
                    mean_top_quarter_nodes=mean(float(nodes[j]) for i in chosen[:n//4] for j in batches[i]),
                    mean_top_quarter_graph_rank=mean(float(scores["S2"][j]) for i in chosen[:n//4] for j in batches[i])))
            audit={"updates","sequence_count","effective_tokens","padded_tokens"}
            assert len({tuple(r[epoch][k] for k in sorted(audit)) for r in stats.values()})==1
        manifest[str(seed)]=dict(fixed_batches=fixed_batches,orders=stage_orders)
        checksum[str(seed)]=stats
    write("data/curriculum_plan_dry_run.json",manifest)
    write("data/curriculum_equal_exposure.json",checksum)
    print("PASS: exact per-epoch matched batch multisets and tokens, all three seeds",flush=True)


if __name__=="__main__":
    schedule_validation()
    history_extension()
