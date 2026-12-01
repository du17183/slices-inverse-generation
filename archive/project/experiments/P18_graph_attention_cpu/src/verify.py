"""Reconcile every archived prefix, next token and validation array."""
from collections import Counter
import csv
import gzip
import json

import numpy as np
from scipy import sparse

from common import HERE,vocab,load


def main():
    stoi=vocab()
    data={e.group:e for e in load()}
    counts=Counter()
    for folder in sorted((HERE/"data/shards").iterdir()):
        row_n=0
        with gzip.open(folder/"prefix_labels.jsonl.gz","rt") as all_labels, gzip.open(folder/"mapping.jsonl.gz","rt") as all_map:
            for line in all_map:
                example=json.loads(line)
                k=example["group"]
                assert example["split"]==data[k].split
                counts[k]+=1
                tokens=example["tokens"]
                assert [q["token"] for q in tokens]==[">",*data[k].words,"<"]
                edges=0
                for i,q in enumerate(tokens):
                    assert q["index"]==i and q["token_id"]==stoi[q["token"]]
                    if q["role"]=="EndpointU":
                        assert not q["complete"] and len(q["endpoints"])==1 and not q["translation"]
                    elif q["role"]=="EndpointV":
                        assert not q["complete"] and len(q["endpoints"])==2 and not q["translation"]
                    elif q["role"]=="PeriodicEdgeLabel":
                        assert len(q["endpoints"])==2 and len(q["translation"])==3 and q["complete"]
                        edges+=1
                    if i+1==len(tokens):
                        continue
                    r=json.loads(next(all_labels))
                    assert r["group"]==k and r["consumed"]==i and r["edges"]==edges
                    assert r["next_token"]==tokens[i+1]["token"]
                    assert r["native_eos"]<=r["c2_eos"] and r["impossible"]==0
                    row_n+=1
            assert not all_labels.read(1)
        assert all(sparse.load_npz(folder/f"{name}.npz").shape[0]==row_n for name in ("P0_text","P1_graph"))
    assert len(counts)==2141 and set(counts.values())=={1}
    for f in sorted((HERE/"data/models").glob("endpoint*.npz")):
        with np.load(f,allow_pickle=False) as payload:
            p=payload["prob_C2"]
            label=payload["y"]
            allowed=(payload["mask_bits"][:,None]&(1<<np.arange(20))[None])!=0
            assert np.allclose(p.sum(1),1.) and (p[~allowed]==0).all()
            assert (p[np.arange(len(label)),label]>0).all()
            assert len(set(payload["group"]))==238
    assert len(list((HERE/"reports").glob("P18_*")))==8
    with (HERE/"reports/P18_experiment_summary.csv").open() as f:
        assert len(list(csv.DictReader(f)))==30
    print("PASS: 2141 archived group mappings, temporal labels/features, masked probabilities and eight deliverables",flush=True)


if __name__=="__main__":
    main()
