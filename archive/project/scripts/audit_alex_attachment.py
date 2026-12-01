"""Audit the author-repository band-gap-only Alex asset without inferring CIF identity."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

base=Path(__file__).resolve().parents[1]
path=base/"data/raw/alex_crystalnn_bandgap_nonmetal_shuffled.csv"
lens=[]
gaps=[]
vocab=set()
elements=Counter()
strings=set()
bad_shape=bad_labels=0
with path.open() as f:
    for row in csv.reader(f):
        if len(row)!=2:
            bad_shape+=1
            continue
        text,label=row
        seq=text.strip().split(" ")
        try:
            g=float(label)
        except ValueError:
            bad_labels+=1
            continue
        if not np.isfinite(g):
            bad_labels+=1
            continue
        strings.add(text.strip())
        lens.append(len(seq))
        gaps.append(g)
        vocab.update(seq)
        edge=next((i for i,v in enumerate(seq) if v.isdecimal()),len(seq))
        elements.update(seq[:edge])
def quant(x):
    return dict(zip(("min","p05","p50","p95","max"),map(float,np.quantile(x,[0,.05,.5,.95,1]))))
stats=dict(csv_bytes=path.stat().st_size,rows=len(lens)+bad_shape+bad_labels,valid_two_column_rows=len(lens),
           bad_shape=bad_shape,bad_labels=bad_labels,unique_exact_strings=len(strings),
           duplicate_exact_string_count=len(lens)-len(strings),length=quant(lens),gap=quant(gaps),
           zero_gap=sum(i==0 for i in gaps),unique_lexical_tokens=len(vocab),trained_style_token_count=len(vocab|{">","<"}),
           elements=dict(elements),no_CIF_or_row_ids=True,only_bandgap=True,official_split_in_member=False)
(base/"data/metadata/alex_bandgap_asset.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False))
print({k:v for k,v in stats.items() if k!="elements"})
