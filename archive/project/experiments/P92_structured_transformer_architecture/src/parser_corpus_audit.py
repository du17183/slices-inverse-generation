"""Cross-check the complete training role table against causal event commits."""
from pathlib import Path
from collections import Counter
import numpy as np
import torch

import core82
from core86 import dump, sha
from data45 import EOS
from models92 import tables, full_state

ROOT=Path(__file__).resolve().parents[1]


def run():
    torch.set_num_threads(3)
    rows=core82.rows(20000)
    source=ROOT/"runs/9201/manifests/P88_event_arrays.npz"
    labels=np.load(source,allow_pickle=False)
    roles=labels["roles"]
    audit=Counter()
    errors=[]
    for start in range(0,len(rows),64):
        subset=rows[start:start+64]
        steps=max(len(q["ids"])-1 for q in subset)
        use=[p["ids"][:-1]+[EOS]*(steps-len(p["ids"])+1) for p in subset]
        m=full_state(torch.tensor(use),*tables())
        truth=roles[start:start+len(subset),:steps]
        pre=np.full(truth.shape,-1)
        pre[:,1:]=truth[:,:-1]
        expected=(pre==1)|(pre==4)
        ok=truth>=0
        actual=m["event"].numpy()&ok
        diff=(expected!=actual)&ok
        failed=(~m["good"].numpy())&ok
        for j in np.where(diff.any(1)|failed.any(1))[0]:
            errors.append(dict(row=start+int(j),group=subset[j]["group"],differences=int(diff[j].sum()),invalid=int(failed[j].sum())))
        audit.update(rows=len(subset), positions=int(ok.sum()), commits=int(actual.sum()),
                     expected_commits=int((expected&ok).sum()), invalid=int(failed.sum()),diff=int(diff.sum()))
    dump(ROOT/"manifests/P92_event_corpus_check.json",dict(**audit,errors=errors,source=str(source),sha256=sha(source),
          deliberately_targets_not_used_as_model_input=True))
    print(audit,len(errors),flush=True)


if __name__=="__main__":
    run()
