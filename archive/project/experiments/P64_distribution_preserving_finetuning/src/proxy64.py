"""Reassess the archived P0 proxy at the three planned condition targets."""
from collections import defaultdict
import csv
import itertools

import numpy as np
from scipy.stats import spearmanr

from p64 import H,ROOT,sha,seed,write
from plan64 import RESPONSE


def main():
    f=ROOT/'experiments/P28_fudge_mbr/data/predictor_validation_rows.csv'
    with f.open() as fp:
        source=list(csv.DictReader(fp))
    table={m:{r['group']:r for r in source if r['model']==m} for m in ('P0','P1')}
    assert set(table['P0'])==set(table['P1']) and len(table['P0'])==238
    bins={}
    for t in RESPONSE:
        out={}
        keys=[k for k,v in table['P0'].items() if abs(float(v['target'])-t)<=.175]
        for m,tape in table.items():
            rows=[tape[k] for k in keys]
            e=np.asarray([float(x['estimate']) for x in rows])
            z=np.asarray([float(x['target']) for x in rows])
            lo=np.asarray([float(x['lower_80']) for x in rows])
            hi=np.asarray([float(x['upper_80']) for x in rows])
            out[m]=dict(n=len(keys),truth_mean=float(z.mean()),estimate_mean=float(e.mean()),error_bias=float((e-z).mean()),
                   mae=float(np.abs(e-z).mean()),coverage=float(np.mean((lo<=z)&(hi>=z))),
                   ic_width=float(np.mean(hi-lo)),actual_hit=float(np.mean(np.abs(t-e)<=.35)))
        bins[str(t)]=out
    same=defaultdict(list)
    for v in table['P0'].values():
        same[v['composition']].append(v)
    rows=[]
    for form,rs in same.items():
        for a,b in itertools.combinations(rs,2):
            diff=float(a['target'])-float(b['target'])
            if abs(diff)>=.10:
                pp=float(a['estimate'])-float(b['estimate'])
                rows.append(dict(formula=form,groups=[a['group'],b['group']],label_diff=diff,proxy_diff=pp,
                     direction=bool(diff*pp>0)))
    vals=[bins[str(t)]['P0'] for t in RESPONSE]
    # One repeat of the P28 practical half-window criterion at each narrower bin.
    # Minimum size and the within-composition comparison are recorded separately.
    passed=all(q['n']>=12 and q['mae']<=.175 for q in vals) and all(
        a['estimate_mean']<b['estimate_mean'] for a,b in zip(vals,vals[1:])) and len(rows)>=16
    write('metrics/proxy_gate.json',dict(source=str(f),sha=sha(f),n=238,bins=bins,within_formula=rows,
        within_formula_direction=(sum(v['direction'] for v in rows)/len(rows) if rows else None),passed=passed,
        rule='At least 12 each, archived P28 0.175 eV/atom absolute error target, monotone mean, >=16 within-formula pairs with >=0.10 label separation',
        labels='archived snapshot labels; original independent DFT provenance not certified'))
    print('proxy bins',bins,'within formula',len(rows),'gate',passed,flush=True)


if __name__=='__main__':
    main()
