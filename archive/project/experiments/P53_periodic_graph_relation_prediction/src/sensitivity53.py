"""Descriptive held-out unseen-pair sensitivity and native image calibration."""
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from common53 import DATA, REPORT, dump, readlines
from probe53 import IMAGES, LOOP_OK

def main():
    states={}; sources={}
    for g in readlines(DATA/"graphs_and_witnesses.jsonl.gz"):
        if g["status"]=="CANONICAL_PROBE" and g["split"]=="val":
            sources[g["group"]]=g["view"]
    for p in readlines(DATA/"prefix_state_manifest.jsonl.gz"):
        if p["group"] in sources and p["event"]==8 and p["view"]==sources[p["group"]]:
            states[p["key"]]=(p["group"],{tuple(sorted([e[0],e[1]])) for e in p["committed"]})
    targets={}
    for t in readlines(DATA/"future_relation_targets.jsonl.gz"):
        if t["key"] not in states: continue
        group,_=states[t["key"]]
        targets[group]={(u,v,tuple(n)):m for (u,v,*n),m in t["remaining"]}
    seen={k:v for k,v in states.values()}
    metrics=defaultdict(lambda:defaultdict(list))
    image=defaultdict(lambda:[[],[]])
    for r in readlines(DATA/"probe_validation_predictions.jsonl.gz"):
        if r["event"]!=8:
            continue
        g,a,u,v=r["group"],r["arm"],r["u"],r["v"]
        key="seen" if (u,v) in seen[g] else "unseen_nonloop" if u!=v else "unseen_loop"
        metrics[a,key][g].append((r["actual"],r["R2"]))
        for j,p in enumerate(r["R1"]):
            if u!=v or LOOP_OK[j]:
                image[a][0].append(p)
                image[a][1].append(targets[g].get((u,v,IMAGES[j]),0)>0)
    af={}
    for (a,k),dd in metrics.items():
        xx={}
        for g,rows in dd.items():
            y,p=zip(*rows,strict=True)
            if any(y):
                xx[g]=float(average_precision_score(y,p))
        af[a,k]=xx
    rng=np.random.default_rng(530043)
    signs={}
    for a,b in (("Graph","Count"),("B3","Count"),("Offline-B0+Graph","Offline-B0")):
        for k in ("seen","unseen_nonloop","unseen_loop"):
            x,y=af[a,k],af[b,k]
            assert set(x)==set(y)
            vals=np.array([x[g]-y[g] for g in sorted(x)])
            signs[f"{a}-{b}:{k}"]={"n":len(vals),"delta":float(vals.mean()),"ci":np.quantile(
                rng.choice(vals,size=(2000,len(vals))).mean(1),[.025,.975]).tolist()} if len(vals) else None
    cal={}
    for a,(p,q) in image.items():
        p,q=np.array(p),np.array(q,dtype=float)
        bins=[]
        for j in range(10):
            take=(p>=j/10)&(p<((j+1)/10 if j<9 else 1.01))
            if take.any(): bins.append(dict(bin=j,n=int(take.sum()),mean=float(p[take].mean()),actual=float(q[take].mean())))
        cal[a]=dict(n=len(p),brier=float(((p-q)**2).mean()),ece=sum(v["n"]*abs(v["mean"]-v["actual"]) for v in bins)/len(p),bins=bins)
    dump(DATA/"probe_sensitivity.json",dict(split_pair_AP=signs,R1_calibration=cal,
        scope="post-analysis subgroup on fixed A_val #8, no refit; 8 decimal archived scores for R1"))
    path=REPORT/"P53_relation_information_value.md"
    title="## 补充诊断"
    head=path.read_text().split(title)[0].rstrip()
    y=signs["Graph-Count:unseen_nonloop"]
    x=signs["Offline-B0+Graph-Offline-B0:unseen_nonloop"]
    body=f"""\n\n{title}\n\n不重新拟合，在验证集已提交图中从未出现过的非自环节点对上再看组宏 AP。Graph−Count 为 {y['delta']:+.4f}，95% CI [{y['ci'][0]:+.4f}, {y['ci'][1]:+.4f}]（{y['n']} 个有阳性晶体）。两臂都控制真实总边数与长度后为 {x['delta']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]。属于描述性分层，阈值和判定不变。R1 的原生图像 Brier、ECE 与分箱使用已存保留八位概率。\n\n[分层及图像校准](../data/probe_sensitivity.json)\n"""
    path.write_text(head+body)
    print(signs,flush=True)

if __name__=="__main__":
    main()
