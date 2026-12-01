"""Render non-singleton held-out top-one calibration for the three frozen teachers."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment

home=Path(__file__).resolve().parents[1]
data=json.loads((home/"data/adaptive_reliability.json").read_text())
plan=json.loads((home/"config/design.json").read_text())

def eligible(row):
    h=hashlib.sha256(repr((plan["rng"],"calibration",row["group"])).encode()).digest()
    seed=int.from_bytes(h[:4],"big")%2147483000
    return seed%2==1 and int(row["support"])>=2

with (home/"data/adaptive_calibration_tokens.csv").open() as stream:
    records=[r for r in csv.DictReader(stream) if eligible(r)]
groups=sorted({r["group"] for r in records})
lookup={g:i for i,g in enumerate(groups)}
draws=np.random.default_rng(362001).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
receipts=[]

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":8,
    "pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,
    "axes.spines.right":False,"axes.linewidth":0.8,"legend.frameon":False,
})
fig,ax=plt.subplots(figsize=(3.50,3.45))
fig.subplots_adjust(left=.17,right=.95,bottom=.16,top=.93)
ax.plot([0,1],[0,1],c="#898989",lw=.9,ls="--",label="Ideal calibration",zorder=1)
for (seed,report),color,marker in zip(sorted(data.items()),("#215D8C","#AF5C20","#398075"),("o","s","^"),strict=True):
    bins=next(x["bins"] for x in report["reliability"] if x["role"]=="all")
    x=np.array([b["confidence"] for b in bins])
    y=np.array([b["accuracy"] for b in bins])
    n=np.array([b["count"] for b in bins])
    assert np.all(np.diff(x)>0) and n.sum()==17183
    total=np.zeros((len(groups),len(bins)),dtype=int)
    hit=np.zeros_like(total)
    lookup_bin={b["bin"]:i for i,b in enumerate(bins)}
    for r in records:
        if r["seed"]==seed:
            i=lookup[r["group"]]
            j=lookup_bin[min(9,int(float(r["confidence"])*10))]
            total[i,j]+=1
            hit[i,j]+=int(r["correct"])
    assert np.array_equal(n,total.sum(axis=0))
    valid=draws@total
    prop=np.divide(draws@hit,valid,out=np.full(valid.shape,np.nan),where=valid>0)
    low,high=np.nanquantile(prop,[.025,.975],axis=0)
    assert np.allclose(y,hit.sum(axis=0)/total.sum(axis=0))
    receipts.append(dict(seed=seed,group_n=len(groups),n=n.tolist(),observed_y=y.tolist(),
                         low=low.tolist(),high=high.tolist(),nonempty_draws=(valid>0).sum(axis=0).tolist()))
    ax.plot(x,y,color=color,lw=.80,alpha=.65,zorder=2)
    ax.errorbar(x,y,yerr=np.maximum(0,np.vstack((y-low,high-y))),fmt="none",ecolor=color,
                lw=.55,alpha=.55,capsize=1.1,zorder=2)
    ax.scatter(x,y,s=7+1.1*np.sqrt(n),edgecolors=color,facecolors="white",
               lw=.75,marker=marker,label=f"M1 seed {seed}",zorder=3)
ax.set(xlabel="Mean teacher confidence",ylabel="Reference-token accuracy",
       xlim=(-.025,1.025),ylim=(-.025,1.025),xticks=np.linspace(0,1,6),
       yticks=np.linspace(0,1,6),aspect="equal")
ax.legend(loc="upper left",fontsize=7,handlelength=1.6,scatterpoints=1)
out=home/"figures/reliability"
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=f"{out}.alignment.json",
    tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(home/"figures/reliability.pdf")
fig.savefig(home/"figures/reliability.svg")
fig.savefig(home/"figures/reliability.png",dpi=600)
(home/"figures/reliability_intervals.json").write_text(json.dumps(
    {"bootstrap_seed":362001,"draws":2000,"per_seed":receipts},indent=2)+"\n")
plt.close(fig)
