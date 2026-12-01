"""Performance and resource tradeoffs for the sealed C2 test panel."""
from pathlib import Path
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from common79 import OUT

sys.path.insert(0,os.environ.get("NATURE_FIGURE_SCRIPTS","@LOCAL_PATH@/.codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

PALE={"Frozen":"#4D4D4D","Full":"#536878","LoRA":"#A14626"}
MARK={"Frozen":"x","Frozen T1.08":"P","MLE":"o","K2":"^"}
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                     "font.size":7.4,"axes.labelsize":7.4,"axes.titlesize":8.1,"axes.linewidth":.7,
                     "axes.spines.top":False,"axes.spines.right":False,"xtick.major.width":.7,
                     "ytick.major.width":.7,"pdf.fonttype":42,"svg.fonttype":"none","legend.fontsize":7.})


def extract():
    path=OUT/"reports/P79_experiment_summary.csv"
    rows={}
    with path.open() as f:
        for r in csv.DictReader(f):
            a=r["arm"]
            assert a not in rows
            num=lambda k: float(r[k]) if r[k] else None
            rows[a]=dict(id=a,method=r["method"],n=int(r["n_requests"]),step=int(r["step"]),
                         labels=num("available_labels"),time=num("cuda_s"),parameters=num("trainable")/1e6 if int(r["step"]) else 0.,
                         novelty=num("strict_novel_pp"),vram=num("peak_reserved_gib"),yield_pp=num("ALIGNN_joint_pp"))
    assert len(rows)==10 and len({v["n"] for v in rows.values()})==1
    return rows


def definition(arm):
    if arm["id"].startswith("F"):
        return PALE["Frozen"],MARK[arm["method"]],True
    family,obj=arm["method"].split()[0].split("-")
    return PALE[family],MARK[obj],arm["id"].startswith("B")


def pareto(items,key,increase):
    observed={}
    for r in items:
        if r[key] is not None:
            x=r[key]
            observed[x]=max(r["yield_pp"],observed.get(x,-math.inf))
    result=[]
    best=-math.inf
    for x in sorted(observed,reverse=increase):
        y=observed[x]
        if y>best:
            result.append((x,y))
            best=y
    return list(zip(*result))


def draw():
    root=OUT/"figures"
    rows=extract()
    fig,axes=plt.subplots(2,3,figsize=(7.21,4.43))
    fig.subplots_adjust(left=.105,right=.976,top=.925,bottom=.12,wspace=.52,hspace=.74)
    extent=max(v["yield_pp"] for v in rows.values())-min(v["yield_pp"] for v in rows.values())
    lo=min(v["yield_pp"] for v in rows.values())-max(2,.14*extent)
    hi=max(v["yield_pp"] for v in rows.values())+max(2,.14*extent)
    columns=[("labels","Label budget","Labelled structures",False),("time","Training time","Training CUDA event time (s)",False),
             ("parameters","Parameter budget","Trainable parameters (M)",False),("novelty","Novel structure yield","Strict novel yield (%)",True),
             ("vram","Peak memory","Peak reserved memory (GiB)",False)]
    for i,(ax,(key,title,xlabel,maximize)) in enumerate(zip(axes.flat,columns)):
        ax.set_title(title,loc="left",pad=7)
        ax.text(-.23,1.145,chr(97+i),transform=ax.transAxes,fontsize=9,fontweight="bold",va="center")
        ax.set_xlabel(xlabel)
        if i in (0,3):
            ax.set_ylabel("ALIGNN joint yield (%)")
        ax.set_ylim(lo,hi)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(4,integer=key=="labels"))
        ax.grid(axis="y",color="#dce0e3",linewidth=.55)
        if key=="parameters":
            ax.set_xscale("symlog",linthresh=1)
            ax.set_xticks([0,1,10,50],["0","1","10","50"])
        px,py=pareto(rows.values(),key,maximize)
        if len(px)>1:
            ax.plot(px,py,color="#9A9C9E",linewidth=.85,linestyle=(0,(3,2)),zorder=2)
        for r in rows.values():
            if r[key] is None:
                continue
            c,m,filled=definition(r)
            val=r[key]
            style=dict(marker=m,linestyle="none",markeredgecolor=c,markerfacecolor=c if filled else "none",
                       markersize=5.3,markeredgewidth=1.05,zorder=5 if filled else 6)
            ax.plot([val],[r["yield_pp"]],**style)
    ax=axes.flat[-1]
    ax.set_axis_off()
    handles=[]
    names=[]
    for label,col,symbol,filled in (("Frozen",PALE["Frozen"],"x",True),("Frozen T1.08",PALE["Frozen"],"P",True),
          ("Full-MLE",PALE["Full"],"o",True),("Full-K2",PALE["Full"],"^",True),
          ("LoRA-MLE",PALE["LoRA"],"o",True),("LoRA-K2",PALE["LoRA"],"^",True),
          ("25% labels", "#4D4D4D","o",False),("100% labels","#4D4D4D","o",True)):
        handles.append(Line2D([],[],color=col,marker=symbol,linestyle="none",markersize=5,
                              markerfacecolor=col if filled else "none",markeredgewidth=1.))
        names.append(label)
    handles.append(Line2D([],[],color="#9A9C9E",linewidth=.85,linestyle=(0,(3,2))))
    names.append("Pareto frontier")
    ax.legend(handles,names,loc="center",frameon=False,ncol=1,labelspacing=.63)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=root/"P79_pareto.alignment.json")
    fig.savefig(root/"P79_pareto.pdf")
    fig.savefig(root/"P79_pareto.svg")
    fig.savefig(root/"P79_pareto.png",dpi=300)
    fig.savefig(root/"P79_pareto.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

if __name__=="__main__":
    draw()
