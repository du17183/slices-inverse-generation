"""Separate the historical time trajectory and prospective request samples visually."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from report78 import CORE,COST,HISTORY,METHOD,OUT,ARMS,baseline_history,cost,outcomes
sys.path.insert(0,os.environ.get("NATURE_FIGURE_SCRIPTS","@LOCAL_PATH@/.codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "font.size":8,"axes.labelsize":8,"axes.titlesize":8.5,"axes.linewidth":.65,
    "axes.spines.top":False,"axes.spines.right":False,"xtick.major.width":.65,"ytick.major.width":.65,
    "pdf.fonttype":42,"svg.fonttype":"none","legend.fontsize":7.1})
STEPS=(0,250,500,1000,2000)
STYLE={
    "Frozen":("#303942","X"), "Frozen-T":("#808B95","P"),
    "MLE":("#737D88","s"), "K2":("#28649A","^"), "BSP":("#AE3C45","o"),
    "BSP-Shuffled":("#765B89","D"),
}
LABEL={"Frozen":"Frozen+C2", "Frozen-T":"Frozen+C2, T=1.08", "MLE":"MLE",
       "K2":"K=2 MTP","BSP":"BSP","BSP-Shuffled":"BSP-Shuffled"}


def get_history(a,step,field):
    rec=baseline_history(a,step) if step else HISTORY["A0s0000"]
    return rec["metrics"]["ALIGNN"][field]


def draw():
    dest=OUT/"figures"
    fig,g=plt.subplots(2,2,figsize=(7.204725,4.64567))
    fig.subplots_adjust(left=.115,right=.969,bottom=.106,top=.835,wspace=.40,hspace=.73)
    a,b,c,d=g.flat
    for key in ("Frozen","Frozen-T"):
        record=HISTORY["A0s0000" if key=="Frozen" else "ATs0000"]["metrics"]["ALIGNN"]
        col,mark=STYLE[key]
        a.scatter([0],[record["novel"]],color=col,marker=mark,s=25,zorder=7,label=LABEL[key])
        b.scatter([0],[record["joint"]],color=col,marker=mark,s=25,zorder=7)
        c.scatter([record["novel"]],[record["joint"]],color=col,marker=mark,s=25,zorder=7)
    for arm,name in METHOD.items():
        xx=[COST[f"{arm}s{t:04}"]["synchronized_event_s"] for t in STEPS]
        nn=[get_history(arm,t,"novel") for t in STEPS]
        jj=[get_history(arm,t,"joint") for t in STEPS]
        col,mark=STYLE[name]
        style=dict(color=col,marker=mark,markersize=4.,linewidth=1.5 if name=="BSP" else 1.)
        a.plot(xx,nn,**style,label=LABEL[name])
        b.plot(xx,jj,**style)
        c.plot(nn,jj,**style)
    for name in CORE:
        r=outcomes(name)
        col,mark=STYLE[name]
        d.plot([r["novel"]],[r["joint"]],marker=mark,linestyle="none",markerfacecolor="none",
               markeredgecolor=col,markersize=6.4 if name=="BSP" else 5.5,markeredgewidth=1.3,
               zorder=5 if name=="BSP" else 4)
    for i,(ax,tag,xl,yl) in enumerate([
        (a,"Historical retention","Training CUDA event time (s)","Strict novel (%)"),
        (b,"Historical joint yield","Training CUDA event time (s)","ALIGNN joint (%)"),
        (c,"P77 historical trajectory","Strict novel (%)","ALIGNN joint (%)"),
        (d,"P78 independent requests","Strict novel (%)","ALIGNN joint (%)"),
    ]):
        ax.set_title(tag,loc="left",pad=8)
        ax.text(-.22,1.14,chr(97+i),transform=ax.transAxes,fontsize=9,fontweight="bold",va="center")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(axis="y",color="#D7DCE0",linewidth=.55)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    a.set_ylim(53,100)
    for ax in (c,d):
        ax.set_xlim(53,100)
    independent=[outcomes(k)["joint"] for k in CORE]
    ymax=max(65,5*((int(max(independent))+5)//5))
    for ax in (b,c,d):
        ax.set_ylim(20,ymax)
    for ax in (a,b):
        ax.set_xlim(-15,266)
    handles,names=a.get_legend_handles_labels()
    fig.legend(handles,names,loc="upper center",bbox_to_anchor=(.52,.988),ncol=3,
               frameon=False,columnspacing=2.0)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=dest/"P78_tradeoff.alignment.json")
    fig.savefig(dest/"P78_tradeoff.pdf")
    fig.savefig(dest/"P78_tradeoff.svg")
    fig.savefig(dest/"P78_tradeoff.png",dpi=300)
    fig.savefig(dest/"P78_tradeoff.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

if __name__=="__main__":
    draw()
