"""Render a two-panel diagnostic using the same 250 training sequences."""
from pathlib import Path
import csv
import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.environ["P88_FIGURE_AUDIT_DIR"])
from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"figures"
SOURCE=ROOT/"manifests/P88_legal_entropy_statistics.json"
ROLES=("HEADER","NODE","U","V","PERIOD","EOS")
LABELS=("Space-group header","Node element","U endpoint","V endpoint","Periodic label","End of sequence")

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "font.size":8,"axes.labelsize":8,"axes.titlesize":8,"pdf.fonttype":42,"svg.fonttype":"none",
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
    "xtick.major.width":.65,"ytick.major.width":.65,"xtick.labelsize":7,"text.color":"#202931",
})

def plot():
    payload=json.loads(SOURCE.read_text())
    summaries=payload["roles"]
    fig,axes=plt.subplots(1,2,figsize=(7.01,2.83),sharey=True)
    fig.subplots_adjust(left=.24,right=.97,top=.87,bottom=.20,wspace=.18)
    data=[]
    for i,(ax,key,title,color) in enumerate(zip(axes,("entropy","legal_entropy"),("Full vocabulary","C2 legal support"),("#446078","#077F77"),strict=True)):
        ax.set_axisbelow(True)
        ax.grid(axis="x",linewidth=.5,color="#DDE4E9")
        ax.set_title(title,pad=8,loc="center",fontweight="medium")
        ax.text(-.025,1.08,"ab"[i],transform=ax.transAxes,fontweight="bold",
                fontsize=9,ha="right",va="bottom")
        for y,name in enumerate(ROLES):
            info=summaries[name]
            r=info[key]
            q=r["percentiles"]
            assert q is not None
            lo,low,med,high,hi=q
            ax.plot([lo,hi],[y,y],color=color,linewidth=.85,zorder=2)
            ax.plot([low,high],[y,y],color=color,linewidth=3.1,solid_capstyle="butt",zorder=3)
            ax.plot(med,y,marker="o",markersize=4,markerfacecolor="white",markeredgewidth=.9,markeredgecolor=color,zorder=4)
            data.append(dict(panel=key,role=name,n_positions=r["n"],n_empty_legal_support=info["n_empty"],
                             p10=lo,p25=low,median=med,p75=high,p90=hi))
        ax.set_ylim(len(ROLES)-.55,-.55)
        ax.set_xlabel("Entropy (nats)")
        ax.set_xlim(-.09,3.6)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.tick_params(axis="y",length=0)
    assert max(v["p90"] for v in data)<=axes[0].get_xlim()[1]
    axes[0].set_yticks(range(len(ROLES)),LABELS)
    stem=DEST/"P88_entropy_by_role"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=f"{stem}.alignment.json",overlay_svg=f"{stem}.alignment.svg",tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.png",dpi=600)
    fig.savefig(f"{stem}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    with (DEST/"P88_entropy_source.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(data[0]))
        w.writeheader()
        w.writerows(data)
    plt.close(fig)

if __name__=="__main__":
    plot()
