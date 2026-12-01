"""P77 experimental data plotted at the measured checkpoint steps."""
from pathlib import Path
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from common77 import ARMS, OUT, read

scripts=Path(os.environ.get("NATURE_FIGURE_SCRIPTS","@LOCAL_PATH@/.codex/skills/nature-figure/scripts"))
sys.path.insert(0,str(scripts))
from audit_panel_alignment import require_matplotlib_panel_alignment

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "font.size":8,"axes.labelsize":8,
    "axes.titlesize":8.5,"axes.titleweight":"medium","axes.linewidth":.65,"axes.spines.top":False,
    "axes.spines.right":False,"xtick.major.width":.65,"ytick.major.width":.65,"pdf.fonttype":42,
    "svg.fonttype":"none","savefig.bbox":None,"legend.fontsize":7.1})

COLORS={"A1":"#717B87","A2":"#28649A","A3":"#AD3D44","A4":"#75618A"}
MARKERS={"A1":"s","A2":"^","A3":"o","A4":"D"}
LABEL={"A1":"MLE","A2":"K=2 MTP","A3":"BSP","A4":"BSP-Shuffled"}
DATA=read(OUT/"analysis/checkpoint_metrics.json")


def metrics(figure_name,fields,ncols):
    dest=OUT/"figures"
    rows=(len(fields)+ncols-1)//ncols
    fig,axes=plt.subplots(rows,ncols,figsize=(7.204725,3.858268),squeeze=False)
    fig.subplots_adjust(left=.113,right=.977,bottom=.118,top=.825, wspace=.45,hspace=.73)
    timestamps=sorted({int(k[3:]) for k in DATA if k.startswith("A3")})
    for j,(ax,(tag,get,ylim)) in enumerate(zip(axes.flat,fields,strict=True)):
        base=get(DATA["A0s0000"])
        at=get(DATA["ATs0000"])
        for arm in ARMS:
            x=[0,*timestamps]
            y=[base,*[get(DATA[f"{arm}s{s:04}"]) for s in timestamps]]
            ax.plot(x,y,color=COLORS[arm],marker=MARKERS[arm],ms=4 if arm=="A3" else 3.1,
                    lw=1.5 if arm=="A3" else 1.1,label=LABEL[arm],
                    zorder=4 if arm=="A3" else 3)
        ax.axhline(base,ls="--",lw=.9,color="#303942",label="Frozen+C2")
        ax.axhline(at,ls=":",lw=1,color="#89929A",label="Frozen+C2, T=1.08")
        ax.set_title(tag,loc="left",pad=8)
        ax.text(-.16,1.15,chr(97+j),transform=ax.transAxes,fontsize=9,fontweight="bold",va="center")
        ax.set_xticks([0,*timestamps])
        ax.tick_params(axis="x",labelsize=6.5 if ncols==3 else 8)
        ax.set_xlim(-100,max(timestamps)+100)
        if ylim:
            ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#D7DCE0",lw=.5)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend([handles[k] for k in (4,5,0,1,2,3)],[labels[k] for k in (4,5,0,1,2,3)],
               loc="upper center",bbox_to_anchor=(.53,.989),ncol=3,frameon=False,columnspacing=2.1,handlelength=1.9)
    fig.text(.54,.032,"Saved checkpoint (optimizer updates)",ha="center",fontsize=8)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=dest/f"{figure_name}.alignment.json")
    fig.savefig(dest/f"{figure_name}.pdf")
    fig.savefig(dest/f"{figure_name}.svg")
    fig.savefig(dest/f"{figure_name}.png",dpi=300)
    fig.savefig(dest/f"{figure_name}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


def alignn(metric):
    return lambda d:d["metrics"]["ALIGNN"][metric]


if __name__=="__main__":
    metrics("P77_primary_trajectories",[
        ("Strict-library-external unique (%)",alignn("novel"),(50,100)),
        ("ALIGNN joint yield (%)",alignn("joint"),(0,60)),
        ("P0 joint yield (%)",lambda r:r["metrics"]["P0"]["joint"],(0,35)),
        ("Matched to fine-tuning train set (%)",lambda r:r["exposure"]["train"],(0,45)),
    ],2)
    metrics("P77_coverage_trajectories",[
        ("Reasonable requests (%)",alignn("reasonable"),(80,100)),
        ("Reasonable E3-unique (%)",alignn("unique"),(55,100)),
        ("Expanded novel (%)",alignn("expanded_novel"),(50,100)),
        ("Covered E2 classes",lambda r:r["diag"]["e2_unique"],(190,310)),
        ("Mean geometric distance",lambda r:r["diag"]["geometry_mean"],None),
        ("Mean generated tokens",lambda r:r["mean_tokens"],None),
    ],3)
