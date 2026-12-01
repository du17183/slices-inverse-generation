"""Draw supervised scaling with paired request resampling from the sealed panels."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from common81 import OUT,fields,save_csv,sizes

sys.path.insert(0,os.environ.get("NATURE_FIGURE_SCRIPTS","@LOCAL_PATH@/.codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS=(("MLE","#1B6078","o"),("K2","#A3482B","^"))
PANELS=(("early_stop","test","Independent early stopping"),("equal_tokens","matched","Equal 2M main-task tokens"))
METRICS=(("joint","ALIGNN joint yield (%)","ALIGNN_joint_pp"),("novel","Novel reasonable structures (%)","common_novel_pp"))
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "font.size":7.4,"axes.labelsize":7.4,"axes.titlesize":8.4,"axes.linewidth":.7,"axes.spines.top":False,
    "axes.spines.right":False,"xtick.major.width":.65,"ytick.major.width":.65,"pdf.fonttype":42,
    "svg.fonttype":"none","legend.fontsize":7.4,"legend.frameon":False})

def points():
    q=fields(OUT/"reports/P81_experiment_summary.csv")
    rows=[]
    for panel,phase,_ in PANELS:
        with np.load(OUT/phase/"analysis/boot_tapes.npz",allow_pickle=False) as z:
            for r in q:
                if r["comparison"]!=panel or r["method"] not in {"MLE","K2"}:
                    continue
                for metric,_,col in METRICS:
                    b=z[f"{r['case']}/ALIGNN/{metric}"]
                    p=float(r[col])
                    low,hi=np.quantile(b-b.mean()+p,[.025,.975])
                    rows.append(dict(panel=panel,measure=metric,method=r["method"],n=int(r["data_n"]),
                           step=int(r["selected_step"]),requests=int(r["n_requests"]),estimate_pct=p,
                           ci_low_pct=max(0,min(p,low)),ci_high_pct=min(100,max(p,hi))))
    assert len(rows)==32
    return rows

def draw():
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    data=points()
    save_csv(dest/"P81_scaling_source.csv",data)
    fig,axes=plt.subplots(2,2,sharex=True,sharey="row",figsize=(7.0,4.75))
    fig.subplots_adjust(left=.113,right=.972,top=.895,bottom=.153,wspace=.25,hspace=.42)
    for i,(metric,label,_) in enumerate(METRICS):
        q=[r for r in data if r["measure"]==metric]
        ylo=max(0,min(r["ci_low_pct"] for r in q)-3)
        yhi=min(100,max(r["ci_high_pct"] for r in q)+3)
        for j,(panel,_,title) in enumerate(PANELS):
            ax=axes[i,j]
            ax.text(-.18,1.13,"abcd"[2*i+j],transform=ax.transAxes,fontweight="bold",fontsize=9.5)
            if i==0:
                ax.set_title(title,loc="left",pad=12)
            if j==0:
                ax.set_ylabel(label)
            if i==1:
                ax.set_xlabel("Independent training structures")
            for k,(method,col,marker) in enumerate(METHODS):
                found=sorted((r for r in q if r["panel"]==panel and r["method"]==method),key=lambda x:x["n"])
                assert tuple(r["n"] for r in found)==sizes()
                xp=np.asarray([r["n"] for r in found])+(k-.5)*360
                y=np.asarray([r["estimate_pct"] for r in found])
                err=np.asarray([y-[r["ci_low_pct"] for r in found],[r["ci_high_pct"] for r in found]-y])
                ax.errorbar(xp,y,yerr=err,marker=marker,ms=4.4,label=method,color=col,
                            linewidth=1.15,capsize=2.4,capthick=.65,elinewidth=.75)
            ax.set_xticks(sizes(),["1,847","5,000","10,000","20,000"])
            ax.set_xlim(700,21400)
            ax.set_ylim(ylo,yhi)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y",color="#DBDFE0",linewidth=.52)
            ax.set_axisbelow(True)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.54,.015),ncol=2,columnspacing=2.3)
    fig.canvas.draw()
    stem=dest/"P81_scaling"
    require_matplotlib_panel_alignment(fig,json_out=stem.with_suffix(".alignment.json"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"),dpi=300)
    fig.savefig(stem.with_suffix(".tiff"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

if __name__=="__main__":
    draw()
