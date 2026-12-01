"""Render fixed-axis conditional response and predictive distribution figures."""
from collections import defaultdict
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from core82 import OUT,SEEDS,TARGETS,fields,read,save_csv

sys.path.insert(0,os.environ.get("NATURE_FIGURE_SCRIPTS","@LOCAL_PATH@/.codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHOD={
    "F0":("Frozen","#555A65","s"),
    "F1":("Frozen T1.08","#929597","D"),
    "A2":("MLE, 1,847","#577546","o"),
    "A3":("MLE, 20,000","#176B8E","^"),
    "A4":("K2, 20,000","#AA482E","v"),
}
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                     "font.size":7.3,"axes.labelsize":7.5,"axes.titlesize":8.2,"axes.linewidth":.68,
                     "axes.spines.top":False,"axes.spines.right":False,"xtick.major.width":.7,
                     "ytick.major.width":.7,"pdf.fonttype":42,"svg.fonttype":"none","legend.fontsize":7.0})

def bundle(fig,path):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=path.with_suffix(".alignment.json"))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".png"),dpi=300)
    fig.savefig(path.with_suffix(".tiff"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

def panel(ax,i,title):
    ax.set_title(title,loc="left",pad=7)
    ax.text(-.16,1.095,chr(97+i),transform=ax.transAxes,fontsize=9,fontweight="bold",va="center")
    ax.grid(axis="y",color="#DFE2E4",linewidth=.55)
    ax.set_axisbelow(True)

def render():
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    models=read(OUT/"manifests/multitarget_and_condition_swap.json")
    owners=read(OUT/"manifests/test_arms.json")
    ids={k:[(s,owners[f"{k}-{s}"]) for s in SEEDS] if k.startswith("A") else [(0,owners[k])] for k in METHOD}
    measures=(("mean","Mean formation energy","ALIGNN energy (eV per atom)"),
              ("hits","Property window hits","Hits per request (%)"),
              ("unique","Reasonable unique structures","Unique yield (%)"),
              ("joint","Common-library novel joint yield","Joint yield (%)"))
    sources=[]
    fig,axes=plt.subplots(2,2,sharex=True,figsize=(7.15,4.85))
    fig.subplots_adjust(left=.105,right=.971,top=.91,bottom=.16,hspace=.54,wspace=.32)
    for i,(ax,(metric,title,yl)) in enumerate(zip(axes.flat,measures,strict=True)):
        panel(ax,i,title)
        ax.set_ylabel(yl)
        if i>=2:
            ax.set_xlabel("Target formation energy (eV per atom)")
        if i==0:
            ax.plot(TARGETS,TARGETS,color="#ADB1B4",linestyle=(0,(2,2)),linewidth=.8,zorder=1)
        domain=[]
        for key,ro in ids.items():
            name,c,mark=METHOD[key]
            observed=[]
            for seed,case in ro:
                x=[models[case]["targets"][str(t)]["actual"]["ALIGNN"][metric] for t in TARGETS]
                assert all(q is not None for q in x)
                observed.append(x)
                sources.extend(dict(model=name,seed=seed,case=case,target=t,metric=metric,value=q,n=160) for t,q in zip(TARGETS,x,strict=True))
            vals=np.asarray(observed)
            point=vals.mean(0)
            error=vals.std(axis=0,ddof=1) if len(vals)>1 else None
            domain.extend(vals.ravel())
            if error is not None:
                domain.extend(point-error)
                domain.extend(point+error)
            ax.errorbar(TARGETS,point,yerr=error,label=name,color=c,marker=mark,markersize=4.25,
                        linewidth=1.10,capsize=2.1,elinewidth=.60,capthick=.55,zorder=4)
        if metric=="mean":
            ax.set_ylim(min(-2.10,min(domain)-.10),max(-.39,max(domain)+.10))
        else:
            ax.set_ylim(max(0,min(domain)-7.),min(103,max(domain)+7.))
        ax.set_xticks(TARGETS,["−2.0","−1.5","−1.0","−0.5"])
        ax.set_xlim(-2.10,-.40)
        ax.yaxis.set_major_locator(MaxNLocator(6))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.52,.012),frameon=False,ncol=5,
               columnspacing=1.3,handlelength=2)
    bundle(fig,dest/"P82_response_curves")
    save_csv(dest/"P82_response_source.csv",sources)

    data=fields(OUT/"manifests/conditional_distribution_source.csv")
    by=defaultdict(list)
    for r in data:
        if r["ALIGNN"]!="":
            by[r["case"],float(r["target"])].append(float(r["ALIGNN"]))
    describe=[]
    fig,axes=plt.subplots(2,3,sharex=True,sharey=True,figsize=(7.15,4.85))
    fig.subplots_adjust(left=.104,right=.968,top=.914,bottom=.15,hspace=.53,wspace=.32)
    distro=[]
    for i,((method,ro),ax) in enumerate(zip(ids.items(),axes.flat)):
        label,col,_=METHOD[method]
        panel(ax,i,label)
        if i in (0,3):
            ax.set_ylabel("ALIGNN energy (eV per atom)")
        if i>=3:
            ax.set_xlabel("Target energy (eV per atom)")
        s=[]
        averages=[]
        for t in TARGETS:
            z=[v for _,case in ro for v in by[case,t]]
            assert z
            b=np.quantile(z,[.10,.25,.5,.75,.9]).tolist()
            s.append(dict(whislo=b[0],q1=b[1],med=b[2],q3=b[3],whishi=b[4],fliers=[]))
            averages.append(float(np.mean(z)))
            distro.extend((b[0],b[4]))
            describe.append(dict(model=label,target=t,n_scored=len(z),n_nominal=160*len(ro),p10=b[0],p25=b[1],median=b[2],p75=b[3],p90=b[4],mean=averages[-1]))
        b=ax.bxp(s,positions=list(TARGETS),widths=.21,patch_artist=True,showfliers=False,manage_ticks=False)
        for patch in b["boxes"]:
            patch.set(facecolor=col+"27",edgecolor=col,linewidth=.95)
        for obj in ("whiskers","caps","medians"):
            for artist in b[obj]:
                artist.set(color=col,linewidth=.9)
        ax.plot(TARGETS,averages,linestyle="none",marker="o",markersize=3.2,color=col)
        ax.plot(TARGETS,TARGETS,color="#ADB1B4",linestyle=(0,(2,2)),linewidth=.8,zorder=1)
        ax.set_xticks(TARGETS,["−2.0","−1.5","−1.0","−0.5"])
        ax.set_xlim(-2.22,-.28)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    low=min(min(distro),-2.)-.12
    high=max(max(distro),-.5)+.12
    axes[0,0].set_ylim(low,high)
    axes[1,2].set_axis_off()
    measures=[Line2D([],[],color="#4C6574",marker="o",ls="none",markersize=4),
              Line2D([],[],color="#4C6574",linewidth=1.1),
              Line2D([],[],color="#ADB1B4",linestyle=(0,(2,2)),linewidth=.8)]
    axes[1,2].legend(measures,["Mean","Median and P10–P90","Ideal response"],loc="center",frameon=False)
    bundle(fig,dest/"P82_property_distributions")
    save_csv(dest/"P82_distribution_statistics.csv",describe)

if __name__=="__main__":
    render()
