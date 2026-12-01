"""Export the P42 composition-coverage and energy-spread figure."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator

from common42 import HERE,DATA,csvrows,table


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--qa-tools",required=True,type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.qa_tools))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    out=HERE/"figures"
    rows=[v for v in csvrows(DATA/"composition_group_manifest.csv") if v["scope"]=="train"]
    assert len(rows)==1819
    structures=Counter(int(r["independent_structures"]) for r in rows)
    labels=Counter(int(r["label_records"]) for r in rows)
    category=sorted(set(structures)|set(labels))
    repeated=sorted([r for r in rows if int(r["independent_structures"])>=2],key=lambda r:float(r["span"]))
    assert len(repeated)==27
    ranges=np.array([float(r["span"]) for r in repeated])
    table(out/"composition_distribution_source.csv",[
        dict(count=k,structures_per_formula_frequency=structures[k],labels_per_formula_frequency=labels[k]) for k in category])
    table(out/"energy_range_distribution_source.csv",[
        dict(composition=r["formula"],comp_key=r["comp_key"],range_eV_per_atom=x,cdf=(i+1)/len(ranges))
        for i,(r,x) in enumerate(zip(repeated,ranges,strict=True))])
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans","sans-serif"],
                         "font.size":7.0,"axes.labelsize":8.0,"axes.titlesize":8.5,"legend.fontsize":6.8,
                         "xtick.labelsize":7.0,"ytick.labelsize":7.0,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none","axes.linewidth":.75,"legend.frameon":False,
                         "savefig.facecolor":"white","text.color":"#1D3038","axes.labelcolor":"#1D3038",
                         "axes.edgecolor":"#586970","xtick.color":"#354A54","ytick.color":"#354A54"})
    fig,axes=plt.subplots(1,2,figsize=(7.204725,2.755906))
    fig.subplots_adjust(left=.105,right=.965,bottom=.22,top=.79,wspace=.37)
    a,b=axes
    for ax,label,title in zip(axes,("a","b"),("Composition coverage","Within-composition energy range"),strict=True):
        ax.text(-.16,1.15,label,transform=ax.transAxes,fontsize=9,fontweight="bold",ha="left",va="bottom")
        ax.set_title(title,loc="left",fontweight="bold",pad=13.)
        ax.tick_params(length=2.6,width=.65)
    colors=("#1A6870","#596B76")
    xx=np.arange(len(category))
    a.bar(xx-.16,[structures[k]-.72 for k in category],bottom=.72,width=.28,color=colors[0],label="Independent structures")
    a.bar(xx+.16,[labels[k]-.72 for k in category],bottom=.72,width=.28,edgecolor=colors[1],facecolor="none",linewidth=.8,label="Label records")
    a.set(yscale="log",ylim=(.72,3800),xlim=(-.55,2.6),xticks=xx,xticklabels=[str(k) for k in category],
          xlabel="Count per composition",ylabel="Composition groups")
    a.yaxis.set_major_locator(FixedLocator([1,10,100,1000]))
    a.set_yticklabels(["1","10","100","1,000"])
    a.minorticks_off()
    a.legend(loc="upper right",bbox_to_anchor=(1.00,1.02),handlelength=1.35,borderpad=.2)
    for i,k in enumerate(category):
        a.text(i,structures[k]*1.17,f"{structures[k]:,}",ha="center",va="bottom",fontsize=6.5,color=colors[0])
    b.step(np.r_[0.,ranges,.073],np.r_[0.,np.arange(1,len(ranges)+1)/len(ranges),1.],
           where="post",color=colors[0],lw=1.7)
    b.scatter(ranges,np.arange(1,len(ranges)+1)/len(ranges),s=7,color=colors[0],zorder=4,linewidths=0.)
    for x in (.01,.05):
        b.axvline(x,linewidth=.7,linestyle=(0,(2,2)),color="#ADB8BD",zorder=0)
    b.set(xlim=(0,.074),ylim=(0,1.06),xticks=np.arange(0,.071,.02),yticks=[0,.25,.5,.75,1],
          xlabel="Formation-energy range (eV/atom)",ylabel="Cumulative fraction")
    b.set_yticklabels(["0","0.25","0.50","0.75","1.00"])
    b.text(.030,.14,"27 multi-structure\ncompositions",ha="center",va="bottom",fontsize=7,color="#354A54")
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(out/"composition_energy.alignment.json"),
                                       tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(out/"composition_energy.svg")
    fig.savefig(out/"composition_energy.pdf")
    fig.savefig(out/"composition_energy.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    fig.savefig(out/"composition_energy.png",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    main()
