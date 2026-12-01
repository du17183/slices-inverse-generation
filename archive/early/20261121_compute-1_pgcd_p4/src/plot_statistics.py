"""Editable PDF/SVG descriptors for exploratory rank labels."""
from pathlib import Path
import os
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from audit_panel_alignment import require_matplotlib_panel_alignment

root = Path(os.environ["P4"])
out = root/"property_analysis/figures"
rows = [json.loads(line) for line in (root/"periodic_rank/structures.jsonl").read_text().splitlines()]
group = [[r for r in rows if r["alternatives"]["mininn"].get("rank_max_component")==d] for d in range(4)]
assert [len(x) for x in group]==[1,10,84,2284]
colors = ["#746A86","#9A711C","#2C776F","#2E5482"]
tm = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg".split())
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],"font.size":8,"axes.titlesize":9,"axes.labelsize":8,
                     "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,
                     "svg.fonttype":"none","pdf.fonttype":42,"axes.spines.right":False,
                     "axes.spines.top":False,"axes.linewidth":0.7,"legend.frameon":False,
                     "lines.linewidth":1.0,"savefig.facecolor":"white"})
ticks = [f"{d}\n(n={len(g):,})" for d,g in enumerate(group)]


def panel(ax, letter):
    ax.set_title(letter,loc="left",fontweight="bold",pad=6)


def box(ax,key):
    for index,g in enumerate(group):
        y = [r[key] for r in g]
        if len(y)==1:
            ax.scatter([index], y, color=colors[index],s=12,zorder=3)
        else:
            ax.boxplot([y],positions=[index],widths=.52,patch_artist=True,manage_ticks=False,
                boxprops={"edgecolor":colors[index],"facecolor":colors[index]+"30"},
                whiskerprops={"color":colors[index]} ,capprops={"color":colors[index]},
                medianprops={"color":colors[index],"linewidth":1.4},
                flierprops={"marker":".","markersize":2.3,"markeredgecolor":colors[index],
                            "markerfacecolor":colors[index],"alpha":.55})
    ax.set_xlim(-.52,3.52)
    ax.set_xticks(range(4),ticks)
    ax.set_xlabel("Bonding rank (MinimumDistanceNN)")


def ecdf(ax, key, limits):
    for d,g in enumerate(group):
        sorted_y=np.sort([r[key] for r in g])
        x=np.r_[limits[0], sorted_y, limits[1]]
        y=np.r_[0,np.arange(1,len(g)+1)/len(g),1]
        ax.step(x,y,where="post",color=colors[d],label=f"Rank {d}",linewidth=1.2,alpha=.92)
    ax.set_ylim(-.02,1.04)
    ax.set_ylabel("Cumulative fraction")


def save(fig, filename):
    stem=out/filename
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=f"{stem}.alignment.json",
                                        tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.png",dpi=600)
    plt.close(fig)


fig, ax = plt.subplots(2,2,figsize=(7.205,5.197))
fig.subplots_adjust(left=.13,right=.975,bottom=.14,top=.92,wspace=.39,hspace=.74)
fig.suptitle("Property distributions by bonding rank",x=.13,y=.98,ha="left",fontsize=10,fontweight="bold")
for i,(key,label) in enumerate((("formation_energy_per_atom","Formation energy (eV per atom)"),("band_gap","Band gap (eV)"))):
    box(ax[i,0],key)
    ax[i,0].set_ylabel(label)
    low,high=ax[i,0].get_ylim()
    ecdf(ax[i,1],key,(low,high))
    ax[i,1].set_xlabel(label)
    ax[i,1].set_xlim(low,high)
    for j in range(2):
        panel(ax[i,j],"abcd"[2*i+j])
ax[1,1].legend(loc="lower right")
save(fig,"property_by_rank")

fig, ax = plt.subplots(1,2,figsize=(7.205,3.386))
fig.subplots_adjust(left=.11,right=.975,bottom=.32,top=.8,wspace=.41)
fig.suptitle("Size and composition by bonding rank",x=.11,y=.97,ha="left",fontsize=10,fontweight="bold")
box(ax[0],"n_atoms_CIF")
ax[0].set_ylabel("Atoms in stored CIF")
categories=[]
for g in group:
    v=[sum(len(r["elements"])==1 for r in g),
       sum(len(r["elements"])>1 and bool(tm & r["elements"].keys()) for r in g)]
    categories.append([*v,len(g)-sum(v)])
vals = np.array(categories)/np.array([len(x) for x in group])[:,None]
for j,(c,l) in enumerate(zip(("#ADBCCC","#406989","#D5A858"),("Single element","Multielement with TM","Other multielement"),strict=True)):
    ax[1].bar(np.arange(4),vals[:,j],.55,bottom=vals[:,:j].sum(axis=1),color=c,label=l)
ax[1].set_xticks(range(4),ticks)
ax[1].set_xlabel("Bonding rank (MinimumDistanceNN)")
ax[1].set_ylabel("Composition fraction")
ax[1].set_ylim(0,1.06)
handles, names = ax[1].get_legend_handles_labels()
fig.legend(handles,names,loc="lower center",bbox_to_anchor=(.53,.025),ncols=3,
           columnspacing=.95,handlelength=1.3,fontsize=7)
for i,a in enumerate(ax):
    panel(a,"ab"[i])
save(fig,"composition_by_rank")
