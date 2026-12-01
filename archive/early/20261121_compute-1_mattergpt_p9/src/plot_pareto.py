"""Plot predicted selections at their archived-label coordinates on the fixed pool."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"candidate_search"
data=pd.read_csv(out/"pareto_pool.csv")

plt.rcParams.update({
    "font.size":8,"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,
    "axes.spines.right":False,"axes.linewidth":.65,"legend.frameon":False,
})

fig,axes=plt.subplots(2,2,figsize=(7.08,5.25))
fig.subplots_adjust(left=.125,right=.978,bottom=.144,top=.92,wspace=.3,hspace=.53)
upper=np.log1p(data[["truth_dist_eform","truth_dist_gap"]].max()).to_numpy()*1.04
marks=[0,.5,1,2,4,8,16,32]
for (i,block),ax in zip(data.groupby("target_id"),axes.flat):
    x,y=np.log1p(block.truth_dist_eform),np.log1p(block.truth_dist_gap)
    ax.add_patch(Rectangle((0,0),np.log(2),np.log(2),color="#dbecea",alpha=.75,lw=0))
    ax.scatter(x,y,c="#808b94",s=7,alpha=.53,edgecolor="none",label="Held-out candidates")
    mask=block.truth_front_layer==0
    ax.scatter(x[mask],y[mask],c="#126766",s=21,edgecolor="white",linewidth=.45,label="Label-based front",zorder=4)
    mask=block.pred_front_layer==0
    ax.scatter(x[mask],y[mask],s=33,facecolor="none",edgecolor="#ae571e",linewidth=.8,
               label="Predicted front",zorder=5)
    ax.set_xlim(-.105,upper[0])
    ax.set_ylim(-.105,upper[1])
    for a,u in ((ax.xaxis,upper[0]),(ax.yaxis,upper[1])):
        subset=[m for m in marks if np.log1p(m)<u]
        a.set_major_locator(FixedLocator(np.log1p(subset)))
        a.set_major_formatter(FixedFormatter([f"{m:g}" for m in subset]))
    ef,eg=block.iloc[0][["target_eform","target_gap"]]
    ax.set_title(f"({chr(97+i)})  Target ({ef:g}, {eg:g})",loc="left",fontsize=9,pad=5)
    if i in (0,2):
        ax.set_ylabel("Band-gap distance")
    if i in (2,3):
        ax.set_xlabel("Formation-energy distance")
    ax.tick_params(length=2.5,pad=2.5)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",ncol=3,bbox_to_anchor=(.52,.012),
           handletextpad=.4,columnspacing=1.7,borderaxespad=0.)
fig.canvas.draw()
base=out/"pareto_front"
require_matplotlib_panel_alignment(fig,json_out=f"{base}.alignment.json",
                                    overlay_svg=f"{base}.alignment.svg",
                                    tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(f"{base}.pdf")
fig.savefig(f"{base}.svg")
fig.savefig(f"{base}.png",dpi=450)
plt.close(fig)
