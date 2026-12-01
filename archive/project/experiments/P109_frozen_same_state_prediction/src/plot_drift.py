"""Draw ordinal position profiles from the prespecified bootstrap summaries."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
from audit_panel_alignment import require_matplotlib_panel_alignment
from p109io import HERE,D,read

matplotlib.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],"font.size":7.5,"pdf.fonttype":42,"svg.fonttype":"none",
    "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.7,
    "axes.labelsize":8,"legend.frameon":False,"legend.fontsize":7})
out=HERE/"figures"
fig,ax=plt.subplots(figsize=(3.504,2.95))
fig.subplots_adjust(left=.21,right=.978,bottom=.24,top=.88)
records={}
for scope,color,style,offset in [("pilot","#6E7276","o--",-.045),("test","#1E526E","s-",.045)]:
    series=[x for x in read(D/f"{scope}_summary.json")["position_curve"] if x["metric"]=="delta"]
    records[scope]=series
    y=[r["mean"] for r in series]
    low=[r["mean"]-r["ci95"][0] for r in series]
    high=[r["ci95"][1]-r["mean"] for r in series]
    ax.errorbar([i+offset for i in range(4)],y,yerr=(low,high),fmt=style,color=color,
                capsize=2.6,markersize=4.4,linewidth=1,elinewidth=.8,
                label="Pilot" if scope=="pilot" else "Held-out test")
ax.axhline(.010,color="#975A1B",linewidth=.9,linestyle=(0,(2,2)),label="Practical threshold")
ranges=["0–63","64–127","128–255","256–414"]
ax.set_xticks(range(4),[f"{name}\n({a['n']}, {b['n']})" for name,a,b in
                           zip(ranges,records["pilot"],records["test"])])
ax.set_xlabel("Observed prefix tokens (pilot n, test n)",labelpad=7)
ax.set_ylabel("Excess legal-support JS (nat)",labelpad=6)
ax.set(xlim=(-.36,3.36),ylim=(-.004,.37))
ax.yaxis.set_major_locator(MultipleLocator(.08))
ax.legend(loc="lower left", bbox_to_anchor=(-.025,.99),ncols=3,handlelength=1.4,columnspacing=.9)
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=str(out/"p109_drift_alignment.json"),strict=True)
fig.savefig(out/"p109_position_drift.svg", facecolor="white")
fig.savefig(out/"p109_position_drift.pdf", facecolor="white")
fig.savefig(out/"p109_position_drift.png", dpi=600, facecolor="white")
