"""Render the archived pointer-only calibration diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from report99 import rows

root=Path(__file__).resolve().parents[1]
cal=rows("endpoint_calibration")
colors={"PRA-MLE":"#126e82","PRA-K2":"#9c4d0b"}

fig, axes=plt.subplots(1,3,figsize=(10.8,3.8),layout="constrained",sharex=True,sharey=True)
for ax, role in zip(axes, ("ALL","U","V"),strict=True):
    ax.plot([0,1],[0,1], color="#85909a", linewidth=1, linestyle="--", label="Perfect calibration")
    for arm,color in colors.items():
        group=[r for r in cal if r["arm"]==arm and r["stratum"]==role]
        observed=[r for r in group if int(r["n"])>0]
        x=[float(r["mean_confidence"]) for r in observed]
        y=[float(r["top1"]) for r in observed]
        ax.plot(x,y,color=color,linewidth=1,alpha=.65)
        sizes=[12+35*int(r["n"])/max(int(z["n"]) for z in observed) for r in observed]
        ax.scatter(x,y,color=color,s=sizes, label=arm,zorder=3)
    ax.set_title({"ALL":"All endpoints","U":"First endpoint (U)","V":"Second endpoint (V)"}[role])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlim=(0,1.02), ylim=(0,1.02), xticks=(0,.25,.5,.75,1),yticks=(0,.25,.5,.75,1),
           xlabel="Pointer confidence")
    ax.spines[["right","top"]].set_visible(False)
axes[0].set_ylabel("Observed Top-1 accuracy")
axes[0].legend(loc="upper left",frameon=False,fontsize=8)
fig.suptitle("P93 archived pointer probabilities conditioned on legal endpoints",fontweight="semibold")
fig.savefig(root/"reports/P99_pointer_reliability.png",dpi=180,bbox_inches="tight")
