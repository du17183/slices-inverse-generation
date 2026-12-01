"""Weight-grid evidence, based exclusively on the frozen development request list."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

from study48 import DATA, HERE, WEIGHTS, data

sys.path.insert(0,str(Path("@LOCAL_PATH@/.codex/skills/nature-figure/scripts")))
from audit_panel_alignment import require_matplotlib_panel_alignment


def main():
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],"font.size":6,"axes.spines.top":False,
        "axes.spines.right":False,"axes.linewidth":.7,"pdf.fonttype":42,"svg.fonttype":"none",
        "legend.frameon":False,"xtick.major.size":2.5,"ytick.major.size":2.5})
    shade={"C0":"#355C7D","C2":"#AA6049"}
    marker={"C0":"o","C2":"s"}
    rows=data(DATA/"dev_results.json")["cells"]
    q={(r["arm"],r["decode"]):r for r in rows}
    selected=data(DATA/"dev_selection.json")["arm"]
    vals=list(WEIGHTS.values())
    diag=data(DATA/"gradient_diagnostics.json")["validation"]
    fig, axes=plt.subplots(2,4,figsize=(7.205,4.291))
    ax=axes.ravel()
    fig.subplots_adjust(left=.081,right=.976,top=.90,bottom=.14,wspace=.78,hspace=.88)

    def loss_panel(axis,field,label,scale=1,decodes=("C0","C2")):
        for d in decodes:
            axis.plot(vals,[q[a,d][field]*scale for a in WEIGHTS],color=shade[d],marker=marker[d],
                      linewidth=1.2,markersize=3)
        axis.set_ylabel(label)

    loss_panel(ax[0],"rate_unique","C0 valid unique (%)",100,("C0",))
    loss_panel(ax[1],"rate_unique","C2 valid unique (%)",100,("C2",))
    loss_panel(ax[2],"rate_novel","Unseen valid unique (%)",100)
    loss_panel(ax[3],"rate_proxy_mae","Proxy MAE (eV/atom)")
    h=[diag[a]["2000"]["nll"]["H1"] for a in WEIGHTS]
    ax[4].plot(vals,h,color="#4F5054",marker="o",linewidth=1.2,markersize=3)
    ax[4].set_ylabel("Next-token NLL")
    loss_panel(ax[5],"rate_geometry","P30 mean distance")
    coords={a:(100*q[a,"C0"]["rate_unique"],100*q[a,"C2"]["rate_unique"]) for a in WEIGHTS}
    pareto=[a for a,(x,y) in coords.items() if not any(xx>=x and yy>=y and (xx>x or yy>y) for xx,yy in coords.values())]
    if len(pareto)>=2:
        x,y=zip(*sorted(coords[a] for a in pareto))
        ax[6].plot(x,y,linewidth=1.,color="#86938B",zorder=1)
    for a,(x,y) in coords.items():
        ax[6].scatter(x,y,s=13,color="#212B25" if a==selected else "#82938A",zorder=3)
        anchor={"W4":(3,-10),"W2":(-3,6)}.get(a,(2,3))
        ax[6].annotate(a,(x,y),xytext=anchor,textcoords="offset points",fontsize=5.5,
                       ha="right" if a=="W2" else "left")
    ax[6].margins(.14,.16)
    ax[6].set_xlabel("C0 valid unique (%)")
    ax[6].set_ylabel("C2 valid unique (%)")
    fig.delaxes(ax[7])
    fig.legend(handles=[Line2D([],[],color=shade[d],marker=marker[d],markersize=3,label=d) for d in ("C0","C2")],
               loc="center",bbox_to_anchor=(.89,.28),fontsize=7)
    for i,axes_ in enumerate(ax[:7]):
        axes_.text(-.26,1.12,chr(ord("a")+i),transform=axes_.transAxes,fontweight="bold",fontsize=8)
        axes_.yaxis.set_major_locator(MaxNLocator(4))
        if i<6:
            axes_.set_xticks(vals,labels=("0",".25",".5",".75","1"))
            axes_.set_xlabel("Auxiliary weight")
        else:
            axes_.xaxis.set_major_locator(MaxNLocator(4))
    ax[3].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax[5].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    dest=HERE/"figures"
    dest.mkdir(exist_ok=True)
    require_matplotlib_panel_alignment(fig,json_out=dest/"weight_sensitivity.alignment.json",
                                        require_panel_labels=True,strict=True)
    fig.savefig(dest/"weight_sensitivity.pdf")
    fig.savefig(dest/"weight_sensitivity.svg")
    fig.savefig(dest/"weight_sensitivity.png",dpi=300)
    text=(f"Quantitative grid. Weight sensitivity uses one training seed (42), 300 paired requests per weight and decoder, "
          f"and 30 crystal groups. Panels a–f show point estimates. The grouped paired intervals are retained in dev_results.json. "
          f"Panel g shows the point-estimate Pareto set {pareto}. The darkest marker identifies {selected}, chosen by the frozen rule; "
          "axis labels mark the decoder and denominators. Source data: ../data/dev_results.json and ../data/gradient_diagnostics.json.\n")
    (dest/"weight_sensitivity.caption.txt").write_text(text)
    plt.close(fig)


if __name__ == "__main__":
    main()
