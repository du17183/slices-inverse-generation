"""Pointwise Pareto frontiers with explicit directions and a vector figure."""
import csv
from itertools import combinations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common51 import HERE, REPORT, DATA, dump


def frontier(points, dimensions):
    """Return nondominated labels and list all dominating points for each label."""
    def dominates(a,b):
        change=[(a[k]-b[k])*direction for k,direction in dimensions]
        return all(x>=-1e-10 for x in change) and any(x>1e-10 for x in change)
    return {a:[b for b in points if b!=a and dominates(points[b],p)] for a,p in points.items()}


def main():
    rows=list(csv.DictReader((REPORT/"P51_unified_experiment_summary.csv").open()))
    points={}
    for row in rows:
        p=points.setdefault(row["arm"],{})
        for k,v in row.items():
            if v and k not in ("arm","decode","future_heads_called"):
                p[f'{row["decode"]}_{k}']=float(v)
    pair=lambda keys,sign:[(f"{d}_{k}",sign) for d in ("C0","C2") for k in keys]
    quality=pair(("unique_rate",),1)
    joint=(quality+pair(("novel_rate","geometry","unique_per_min"),1)+pair(("proxy_mae",),-1)
           +[("C0_h1_nll",-1),("C0_h1_long_nll",-1),("C0_active_compute_phase_s",-1),
             ("C0_extra_training_params",-1),("C0_extra_inference_params",-1)])
    domains={"C0/C2 合理唯一":quality,"C0/C2 训练外唯一":pair(("novel_rate",),1),
       "C0/C2 代理 MAE":pair(("proxy_mae",),-1),
       "C0/C2 端到端吞吐":pair(("unique_per_min",),1),
       "多维共同已测坐标":joint}
    decisions={}
    for name,d in domains.items():
        decisions[name]=dict(dimensions=d,dominated_by=frontier(points,d))
    # Prefix training wall is unknown for _clock; use only directly observed completed runs.
    full={k:v for k,v in points.items() if k!="M0" and "C0_checkpoint_train_wall_s" in v}
    d=joint+[("C0_checkpoint_train_wall_s",-1)]
    decisions["整次训练臂含墙钟"]=dict(dimensions=d,dominated_by=frontier(full,d))
    dump("pareto.json",decisions)

    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Nimbus Sans","DejaVu Sans"],
        "pdf.fonttype":42,"svg.fonttype":"none",
        "font.size":8,"axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.7})
    fig,ax=plt.subplots(figsize=(7.2047,4.25),layout="constrained")
    palette={"TOP":"#2C78B8","MuToR":"#C86131","LightMTP":"#2B8B79","Control":"#525B66"}
    groups={"M":"Control","T":"TOP","R":"MuToR","L":"LightMTP"}
    free=[name for name, edges in decisions["C0/C2 合理唯一"]["dominated_by"].items() if not edges]
    coords=lambda k:(100*points[k]["C0_unique_rate"],100*points[k]["C2_unique_rate"])
    line=sorted(coords(k) for k in free)
    if len(line)>1:
        ax.step([x for x,_ in line],[y for _,y in line],where="post",linewidth=.85,
                color="#727981",zorder=2,label="_nolegend_")
    for name in points:
        x,y=coords(name)
        color=palette[groups[name[0]]]
        dotted=name.endswith("_clock")
        marker="D" if name in ("L5","L5_clock") else "o"
        ax.scatter(x,y,s=32 if name in free else 23,marker=marker,zorder=3,linewidths=.9,
                   facecolors="white" if dotted else color,edgecolors=color)
    for name,label,offset in (
         ("M2","Parallel K=2",(-2,11)),("R5_clock","MuToR R5, time-matched",(4,12)),
         ("L5","L5 control",(3,11)),("R5","MuToR R5",(3,-13))):
        ax.annotate(label,coords(name),xytext=offset,textcoords="offset points",fontsize=7,
                    color=palette[groups[name[0]]],ha="left",va="center")
    ax.set(xlabel="C0 reasonable unique structures (%)",ylabel="C2 reasonable unique structures (%)",
           xlim=(45.6,62),ylim=(76,96),xticks=range(46,63,2),
           yticks=[77.5,80,82.5,85,87.5,90,92.5,95])
    ax.set_axisbelow(True)
    handles=[Line2D([],[],linestyle="none",marker="o",markersize=4.8,color=c,label=g) for g,c in palette.items()]
    handles += [Line2D([],[],linestyle="none",marker="o",markersize=4.8,
                       markerfacecolor="white",color="#525B66",label="Time-matched")]
    ax.legend(handles=handles,ncol=3,loc="lower left",frameon=False,fontsize=6.8)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    labels=[ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels(),
            *ax.texts,*ax.get_legend().get_texts()]
    labeled_boxes=[(label.get_text(),label.get_window_extent(renderer)) for label in labels if label.get_text()]
    clipping=[label for label,box in labeled_boxes
              if not (fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1))]
    overlaps=[(a,b) for (a,x),(b,y) in combinations(labeled_boxes,2)
              if min(x.x1,y.x1)>max(x.x0,y.x0) and min(x.y1,y.y1)>max(x.y0,y.y0)]
    assert not clipping and not overlaps,(clipping,overlaps)
    dump("pareto_render_geometry.json",dict(visible_text_boxes=len(labeled_boxes),
                                             clipped_text=clipping,overlapping_text=overlaps))
    base=HERE/"figures/P51_generation_pareto"
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig,json_out=str(base)+".alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.svg")
    fig.savefig(f"{base}.png",dpi=350)
    fig.savefig(f"{base}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})


if __name__=="__main__":
    main()
