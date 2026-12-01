"""P71 paired feasibility and conditional effective graph coverage figure."""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from audit_panel_alignment import require_matplotlib_panel_alignment

P=Path(__file__).resolve().parent
summary=json.loads((P.parent/'statistics/summary.json').read_text())
colors={'C0':'#53617A','C2':'#197477'}
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False})
fig,axs=plt.subplots(1,2,figsize=(7.204724,2.637795))
fig.subplots_adjust(left=.115,bottom=.25,top=.82,right=.971,wspace=.37)
for ax,n in zip(axs,('a','b'),strict=True):
    ax.set_label(n)
    ax.set_title(n,loc='left',fontweight='bold',fontsize=9,pad=7)
ax=axs[0]
arms=('C0','C2')
tracks=('natural','anchored')
for i,arm in enumerate(arms):
    rate=[summary['details'][x][arm]['reasonable']/summary['details'][x][arm]['requests'] for x in tracks]
    ax.bar(np.arange(2)+(-.17 if i==0 else .17),rate,width=.32,color=colors[arm],label=arm)
ax.set_xticks(np.arange(2),['Natural','Node-prefilled'])
ax.set_ylim(0,1.03)
ax.set_ylabel('Reasonable / all requests')
ax.legend(loc='lower right',bbox_to_anchor=(1.,1.06),borderaxespad=0,ncol=2,handlelength=1.0)
ax=axs[1]
v=summary['anchored_balanced']['details']
x=[a['n_each'] for a in v]
y=[a['difference_E2_effective'] for a in v]
ax.axhline(0,lw=.8,ls=(0,(3,2)),color='#707780')
ax.scatter(x,y,marker='o',s=14,alpha=.7,color=colors['C2'],edgecolors='none')
ax.set_xlabel('Resolved endpoints per arm')
ax.set_ylabel('Effective E2 count difference')
if x:
    low=min(x)
    high=max(x)
    ax.set_xlim(low-.5,high+.5 if high>low else low+1.)
    ax.set_xticks(sorted(set(x))[::max(1,(len(set(x))+5)//6)])
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=P/'summary.alignment.json',
                                  tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(P/'summary.pdf')
fig.savefig(P/'summary.svg')
fig.savefig(P/'summary.png',dpi=600)
fig.savefig(P/'summary.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
