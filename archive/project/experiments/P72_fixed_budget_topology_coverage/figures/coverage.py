"""Finite-catalogue coverage curves and synchronized GPU service efficiency."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from audit_panel_alignment import require_matplotlib_panel_alignment

P=Path(__file__).resolve().parent
f=json.loads((P.parent/'fixed_budget/summary.json').read_text())
cost=json.loads((P.parent/'compute_budget/summary.json').read_text())['arms']
table={(x['mode'],x['B'],x['arm']):x['metrics'] for x in f}
bs=sorted({a['B'] for a in f})
colors={'C0':'#53617A','C2':'#197477'}
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.7,'legend.frameon':False})
fig,panels=plt.subplots(2,2,figsize=(7.204724,4.094488))
fig.subplots_adjust(left=.11,right=.975,bottom=.13,top=.87,wspace=.34,hspace=.58)
for ax,n in zip(panels.flat,'abcd',strict=True):
    ax.set_label(n)
    ax.set_title(n,loc='left',fontweight='bold',fontsize=9,pad=5)

def trend(ax,key):
    for arm,marker in (('C0','o'),('C2','s')):
        d=[table['random',b,arm][key] for b in bs]
        ax.fill_between(bs,[o['low'] for o in d],[o['high'] for o in d],color=colors[arm],alpha=.13,linewidth=0)
        ax.plot(bs,[o['mean'] for o in d],marker=marker,lw=1.3,color=colors[arm],ms=3.3,label=arm)
    ax.set_xticks(bs)
    ax.set_xlabel('Unique crystal budget')

a,b,c,d=panels.ravel()
trend(a,'composition')
a.plot(bs,bs,color='#858585',lw=.8,ls=(0,(4,2)),label='E2 and E3 (both)')
a.set_ylabel('Unique compositions or classes')
a.legend(loc='lower right',bbox_to_anchor=(1.,1.08),ncol=3,handlelength=1.2,fontsize=7,borderaxespad=0)
r=[table['random',v,'C2-C0']['composition'] for v in bs]
v=np.asarray([x['mean'] for x in r])
lo=np.asarray([x['low'] for x in r])
hi=np.asarray([x['high'] for x in r])
b.axhline(0,color='#858585',lw=.8,ls=(0,(4,2)))
b.errorbar(bs,v,yerr=np.stack((v-lo,hi-v)),marker='s',ms=3.6,lw=1.15,color=colors['C2'],capsize=2)
b.set_xticks(bs)
b.set_xlabel('Unique crystal budget')
b.set_ylabel('Composition count difference')

trend(c,'rare_families')
c.set_ylabel('Rare descriptive families')

d.bar([0,1],[cost[a]['E2_per_synced_gpu_h']/1000 for a in colors],
      color=list(colors.values()),width=.57)
d.set_xticks([0,1],list(colors))
d.set_ylim(0,11.4)
d.set_ylabel('E2 per GPU h (thousands)')
d.set_xlabel('Decoder')
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=P/'coverage.alignment.json',
                                   tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(P/'coverage.pdf')
fig.savefig(P/'coverage.svg')
fig.savefig(P/'coverage.png',dpi=600)
fig.savefig(P/'coverage.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
