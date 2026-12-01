from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from audit_panel_alignment import require_matplotlib_panel_alignment

F=Path(__file__).resolve().parent
data=json.loads((F.parent/'statistics/P30_analysis.json').read_text())
parts=json.loads((F.parent/'statistics/admission_decomposition.json').read_text())['pairs']
curve=data['curves']
n=np.array([x['n'] for x in curve])
assert n.tolist()==[25,50,75,83]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False})
fig,axs=plt.subplots(1,2,figsize=(7.204724,2.598425))
fig.subplots_adjust(left=.115,bottom=.24,top=.79,right=.977,wspace=.33)
color={'C0':'#53617A','C2':'#197477'}
for ax,label in zip(axs,('a','b'),strict=True):
    ax.set_label(label)
    ax.set_title(label,loc='left',fontweight='bold',fontsize=9,pad=7)
    ax.set_ylabel('Mean pairwise distance')
    ax.set_ylim(.0 if label=='b' else .25,.55)

ax=axs[0]
for arm,mark in (('C0','o'),('C2','s')):
    z=[c[arm+'_pair'] for c in curve]
    med=np.array([a['median'] for a in z])
    lo,hi=np.transpose([(x['p025'],x['p975']) for x in z])
    ax.fill_between(n,lo,hi,color=color[arm],alpha=.12,linewidth=0)
    ax.plot(n,med,marker=mark,lw=1.4,ms=4,color=color[arm],label=arm)
ax.set_xticks(n)
ax.set_xlabel('Unique structures per arm')
ax.legend(loc='lower right',bbox_to_anchor=(1.0,1.055),ncol=2,handlelength=1.0,columnspacing=.8,borderaxespad=0)

ax=axs[1]
ref=data['arms']['C0']['pair']
labels=['Both\nretained','One retained,\none added','Both\nadded']
v=[r['mean'] for r in parts]
ax.bar(np.arange(3),v,color=['#689899','#388B8C','#197477'],width=.56)
ax.axhline(ref,color=color['C0'],ls=(0,(3,2)),lw=1)
ax.annotate('C0 mean',(2.33,ref),xytext=(0,4),textcoords='offset points',ha='right',va='bottom',
            color=color['C0'],fontsize=7)
ax.set_xticks(np.arange(3),labels)
ax.set_xlim(-.53,2.55)
ax.set_xlabel('Pair membership in C2')
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=F/'sample_size.alignment.json',
                                   tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(F/'sample_size.pdf')
fig.savefig(F/'sample_size.svg')
fig.savefig(F/'sample_size.png',dpi=600)
fig.savefig(F/'sample_size.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
