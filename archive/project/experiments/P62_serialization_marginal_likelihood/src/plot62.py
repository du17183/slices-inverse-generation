"""Plot the frozen C2 novelty contrasts in percentage points."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

from common62 import H,read

lock=read('manifests/generation_lock.json')
stats=read('metrics/formal_statistics.json')['comparisons']
base=lock['strongest_tls']
cases=[('TLS vs '+('multi-view MLE' if base=='A1' else 'BFS'),f'A3-{base}:C2'),
       ('EML vs multi-view MLE','B2-A1:C2'),
       ('Tempered EML vs multi-view MLE','B3-A1:C2'),
       ('TLS vs traversal','A3-A2:C2'),
       ('Tempered EML vs EML','B3-B2:C2')]
mpl.rcParams.update({
    'font.family':'sans-serif',
    'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':8,
    'pdf.fonttype':42,
    'svg.fonttype':'none',
    'axes.spines.left':False,
    'axes.spines.right':False,
    'axes.spines.top':False,
})
fig,ax=plt.subplots(figsize=(7.2,3.4))
fig.subplots_adjust(left=.38,right=.96,bottom=.20,top=.82)
ax.axvline(0,color='#464E5A',lw=.95,zorder=1)
ax.axvline(3,color='#9A6A3D',lw=.9,ls='--',zorder=1)
ax.axhline(1.5,color='#DADFE6',lw=.65,zorder=1)
values=[0.,3.]
for i,(label,k) in enumerate(cases):
    y=4-i
    v=stats[k]
    lo,hi=v['ci_novel']
    x=v['delta_novel_pp']
    col='#4B569A' if i<3 else '#757B86'
    ax.hlines(y,lo,hi,color=col,lw=1.4,zorder=2)
    ax.scatter([x],[y],s=26,color=col,marker='o' if i<3 else 's',zorder=3)
    values.extend((lo,hi,x))
extent=max(values)-min(values)
ax.set_xlim(min(values)-.07*extent,max(values)+.07*extent)
ax.set_ylim(-.5,4.55)
ax.set_yticks(list(range(4,-1,-1)),[label for label,_ in cases])
ax.tick_params(axis='y',length=0,pad=8)
ax.set_xlabel('Difference in out-of-training unique yield (percentage points)')
ax.set_title('C2 yield with fixed training exposure',loc='left',fontweight='bold',pad=10)
fig.canvas.draw()
out=H/'figures'
fig.savefig(out/'P62_C2_novel_yield.pdf',facecolor='white')
fig.savefig(out/'P62_C2_novel_yield.svg',facecolor='white')
fig.savefig(out/'P62_C2_novel_yield.png',dpi=600,facecolor='white')
plt.close(fig)
