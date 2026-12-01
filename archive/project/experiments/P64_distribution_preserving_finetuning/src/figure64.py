"""Publication-oriented P64 source-data grids."""
import os
from pathlib import Path
import subprocess
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from p64 import H, read


QA=H/'.runtime/figure_qa'
sys.path.insert(0,str(QA))
from audit_panel_alignment import require_matplotlib_panel_alignment


COLORS=dict(F='#4F555D',M='#A85137',K='#0D746F',A1='#A85137',A2='#614F9B',A3='#8B7460',
            A5='#313C70',A6='#0D746F')
NAMES={'A1':'MLE','A2':'Multi-view MLE','A3':'Hard-Min','A5':'EML','A6':'K2 MTP'}
CASES=[('M','MLE'),('K','K2 MTP')]


def style():
    mpl.rcParams.update({
      'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.labelsize':8,
      'axes.titlesize':9,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
      'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
      'axes.linewidth':.7,'legend.frameon':False,'savefig.facecolor':'white',
      'xtick.major.size':3,'ytick.major.size':3})


def panel(ax,letter):
    ax.set_title(letter,loc='left',fontweight='bold',pad=8)
    ax.grid(axis='y',color='#E9EBEE',linewidth=.55,zorder=0)


def save(fig,name):
    dest=H/'figures'/name
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(dest)+'.alignment.json',
        overlay_svg=str(dest)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(f'{dest}.pdf')
    fig.savefig(f'{dest}.svg')
    fig.savefig(f'{dest}.png',dpi=360)
    plt.close(fig)


def trajectory():
    q=read('metrics/trajectory.json')
    fig,axs=plt.subplots(2,3,figsize=(9.6,5.75))
    fig.subplots_adjust(left=.10,right=.97,bottom=.12,top=.84,wspace=.48,hspace=.64)
    handles=[]
    for ii,dc in enumerate(('C2','C0')):
        for jj,(key,label) in enumerate((('novel','Novel unique yield (%)'),('hits','Proxy hit rate (%)'),('geometry','Geometry distance'))):
            ax=axs[ii,jj]
            panel(ax,'abcdef'[ii*3+jj]+f'   {dc}')
            for a,desc in NAMES.items():
                tape=sorted((r for r in q if r['arm']==a and r['decoder']==dc),key=lambda r:r['step'])
                ax.plot([v['step'] for v in tape],[v[key] for v in tape],marker='o',ms=3,lw=1.3,color=COLORS[a])
                if ii==jj==0:
                    handles.append(Line2D([0],[0],color=COLORS[a],lw=1.4,marker='o',ms=3,label=desc))
            ax.set_xticks([0,500,1000,1500,2000])
            ax.set_xlabel('Optimizer updates')
            ax.set_ylabel(label)
    fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.52,.975),columnspacing=1.4)
    save(fig,'checkpoint_trajectory')


def label_v(v):
    return ['F',f'{v}25',f'{v}50',f'{v}75',v]


def family(name):
    if name=='F' or name.startswith('T'):
        return 'F'
    if name.startswith('M'):
        return 'M'
    if name.startswith('K'):
        return 'K'
    return 'F'


def tradeoffs():
    dev=read('metrics/development_means.json')
    con=read('metrics/formal_comparisons.json')
    times=read('metrics/trajectory.json')
    drift=read('metrics/parameter_drift.json')
    fig,axs=plt.subplots(2,3,figsize=(9.8,5.9))
    fig.subplots_adjust(left=.10,right=.97,top=.85,bottom=.12,hspace=.66,wspace=.49)
    endpoint=[('hits','Proxy hit rate (%)'),('geometry','Geometry distance'),('mae','Proxy MAE (eV/atom)')]
    for i,(key,label) in enumerate(endpoint):
        ax=axs[0,i]
        panel(ax,'abc'[i])
        for a,z in dev.items():
            ax.scatter(z['novel'],z[key],color=COLORS[family(a)],alpha=.32,s=11,zorder=2)
        for name,_ in CASES:
            cur=[dev[x] for x in label_v(name)]
            ax.plot([v['novel'] for v in cur],[v[key] for v in cur],color=COLORS[name],lw=1.15,marker='o',ms=3.5)
        f=dev['F']
        ax.scatter(f['novel'],f[key],color=COLORS['F'],s=28,marker='s',zorder=4)
        ax.set_xlabel('Novel unique yield (%)')
        ax.set_ylabel(label)
    ax=axs[1,0]
    panel(ax,'d')
    for name,_ in CASES:
        ax.plot([0,.25,.50,.75,1],[dev[k]['novel'] for k in label_v(name)],lw=1.35,marker='o',ms=3,color=COLORS[name])
    ax.set_xlabel('Global interpolation weight α')
    ax.set_ylabel('Novel unique yield (%)')
    ax=axs[1,1]
    panel(ax,'e')
    for arm in NAMES:
        cur=sorted((u for u in times if u['arm']==arm and u['decoder']=='C2'),key=lambda v:v['step'])
        xs=[0. if v['step']==0 else drift[f"101:{arm}:{v['step']}"]['sequence']['relative'] for v in cur]
        ax.plot(xs,[v['novel'] for v in cur],color=COLORS[arm],marker='o',lw=1.1,ms=3)
    ax.set_xlabel('Relative sequence-weight shift')
    ax.set_ylabel('Novel unique yield (%)')
    ax=axs[1,2]
    panel(ax,'f')
    names=('Frozen','MLE','K2','Early stop','Temperature')
    for i in range(5):
        q=con[f'A5-A{i}:C2']
        for off,k,co in [(-.13,'novel',COLORS['K']),(.13,'joint',COLORS['M'])]:
            z=q[k]
            c=z['delta']
            lo,hi=z['centered95']
            if lo<=c<=hi:
                ax.errorbar(c,i+off,xerr=[[c-lo],[hi-c]],fmt='o',ms=3,color=co,elinewidth=.95,capsize=2,
                            label=('Novel yield' if k=='novel' else 'Joint yield') if i==0 else None)
            else:
                ax.hlines(i+off,lo,hi,color=co,linewidth=.95)
                ax.plot(c,i+off,'o',ms=3,color=co)
    ax.axvline(0,color='#C4C9D0',lw=.8,zorder=1)
    ax.set_yticks(range(5),names)
    ax.invert_yaxis()
    ax.set_xlabel('WiSE-FT paired difference (pp)')
    ax.legend(loc='lower right',bbox_to_anchor=(1.,1.08),ncol=2,fontsize=6.3,
              handlelength=1.,columnspacing=.65,handletextpad=.3)
    legend=[Line2D([0],[0],color=COLORS['F'],marker='s',ls='',label='Frozen'),
            *[Line2D([0],[0],color=COLORS[k],marker='o',lw=1,label=n) for k,n in CASES],
            Line2D([0],[0],color='#A2A8AF',marker='o',ls='',label='Other development controls')]
    fig.legend(handles=legend,ncol=4,loc='upper center',bbox_to_anchor=(.51,.98),columnspacing=1.4)
    save(fig,'tradeoffs')


def checks():
    env=dict(os.environ)
    env['PYTHONPATH']=str(QA/'deps')+':'+env.get('PYTHONPATH','')
    with (H/'logs/figure_qa.log').open('w') as log:
        cmd=[sys.executable,str(QA/'validate_figure.py'),str(Path(__file__).resolve())]
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        for label in ('checkpoint_trajectory','tradeoffs'):
            target=H/'figures'/label
            pdf=str(target)+'.pdf'
            with Path(str(target)+'.text-audit.json').open('w') as f:
                subprocess.run([sys.executable,str(QA/'audit_pdf_text.py'),pdf,'--json'],env=env,stdout=f,stderr=log,check=True)
            subprocess.run([sys.executable,str(QA/'audit_figure_collisions.py'),pdf,
                '--json-out',str(target)+'.collision-audit.json','--overlay-pdf',str(target)+'.collision-overlay.pdf'],
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def figures():
    style()
    trajectory()
    tradeoffs()
    checks()
