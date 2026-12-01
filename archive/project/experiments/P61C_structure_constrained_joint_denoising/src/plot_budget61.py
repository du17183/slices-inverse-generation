"""Single-panel plot of all realized P61-C online budget paths."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parents[1]
out = root / 'figures'
with (root / 'reports/P61C_experiment_summary.csv').open() as handle:
    rows = [r for r in csv.DictReader(handle) if r['design'] == 'online']

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': .7,
    'legend.frameon': False,
})
designs = {
    'A0': ('#292E33', 'o', '-', 'A0  Independent C2'),
    'A1': ('#89909C', 's', ':', 'A1  Original MDLM'),
    'A2': ('#537093', '^', '--', 'A2  Type mask'),
    'A3': ('#567D53', 'v', '--', 'A3  Declared-node mask'),
    'A4': ('#B9601E', 'D', '-', 'A4  Local repair'),
    'A5': ('#6841A0', 'P', '-', 'A5  Joint endpoints'),
}
fig, ax = plt.subplots(figsize=(7.2, 3.55))
fig.subplots_adjust(left=.12, right=.97, top=.86, bottom=.32)
ax.yaxis.grid(True, color='#DDE2E8', linewidth=.6)
ax.set_axisbelow(True)
ax.axvline(100, color='#C9CDD4', linewidth=.75, zorder=0)
handles = []
for arm, (color, marker, style, label) in designs.items():
    series = sorted((int(float(r['budget_fraction']) * 100), int(r['added_novel_accepted']))
                    for r in rows if r['arm'] == arm)
    x, y = zip(*series, strict=True)
    assert x == (25, 50, 75, 100) and list(y) == sorted(y)
    line, = ax.plot(x, y, label=label, color=color, ls=style, marker=marker,
                    lw=1.7 if arm in {'A0','A4','A5'} else 1.05, markersize=4.2)
    handles.append(line)
ax.set_xlim(20, 107)
ax.set_ylim(bottom=0)
ax.xaxis.set_ticks([25,50,75,100])
ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
ax.set_xlabel('Fraction of resource caps (%)')
ax.set_ylabel('New out-of-training unique structures')
ax.set_title('Online validation yield under matched caps', loc='left', fontsize=10.5, fontweight='bold', pad=8)
ax.legend(handles=handles, bbox_to_anchor=(.5,-.25), loc='upper center', ncols=2,
          columnspacing=1.8, handletextpad=.5, fontsize=7)
fig.canvas.draw()
fig.savefig(out / 'P61C_online_budget.pdf',facecolor='white')
fig.savefig(out / 'P61C_online_budget.svg',facecolor='white')
fig.savefig(out / 'P61C_online_budget.png',dpi=600,facecolor='white')
plt.close(fig)
