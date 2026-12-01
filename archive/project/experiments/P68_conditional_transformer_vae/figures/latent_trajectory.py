from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from audit_panel_alignment import require_matplotlib_panel_alignment

out = Path(__file__).resolve().parent
with (out.parent / 'latent_analysis' / 'validation_summary.csv').open() as fp:
    data = [row for row in csv.DictReader(fp) if row['arm'] == 'A3']
steps = [int(x['step']) for x in data]
assert steps == [0, 250, 500, 1000, 1500, 2000]
kl = [float(x['kl_mean']) for x in data]
active = [int(x['active_count']) for x in data]
assert min(kl) > 0

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': .75,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})
fig, axes = plt.subplots(ncols=2, figsize=(6.2992126, 2.3228346))
fig.subplots_adjust(left=.112, right=.97, bottom=.25, top=.84, wspace=.36)
for ax, key, y, label, bound in zip(
    axes, ('a','b'), (kl,active), ('KL (nat per sequence)','Active latent dimensions'), (.05,2), strict=True
):
    ax.set_label(key)
    ax.set_title(key, loc='left', fontweight='bold', fontsize=8)
    ax.set_xlim(-70,2090)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xlabel('Optimizer updates')
    ax.set_ylabel(label)
    ax.axhline(bound, color='#767A82', ls=(0,(3,3)), lw=.95, zorder=1)
    ax.plot(steps,y,'o-', color='#126E79', lw=1.4, ms=3.5, zorder=3)
axes[0].set_yscale('log')
axes[0].set_ylim(.005,1.7)
axes[1].set_ylim(-.7,24.5)
axes[1].set_yticks([0,5,10,15,20])
fig.canvas.draw()
require_matplotlib_panel_alignment(
    fig, json_out=out/'latent_trajectory.alignment.json',
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
)
stem=out/'latent_trajectory'
fig.savefig(stem.with_suffix('.pdf'))
fig.savefig(stem.with_suffix('.svg'))
fig.savefig(stem.with_suffix('.png'),dpi=600)
