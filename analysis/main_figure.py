"""Main results figure: test macro F1 against the clause budget on all eight tasks, 150-epoch protocol, seeds 2 to 8 (fig_main.pdf, fig_main.png).

Called by image_tables.py with the image task results. Black only: models differ by marker, marker fill and line style.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                           # noqa: E402
import matplotlib.ticker as tk                            # noqa: E402
from matplotlib.gridspec import GridSpec                  # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402

import a10_tables as T                                    # noqa: E402

BUD = (50, 100, 200, 500, 1000, 2000)
TEXT = (('wos', 'WOS'), ('alerce', 'ALeRCE'), ('r52', 'R52'), ('sector', 'Sector'), ('rcv1', 'RCV1'), ('news20', '20NG'))
STY = (('co', 'CoTM', dict(color='black', marker='v', ls=':', mfc='black', lw=1.3)),
       ('ct', 'CoTM with GG feedback', dict(color='black', marker='o', ls='-', mfc='black', lw=1.8)),
       ('gg_tl', 'GG-TL', dict(color='black', marker='s', ls='--', mfc='white', lw=1.0)),
       ('grad', 'Gradient-trained clauses', dict(color='black', marker='D', ls='-.', mfc='white', lw=1.0)))


def draw(out, image, ximg):
    """image: ((task, title), ...), ximg(task, model, n): macro F1 of the seeds on an image task."""
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(6.5, 3.9))
    gs = GridSpec(3, 4, height_ratios=[0.12, 1, 1], hspace=0.62, wspace=0.3, figure=fig)
    lax = fig.add_subplot(gs[0, :])
    lax.axis('off')
    lax.legend([Line2D([], [], ms=4, **s) for _, _, s in STY], [n for _, n, _ in STY], loc='center', ncol=len(STY), frameon=False, fontsize=8,
               handlelength=2.4, columnspacing=0.9, handletextpad=0.5)
    for i, (ds, nm) in enumerate(TEXT + tuple(image)):
        ax = fig.add_subplot(gs[1 + i // 4, i % 4])
        for m, _, s in STY:
            v = [T.X(m, ds, n) if i < len(TEXT) else ximg(ds, m, n) for n in BUD]
            ax.errorbar(BUD, [x.mean() for x in v], yerr=[x.std(ddof=1) for x in v], ms={'gg_tl': 2.8, 'ct': 4}.get(m, 3.4), capsize=1.5, elinewidth=0.6, zorder={'gg_tl': 4, 'ct': 3}.get(m, 2), **s)
        ax.set_xscale('log')
        ax.set_xlim(38, 2600)
        ax.set_xticks(BUD, ['50', '', '200', '', '1k', '2k'])
        ax.xaxis.set_minor_formatter(tk.NullFormatter())
        ax.set_title(f'({chr(97 + i)}) {nm}', pad=3)
        if i >= 4:
            ax.set_xlabel('Clauses', labelpad=2)
        if i % 4 == 0:
            ax.set_ylabel('Macro F1 (%)', labelpad=2)
        ax.tick_params(width=0.6, length=2.5, pad=2)
        ax.tick_params(which='minor', length=0)
        ax.grid(alpha=0.3, lw=0.5)
    fig.savefig(os.path.join(out, 'fig_main.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, 'fig_main.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
