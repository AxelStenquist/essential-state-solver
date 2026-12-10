"""Shared publication styling for Figures 1--4 (sizes in final printed points)."""
from pathlib import Path
import os
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter

MM = 1 / 25.4
# Override for the journal's exact column width, without scaling the fonts.
WIDTH_MM = float(os.environ.get('ARTICLE_WIDTH_MM', '85'))
BLUE, RED, BLACK = '#2445b5', '#c52c3b', '#161616'
GRAY = '#9b9b9b'
PURPLE = '#81368f'

# Register Windows Arial directly in WSL, if available. Otherwise select
# a font that Matplotlib actually has, including its bundled DejaVu Sans.
for filename in ('arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'arialbi.ttf'):
    path = Path('/mnt/c/Windows/Fonts') / filename
    if path.is_file():
        font_manager.fontManager.addfont(str(path))
fonts = {f.name for f in font_manager.fontManager.ttflist if Path(f.fname).is_file()}
FONT = next((name for name in ('Arial', 'Liberation Sans', 'DejaVu Sans')
             if name in fonts), 'DejaVu Sans')

mpl.rcParams.update({
    'font.family': FONT, 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': .6, 'lines.linewidth': 1.05,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.minor.width': .45, 'ytick.minor.width': .45,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.labelpad': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    'savefig.bbox': None,
})

POPULATION_STYLES = [
    ('Pa', BLUE, '-', r'$P_{|a,\epsilon,0\rangle}$'),
    ('Pb', RED, '--', r'$P_{|b,\epsilon,0\rangle}$'),
    ('Pgamma', BLACK, '-.', r'$P_{|a,\epsilon,1_\ell\rangle}$'),
    ('Pdelta', '#777777', ':', r'$P_{|b,\epsilon,1_\ell\rangle}$'),
]
IONIZATION_LABEL = r'$1-P_{|g\rangle}$'
BIPARTITION_STYLES = [
    ('E', BLUE, '-', r'$e|I\gamma$'),
    ('I', RED, '--', r'$I|e\gamma$'),
    ('L', BLACK, '-.', r'$\gamma|eI$'),
]


def panel_label(fig, ax, letter):
    # Outside the plotting area, at the same left edge for each panel.
    box = ax.get_position()
    fig.text(.018, box.y1 + 1.0 / (fig.get_figheight() / MM),
             f'{letter})', weight='bold', fontsize=9, va='bottom')


def legend_above(ax, ncol=3, order=None):
    handles, labels = ax.get_legend_handles_labels()
    if order is not None:
        handles = [handles[i] for i in order]
        labels = [labels[i] for i in order]
    # Matplotlib fills columns first; reorder to read across rows.
    indices = [i for col in range(ncol) for i in range(col, len(handles), ncol)]
    return ax.legend([handles[i] for i in indices], [labels[i] for i in indices],
                     loc='lower center', bbox_to_anchor=(.5, 1.02),
                     ncol=ncol, frameon=False, handlelength=1.5,
                     handletextpad=.35, columnspacing=.7,
                     labelspacing=.3, borderaxespad=0)


def save(fig, out, stem):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(out / f'{stem}.{suffix}', dpi=450, bbox_inches=None)
    print(f'{stem}: font={FONT}; width={fig.get_figwidth()/MM:g} mm')
    import matplotlib.pyplot as plt
    plt.close(fig)
