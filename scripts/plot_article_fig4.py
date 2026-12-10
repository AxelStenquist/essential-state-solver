"""Figure 4 panels; run from the project with scripts/wavefunction.py available.
No propagation is performed. Electron 2 is a schematic, not simulation data.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch, Ellipse
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from article_style import MM, WIDTH_MM, BLUE, RED, BLACK, GRAY, FONT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (ROOT / 'results/two_pulse/convergence/Ne401/results/two_pulse'
                / 'with_ionization/f_0.100000')
AU_EV = 27.211386245988


def save(fig, out, stem):
    # Deliberately omit bbox_inches='tight': preserve final physical dimensions.
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(out / f'{stem}.{suffix}', dpi=450)
    plt.close(fig)


def panel_label(fig, x, y, letter):
    fig.text(x, y, f'{letter})', weight='bold', fontsize=9, va='top')


def handles_spectra(labels):
    return [Line2D([], [], color=BLUE, lw=1.1, label=labels[0]),
            Line2D([], [], color=RED, lw=1.1, ls='--', label=labels[1])]


def plot_correlations(ax, data, meta):
    t = data['time_fs'] / 1000
    # Use the actual pulse parameters recorded in the simulation.
    tau1, tau2 = float(meta['tau1_fs']) / 1000, float(meta['tau2_fs']) / 1000
    center2 = float(meta['control_center_au']) * 0.024188843265857 / 1000
    ratio = float(meta['field_ratio'])
    for center, tau, height, color in [(0, tau1, 1, BLUE), (center2, tau2, ratio, '#e58a19')]:
        tt = np.linspace(center - 2*tau, center + 2*tau, 400)
        yy = height * np.exp(-np.log(4)*((tt-center)/tau)**2)
        ax.fill_between(tt, 0, yy, color=color, alpha=.14 if center == 0 else .60, linewidth=0, zorder=0)
        if center != 0:
            ax.plot(tt, yy, color=color, lw=.7, zorder=1)
    ax.fill_between(t, data['C_min'], data['GME_S'], color=GRAY, alpha=.45, linewidth=0)
    for suffix, color in [('E', BLUE), ('L', BLACK), ('I', RED)]:
        ax.plot(t, data['S_'+suffix], color=color, lw=1.05)
        ax.plot(t, data['C_'+suffix], color=color, lw=1.05, ls='--')
    idx = np.nanargmax(data['GME_S'])
    ax.axvline(t[idx], color='.4', lw=.7, ls=':')
    ax.set_xscale('symlog', linthresh=.3, linscale=1.5)
    ax.set_xlim(t.min(), t.max())
    ax.set_ylim(0, 1.055)
    ax.xaxis.set_major_locator(FixedLocator([0, .1, .2, .3, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FixedFormatter(['0','0.1','0.2','0.3','1','10','100']))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0,.25,.5,.75,1], ['0','0.25','0.5','0.75','1'])
    ax.set_xlabel('Time (ps)', labelpad=2)
    ax.set_ylabel('Correlation (bits)', labelpad=2)
    # Matplotlib fills legend columns first. This order gives colors across
    # row 1 and line/area meanings across row 2, as in the draft.
    handles = [Line2D([], [], color=BLUE, lw=1.2, label=r'$e|I\gamma$'),
               Line2D([], [], color='.35', lw=1.2, label=r'$S_{\mathrm{vN}}$'),
               Line2D([], [], color=BLACK, lw=1.2, label=r'$\gamma|eI$'),
               Line2D([], [], color='.35', lw=1.2, ls='--', label=r'$C$'),
               Line2D([], [], color=RED, lw=1.2, label=r'$I|e\gamma$'),
               Patch(facecolor=GRAY, alpha=.45, label=r'$S_{\mathrm{GME}}-C_{\min}$')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.015),
              ncol=3, frameon=False, handlelength=1.8, handletextpad=.45,
              columnspacing=1.1, borderaxespad=0, labelspacing=.3)
    return t[idx]


def spectra(state):
    # Continuum amplitudes already carry sqrt(quadrature weights).
    sa = np.abs(state['alpha'])**2 + np.sum(np.abs(state['gamma'])**2, axis=1)
    sb = np.abs(state['beta'])**2 + np.sum(np.abs(state['delta'])**2, axis=1)
    return np.array([sa, sb]) / (state['we'] * AU_EV)


def plot_electron1(ax, energy, s, ymax, before, ylabel=True, xlabel=True):
    if before:
        ax.plot(energy, s.sum(axis=0), color='.55', ls=':', lw=.85, zorder=1)
    ax.plot(energy, s[0], color=BLUE, lw=1.05, zorder=2)
    ax.plot(energy, s[1], color=RED, lw=1.05, ls='--', zorder=3)
    ax.set_xlim(-.25, .25)
    ax.set_ylim(0, ymax)
    ax.set_xticks([-.2, 0, .2], ['−0.2','0','0.2'])
    ax.set_yticks([0,1,2] if 2 <= ymax <= 3 else np.linspace(0,ymax,3))
    if ylabel:
        ax.set_ylabel(r'Yield (eV$^{-1}$)', labelpad=2)
    else:
        ax.tick_params(labelleft=False)
    if xlabel:
        ax.set_xlabel('Relative energy (eV)', labelpad=2)
    # Primed labels denote the electron branches conditioned on the ionic states.
    labels = (r"$|u'\rangle$",r"$|v'\rangle$") if before else (r'$|u\rangle$',r'$|v\rangle$')
    ax.legend(handles=handles_spectra(labels), loc='lower center',
              bbox_to_anchor=(.5,1.025), ncol=2, frameon=False,
              handlelength=1.45, handletextpad=.35, columnspacing=.7,
              borderaxespad=0)


def plot_electron2(ax, sigma):
    x = np.linspace(-max(20,5*sigma), 40.8+max(20,5*sigma), 2000)
    for mu, color, ls in [(0, BLUE, '-'), (40.8, RED, '--')]:
        y = np.exp(-.5*((x-mu)/sigma)**2)
        ax.plot(x, y, color=color, ls=ls, lw=1.1)
    ax.set_xlim(-15,55.8) if sigma <= 5 else ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0,1.08)
    ax.set_xticks([0,40.8], ['0','40.8'])
    ax.set_yticks([0,1])
    ax.set_xlabel('Relative energy (eV)', labelpad=2)
    ax.set_ylabel('Normalized yield', labelpad=2)
    ax.legend(handles=handles_spectra((r'$|A\rangle$',r'$|B\rangle$')),
              loc='lower center', bbox_to_anchor=(.5,1.02), ncol=2,
              frameon=False, handlelength=1.5, handletextpad=.35,
              columnspacing=.8, borderaxespad=0)


def arrow(fig, p1, p2, **kw):
    fig.add_artist(FancyArrowPatch(p1,p2,transform=fig.transFigure,
                                  arrowstyle='<->', mutation_scale=8,
                                  lw=.8, color=BLACK, **kw))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=ROOT/'results/article/fig4_panels')
    p.add_argument('--width-mm', type=float, default=WIDTH_MM)
    p.add_argument('--sigma-ev', type=float, default=4)
    p.add_argument('--electron2-only', action='store_true')
    args = p.parse_args()
    if not np.isfinite(args.sigma_ev) or args.sigma_ev <= 0 or args.sigma_ev > 5:
        p.error('Choose 0 < sigma <= 5 eV for effectively separated schematic peaks.')
    if not np.isfinite(args.width_mm) or args.width_mm < 75:
        p.error('Use a column width of at least 75 mm for this layout.')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    w = args.width_mm
    # Standalone electron-2 panel, intended to occupy half a column.
    fig = plt.figure(figsize=(w/2*MM, 29*MM))
    ax = fig.add_axes([.28,.29,.68,.55])
    plot_electron2(ax, args.sigma_ev)
    save(fig,out,'fig4_electron2')
    if args.electron2_only:
        return

    from wavefunction import load_wavefunction
    d = args.directory
    data = np.genfromtxt(d/'control_correlation_dynamics.csv', delimiter=',', names=True,
                         dtype=None, encoding='utf-8')
    meta = np.genfromtxt(d/'control_parameters.csv', delimiter=',', names=True)
    before = load_wavefunction(d/'helium_wavefunction_control_start')
    after = load_wavefunction(d/'helium_wavefunction_pulse_end')
    for key in ('eps','eps_l','we','wp'):
        np.testing.assert_array_equal(before[key],after[key])
    energy = before['eps'] * AU_EV
    sb, sa = spectra(before), spectra(after)
    ymax = 1.07 * max(sb.sum(axis=0).max(), sa.max())

    # Separate correlation panel, full column width.
    fig = plt.figure(figsize=(w*MM, 54*MM))
    ax = fig.add_axes([.15,.18,.82,.65])
    t_gme = plot_correlations(ax,data,meta)
    save(fig,out,'fig4_correlations')

    # Separate first-electron panels (for manual composition).
    for s, is_before, stem in [(sb,True,'before'),(sa,False,'after')]:
        fig = plt.figure(figsize=(w*.43*MM, 32*MM))
        ax = fig.add_axes([.27,.29,.69,.53])
        plot_electron1(ax,energy,s,ymax,is_before)
        save(fig,out,'fig4_electron1_'+stem)

    # Complete composition. Positions in mm vertically keep typography and
    # lower panels the same size while allowing a taller correlation plot.
    height = 139.0
    fig = plt.figure(figsize=(w*MM, height*MM))
    def y(mm):
        return mm / height

    ax = fig.add_axes([.15,y(92),.82,y(35)])
    plot_correlations(ax,data,meta)
    panel_label(fig,.018,y(137),'a')
    panel_label(fig,.018,y(83),'b')
    fig.add_artist(FancyBboxPatch((.035,y(46)),.94,y(32.5),
                   boxstyle='round,pad=0.005,rounding_size=0.018',
                   transform=fig.transFigure, fill=False, lw=.85, edgecolor=BLACK))
    fig.text(.51,y(77.1),'Electron 1',ha='center',va='top',fontsize=9,weight='medium')
    axl = fig.add_axes([.16,y(54.3),.32,y(15.1)])
    axr = fig.add_axes([.635,y(54.3),.32,y(15.1)])
    plot_electron1(axl,energy,sb,ymax,True,xlabel=False)
    plot_electron1(axr,energy,sa,ymax,False,ylabel=False,xlabel=False)
    fig.text(.555,y(61),'Control\npulse',ha='center',va='bottom',fontsize=6.5,linespacing=1)
    fig.add_artist(FancyArrowPatch((.495,y(57.5)),(.62,y(57.5)),transform=fig.transFigure,
                                  arrowstyle='-|>',mutation_scale=12,lw=1.1,color='#ad6384'))
    fig.text(.555,y(48),'Relative photoelectron energy (eV)',ha='center',va='center',fontsize=8)
    arrow(fig,(.29,y(45)),(.29,y(35)))
    arrow(fig,(.78,y(45)),(.78,y(35)))
    fig.text(.29,y(33.4),'Electron 2',ha='center',va='top',fontsize=9,weight='medium')
    fig.text(.77,y(33.4),'Photon number',ha='center',va='top',fontsize=9,weight='medium')
    ax2 = fig.add_axes([.15,y(10.115),.36,y(15.47)])
    plot_electron2(ax2,args.sigma_ev)
    arrow(fig,(.525,y(17.85)),(.615,y(17.85)))
    for x, n, c in [(.71,0,BLUE),(.88,1,RED)]:
        # Ellipse dimensions compensate for non-square figure aspect ratio.
        fig.add_artist(Ellipse((x,y(17.85)),.14,y(.14*w),transform=fig.transFigure,
                               fill=False,lw=2.2,edgecolor=c,alpha=.55))
        fig.text(x,y(17.85),rf'$|{n}\rangle$',ha='center',va='center',fontsize=12)
    save(fig,out,'fig4')
    print(f'Sampled t_GME (relative to first pulse center): {t_gme:.6g} ps')
    print(f'Figures saved in {out}; font: {FONT}; column width: {w:g} mm')
    print('Primed and unprimed electron labels denote ionic-state-conditioned spectra before and after the control pulse.')


if __name__ == '__main__':
    main()
