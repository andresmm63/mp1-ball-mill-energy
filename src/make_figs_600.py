"""Regenerate manuscript Figs 1, 2, 4, 5 and 6 as vector PDF (+ 600-dpi PNG) from the plant workbook.

Reuses the plotting functions of figures.py (fig1, fig2, fig4, fig5 -> manuscript Figs 1, 2, 4, 6)
and adds fig_four_mills (manuscript Fig 5).
The style helpers that figures.py expects (apply_figure_style, panel_letter, goodness_arrow,
render_check) are re-implemented here with plain matplotlib. Functional style, no classes.
Usage: python make_figs_600.py <data_dir with mp*_clean.csv> <A6_origen_movil.csv> <psd_mp1_2022.csv> <outdir>
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fase3_energia as f3
import figures as fg
import four_mills as fm
import psd_analysis as pa

DPI = 600


def apply_figure_style(sizes=(9, 8, 7)):
    t, l, k = sizes
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': l, 'axes.titlesize': t, 'axes.labelsize': l,
        'xtick.labelsize': k, 'ytick.labelsize': k, 'legend.fontsize': k,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': DPI, 'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03, 'figure.dpi': 100})


def panel_letter(ax, letter, dy=1.0):
    ax.text(-0.13, dy, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def goodness_arrow(ax, text, loc='lower right'):
    x, ha = (0.97, 'right') if 'right' in loc else (0.03, 'left')
    ax.text(x, 0.04, '↓ ' + text, transform=ax.transAxes, ha=ha, va='bottom', fontsize=7, color='#555555')


HELPERS = dict(apply_figure_style=apply_figure_style, panel_letter=panel_letter,
               goodness_arrow=goodness_arrow, render_check=lambda fig, **kw: {})


def save_both(fig, path):
    fig.savefig(f'{path}.pdf')
    fig.savefig(f'{path}.png', dpi=DPI)
    plt.close(fig)


def patched_save(h, fig, path, final_w=fg.FW):
    save_both(fig, path)
    return {}


def fig_four_mills(prods, path):
    """Manuscript Fig 5: current and A/R by throughput quintile, normalised, four mills."""
    apply_figure_style((9, 8, 7))
    sty = {'MP1': ('o', '#e8762d'), 'MP2': ('s', '#2b6cb0'), 'MP3': ('^', '#1a3d66'), 'MP4': ('D', '#7fa7d6')}
    fig, (a, b) = plt.subplots(1, 2, figsize=(fg.FW, 2.9), gridspec_kw=dict(wspace=0.34))
    lo, hi = [], []
    for m, v in prods.items():
        mk, c = sty[m]
        q = pd.qcut(v.R, 5)
        g = v.assign(e=v.A / v.R).groupby(q, observed=True).agg(R=('R', 'median'), A=('A', 'mean'), e=('e', 'median'))
        x = g.R / v.R.median()
        a.plot(x, g.A / v.A.mean(), marker=mk, color=c, ms=4.5, lw=1.2, label=m)
        b.plot(x, g.e / (v.A.mean() / v.R.median()), mk, color=c, ms=4.5, ls='none', label=m)
        lo.append(x.min()); hi.append(x.max())
    a.axhline(1, color='black', lw=1)
    a.set_ylim(0.85, 1.15); a.set_xlabel('Throughput / mill median'); a.set_ylabel('Motor current / mill mean')
    a.legend(ncol=2, loc='upper left', frameon=False, handlelength=1.6)
    a.set_title('Current stays within ±3 % in every mill', loc='left')
    xx = np.linspace(0.65, max(hi), 200)
    b.plot(xx, 1 / xx, color='black', lw=1.2, label='1/(R/R̃)')
    b.set_xlabel('Throughput / mill median'); b.set_ylabel('Specific-energy proxy (normalised)')
    b.legend(loc='upper right', frameon=False, handlelength=1.6)
    b.set_title('So specific energy follows 1/R in every mill', loc='left')
    panel_letter(a, 'a'); panel_letter(b, 'b')
    save_both(fig, path)


def main(ddir, ro_path, psd_path, outdir):
    fg.save = patched_save
    d = f3.classify(f3.load(f'{ddir}/mp1_clean.csv'))
    v = d[d.state == 'Productivo'].assign(E=lambda x: x.P / x.R)
    bands = f3.band_table(v)
    psd = pd.read_csv(psd_path, comment='#')
    surveys = pa.survey_table(psd)
    ro = pd.read_csv(ro_path)
    fg.fig1(HELPERS, d, v, f'{outdir}/Fig1')
    fg.fig2(HELPERS, v, bands, f'{outdir}/Fig2')
    fg.fig4(HELPERS, v, bands, surveys, f'{outdir}/Fig4')
    prods = {k.upper(): fm.productive(fm.load(f'{ddir}/{k}_clean.csv')) for k in ('mp1', 'mp2', 'mp3', 'mp4')}
    fig_four_mills(prods, f'{outdir}/Fig5')
    fg.fig5(HELPERS, v, ro, f'{outdir}/Fig6')
    print(surveys.to_string())


if __name__ == '__main__':
    main(*sys.argv[1:])
