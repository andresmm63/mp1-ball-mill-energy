"""Manuscript figures 1–5 from the corrected (workbook-based) MP1 data and phase outputs.

Plotting functions only; they are driven by make_figs_600.py, which supplies the style helpers
(apply_figure_style, panel_letter, goodness_arrow, render_check) as a dict `h` and maps
fig1, fig2, fig4, fig5 to manuscript Figs 1, 2, 4 and 6. fig3 here is superseded by
figs_v6_2.fig3 (manuscript Fig 3, net savings). The four-mill figure (manuscript Fig 5) is
make_figs_600.fig_four_mills. Functional style.
"""
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import fase3_energia as f3
import bond_dyna as bd

FW = 6.85
SC = {'Off': '#c7c7c7', 'Low load': '#e8762d', 'Productive': '#2b6cb0', 'Transient/anomalous': '#c9a227'}


def fig1(h, d, v, path):
    h['apply_figure_style'](sizes=(9, 8, 7))
    st = d.state.map(f3.EN)
    daily = pd.crosstab(d.index.floor('D'), st).reindex(columns=list(SC), fill_value=0)
    nh = v.P.resample('D').size()
    dpd = v.P.resample('D').mean().where(nh >= 6)
    roll = dpd.rolling(7, center=True, min_periods=4).mean()
    monthly = v.P.resample('MS').mean()
    mx = list(monthly.index) + [d.index.max().normalize() + pd.Timedelta(days=1)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FW, 4.6), sharex=True, gridspec_kw=dict(hspace=0.42))
    bottom = np.zeros(len(daily))
    for s, c in SC.items():
        a1.bar(daily.index, daily[s], bottom=bottom, width=1.0, color=c, label=s, linewidth=0)
        bottom += daily[s].values
    a1.set_ylabel('Hours per day'); a1.set_ylim(0, 24); a1.set_yticks([0, 6, 12, 18, 24])
    a1.legend(ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1, borderaxespad=0.2)
    a1.set_title('Production is interrupted by frequent stops and short low-load spells', loc='left', pad=16)
    a2.plot(dpd.index, dpd.values, 'o', ms=2.5, color='#2b6cb0', alpha=0.45, mec='none', label='Daily mean (productive hours)')
    a2.plot(roll.index, roll.values, color='#1a3d66', lw=1.4, label='7-day rolling mean')
    a2.stairs(monthly.values, mx, color='#e8762d', lw=1.4, label='Monthly mean', baseline=None)
    a2.set_ylabel('Mill power P (kW)'); a2.set_ylim(700, 850)
    a2.legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1.5, borderaxespad=0.2)
    a2.set_title('Mean productive power fell by about 50 kW from June onwards', loc='left', pad=16)
    a2.xaxis.set_major_locator(mdates.MonthLocator()); a2.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    a2.margins(x=0.01)
    h['panel_letter'](a1, 'a', dy=1.12); h['panel_letter'](a2, 'b', dy=1.12)
    return save(h, fig, path)


def fig2(h, v, bands, path):
    h['apply_figure_style'](sizes=(9, 8, 7))
    pbar = v.P.mean(); r2, _ = f3.hyperbola_fit(v)
    bP = v.groupby(pd.cut(v.R, [40, 50, 55, 60, 65, 70, 80]), observed=True).agg(R=('R', 'median'), P=('P', 'mean'))
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 2.9), gridspec_kw=dict(wspace=0.32))
    a.scatter(v.R, v.P, s=2, color='#2b6cb0', alpha=0.18, lw=0, rasterized=True)
    a.axhline(pbar, color='black', lw=1.2, label=f'Mean power P̄ = {pbar:.0f} kW')
    a.plot(bP.R, bP.P, 'o', color='#e8762d', ms=5, mec='white', mew=0.6, zorder=3, label='Band mean')
    a.set_xlabel('Throughput R (t/h)'); a.set_ylabel('Mill power P (kW)'); a.set_ylim(560, 960)
    a.legend(loc='lower left', frameon=False, handlelength=1.4); a.set_title('Power barely changes with throughput', loc='left')
    hi = np.ceil(v.E.max()) + 0.3
    b.axvspan(50, 60, color='#ececec', zorder=0, lw=0)
    b.text(55, hi - 0.2, 'Plant target', ha='center', va='top', fontsize=7, color='#555555')
    b.scatter(v.R, v.E, s=2, color='#2b6cb0', alpha=0.18, lw=0, rasterized=True)
    rr = np.linspace(40, 80, 200)
    b.plot(rr, pbar / rr, color='black', lw=1.2, label=f'E = P̄/R (R² = {r2:.2f})')
    b.errorbar(bands.R_mediana, bands.E_mediana, yerr=[bands.E_mediana - bands.IC95_lo, bands.IC95_hi - bands.E_mediana],
               fmt='o', color='#e8762d', ms=5, mec='white', mew=0.6, capsize=0, zorder=3, label='Band median (95 % CI)')
    b.set_xlabel('Throughput R (t/h)'); b.set_ylabel('Specific energy E (kWh/t)'); b.set_ylim(6.8, hi)
    b.legend(loc='lower left', frameon=False, handlelength=1.4); b.set_title('So specific energy follows E = P̄/R', loc='left')
    for ax in (a, b): ax.set_xlim(38, 82)
    h['panel_letter'](a, 'a'); h['panel_letter'](b, 'b')
    return save(h, fig, path)


def fig3(h, sav, low, annual, path):
    h['apply_figure_style'](sizes=(9, 8, 7))
    adj, mid = low.MWh_anio.values
    tot, lo, hi = sav.MWh_anio[0], sav.IC95_lo[0] * annual, sav.IC95_hi[0] * annual
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.bar(0, mid, color='#e8762d', width=0.6, edgecolor='white', lw=0.6)
    ax.bar(0, adj, bottom=mid, color='#f4b98f', width=0.6, edgecolor='white', lw=0.6)
    ax.errorbar(0, tot, yerr=[[tot - lo], [hi - tot]], color='black', capsize=3, lw=1)
    for i in (1, 2):
        r = sav.iloc[i]
        ax.bar(i, r.MWh_anio, color='white', edgecolor='#2b6cb0', hatch='////', width=0.6, lw=1)
        ax.errorbar(i, r.MWh_anio, yerr=[[r.MWh_anio - r.IC95_lo * annual], [r.IC95_hi * annual - r.MWh_anio]], color='black', capsize=3, lw=1)
    ax.set_xticks(range(3), ['Low-load\noperation', 'Gap to\nmedian E', 'Gap to\nP25 of E'])
    ax.set_ylabel('Saving potential (MWh/yr)'); ax.set_ylim(0, 450)
    ax.legend(handles=[Patch(color='#e8762d', label='Low load, mid-run'), Patch(color='#f4b98f', label='Low load, within ±2 h of a stop/start'),
                       Patch(facecolor='white', edgecolor='#2b6cb0', hatch='////', label='Upper bound: only if fineness stays in spec')],
              loc='upper left', frameon=False, handlelength=1.2, fontsize=7)
    ax.set_title('The fineness-independent lever is low-load running', loc='left', fontsize=8)
    return save(h, fig, path, final_w=3.5)


def fig4(h, v, bands, surveys, path):
    h['apply_figure_style'](sizes=(9, 8, 7))
    emed = v.E.median(); e_b = bands.E_mediana.values; rb = bands.R_mediana.values
    p80 = np.linspace(60, 500, 400)
    etas = [(1.00, '#1a3d66'), (0.92, '#2b6cb0'), (0.85, '#7fa7d6')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 3.0), gridspec_kw=dict(wspace=0.34))
    for e, c in etas:
        a.plot(p80, [bd.efficiency_ratio(emed, e, p) for p in p80], color=c, lw=1.6, label=rf'$\eta_d$ = {e:.2f}')
    for _, r in surveys.iterrows():
        a.axvline(r.P80_overflow_um, color='#e8762d', lw=1, ls='--')
    a.plot([], [], color='#e8762d', lw=1, ls='--', label='Measured product P₈₀')
    a.axhline(1, color='black', lw=1)
    a.set_xlabel('Product size P₈₀ (µm)'); a.set_ylabel('Operating / Bond work index')
    a.set_xlim(55, 505); a.set_ylim(0.6, 3.25); a.legend(loc='upper left', frameon=False, handlelength=1.6)
    a.set_title('MP1 uses 1.3–1.9 times the Bond energy', loc='left')
    h['goodness_arrow'](a, 'lower = better', loc='lower right')
    for cal, c in {100: '#7fa7d6', 200: '#2b6cb0', 300: '#1a3d66'}.items():
        b.plot(rb, [bd.implied_p80(x, emed, 0.92, cal) for x in e_b], 'o-', color=c, ms=4, lw=1.2, label=f'{cal} µm')
    b.set_xlabel('Throughput band, median R (t/h)'); b.set_ylabel('Implied product size P₈₀ (µm)')
    b.legend(loc='upper left', frameon=False, handlelength=1.6, title='Calibration at the median band', title_fontsize=7, alignment='left')
    b.set_ylim(0, 650); b.set_title('Higher throughput, coarser product', loc='left'); b.margins(x=0.06)
    h['panel_letter'](a, 'a'); h['panel_letter'](b, 'b')
    return save(h, fig, path)


def fig5(h, v, ro, path):
    h['apply_figure_style'](sizes=(9, 8, 7))
    r_ar = np.corrcoef(v.A, v.R)[0, 1]
    mk = {'Ridge': 'o', 'HistGB': 's'}; cl = {'T1 soft sensor': '#2b6cb0', 'T2 h=1 (con A)': '#e8762d'}
    lab = {'T1 soft sensor': 'Soft sensor (T1)', 'T2 h=1 (con A)': '1-h forecast (T2)'}; mlab = {'Ridge': 'ridge', 'HistGB': 'gradient boosting'}
    off = {('T1 soft sensor', 'Ridge'): -0.21, ('T1 soft sensor', 'HistGB'): -0.07, ('T2 h=1 (con A)', 'Ridge'): 0.07, ('T2 h=1 (con A)', 'HistGB'): 0.21}
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 2.9), gridspec_kw=dict(wspace=0.34))
    a.scatter(v.A, v.R, s=2, color='#2b6cb0', alpha=0.2, lw=0, rasterized=True)
    a.set_xlabel('Motor current A (A)'); a.set_ylabel('Throughput R (t/h)'); a.set_ylim(31, 82)
    a.text(0.03, 0.03, f'r = {r_ar:.2f}  (R² = {r_ar ** 2:.3f})', transform=a.transAxes, ha='left', va='bottom', fontsize=8)
    a.set_title('Current barely tracks throughput', loc='left'); a.margins(x=0.04)
    b.axhline(1, color='black', lw=1)
    for (t, m), g in ro.groupby(['tarea', 'modelo']):
        xs = g.bloque.values + off[(t, m)]; sig = g.p_Holm.values < 0.05
        b.plot(xs[~sig], g.ratio.values[~sig], mk[m], color=cl[t], ms=5, ls='none', label=f'{lab[t]}, {mlab[m]}')
        b.plot(xs[sig], g.ratio.values[sig], mk[m], mfc='white', mec=cl[t], mew=1.3, ms=5, ls='none')
    hs, ls_ = b.get_legend_handles_labels()
    hs.append(Line2D([], [], marker='o', ls='none', mfc='white', mec='grey', mew=1.3, ms=5)); ls_.append('Open: significant after Holm')
    blk = ro.drop_duplicates('bloque')[['bloque', 'inicio']]
    b.set_xticks(blk.bloque, [f"{pd.Timestamp(s).day} {pd.Timestamp(s).strftime('%b')}" for s in blk.inicio])
    b.set_xlabel('Start of test block (2022)'); b.set_ylabel('RMSE ratio to reference')
    b.set_ylim(0.45, max(2.55, ro.ratio.max() + 0.9)); b.legend(hs, ls_, loc='upper right', frameon=False, handlelength=1, fontsize=7)
    b.set_title('No model beats the reference in any block', loc='left')
    h['goodness_arrow'](b, 'lower = better', loc='lower left')
    h['panel_letter'](a, 'a'); h['panel_letter'](b, 'b')
    return save(h, fig, path)


def save(h, fig, path, final_w=FW):
    fig.savefig(path)
    found = h['render_check'](fig, final_width_in=final_w, min_pt=7)
    plt.close(fig)
    return {k: v for k, v in found.items() if v}
