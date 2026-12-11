"""Figuras nuevas de v6.2: Fig. 3 (ahorros netos a producción equivalente) y Fig. S1 (partición de los ciclones).
Uso: python figs_v6_2.py <codigo_dir> <mp1_clean.csv> <psd.csv> <outdir>. Estilo funcional."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mejoras_revisor as mr


def fig3(ll, sav, annual, path):
    r40 = ll[ll.umbral_t_h == 40].set_index('subconjunto')
    allt = ll[ll.subconjunto == 'todas']
    mid, adj = r40.loc['a mitad de tramo', 'neto_MWh_anio'], r40.loc['±2 h de parada', 'neto_MWh_anio']
    tot, lo, hi = r40.loc['todas', 'neto_MWh_anio'], allt.neto_MWh_anio.min(), allt.neto_MWh_anio.max()
    plt.rcParams.update({'font.size': 8})
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.bar(0, mid, color='#e8762d', width=0.6, edgecolor='white', lw=0.6)
    ax.bar(0, adj, bottom=mid, color='#f4b98f', width=0.6, edgecolor='white', lw=0.6)
    ax.errorbar(0, tot, yerr=[[tot - lo], [hi - tot]], color='black', capsize=3, lw=1)
    for i in (1, 2):
        r = sav.iloc[i]
        ax.bar(i, r.MWh_anio, color='white', edgecolor='#2b6cb0', hatch='////', width=0.6, lw=1)
        ax.errorbar(i, r.MWh_anio, yerr=[[r.MWh_anio - r.IC95_lo * annual], [r.IC95_hi * annual - r.MWh_anio]], color='black', capsize=3, lw=1)
    ax.set_xticks(range(3), ['Low-load\noperation (net)', 'Gap to\nmedian E', 'Gap to\nP25 of E'])
    ax.set_ylabel('Saving potential at equal tonnage (MWh/yr)')
    ax.set_ylim(0, 450)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(handles=[Patch(color='#e8762d', label='Low load, mid-run'), Patch(color='#f4b98f', label='Low load, within ±2 h of a stop/start'),
                       Patch(facecolor='white', edgecolor='#2b6cb0', hatch='////', label='Upper bound: only if fineness stays in spec')],
              loc='upper left', frameon=False, handlelength=1.2, fontsize=7)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def figS1(parts, fits, path):
    plt.rcParams.update({'font.size': 8})
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    xs = np.logspace(1, 3.7, 300)
    cols = {'2022-08-16': '#2b6cb0', '2022-10-22': '#e8762d'}
    labs = {'2022-08-16': '16 Aug 2022', '2022-10-22': '22 Oct 2022'}
    for c, p in parts.groupby('campaign'):
        f = fits.set_index('campaign').loc[c]
        ax.scatter(p.x, p.E_obs, color=cols[c], s=18, zorder=3)
        ax.plot(xs, mr.whiten(xs, f.Rf, f.d50c_um, f.alpha), color=cols[c], lw=1.4,
                label=f'{labs[c]}: R$_f$ = {f.Rf:.2f}, d$_{{50c}}$ = {f.d50c_um:.0f} µm')
    ax.set_xscale('log'); ax.set_ylim(0, 1.02)
    ax.set_xlabel('Particle size (µm, geometric mean of sieve class)')
    ax.set_ylabel('Fraction of cyclone feed to underflow')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='upper left')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main(code_dir, data_path, psd_path, outdir):
    sys.path.insert(0, code_dir)
    import fase3_energia as f3
    import psd_analysis as pa
    os.makedirs(outdir, exist_ok=True)
    d = f3.classify(f3.load(data_path))
    v = d[d.state == 'Productivo'].assign(E=lambda x: x.P / x.R)
    annual = mr.ANNUAL
    ll, _, _ = mr.low_load_net(d, v)
    sav = f3.savings_table(d, v, annual)
    psd = pd.read_csv(psd_path, comment='#')
    sv = pa.survey_table(psd)
    C_by = dict(zip(sv.campaign, sv.circulating_ratio_C))
    parts, fits = [], []
    for c, s in psd.groupby('campaign'):
        wide = s.pivot(index='size_um', columns='stream', values='passing_pct').dropna(subset=['sump', 'fines', 'return']).reset_index()
        p = mr.partition(mr.class_table(wide), C_by[c]).assign(campaign=c)
        parts.append(p); fits.append(dict(campaign=c, **mr.fit_whiten(p)))
    fig3(ll, sav, annual, f'{outdir}/fig3_savings')
    figS1(pd.concat(parts), pd.DataFrame(fits), f'{outdir}/figS1_partition')
    print('ok')


if __name__ == '__main__':
    main(*sys.argv[1:])
