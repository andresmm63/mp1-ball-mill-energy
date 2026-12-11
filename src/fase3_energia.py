"""Fase 3 — Análisis energético del molino MP1 (enfoque de desempeño energético).

Salidas (en outdir):
  tabla_estados.csv, tabla_E_bandas.csv, tabla_E_mensual.csv, tabla_ahorros.csv, resumen_energia.txt
  fig1_estados.(png|pdf), fig2_E_vs_R.(png|pdf), fig3_dist_E.(png|pdf), fig4_ahorros.(png|pdf)

Supuestos (declarados en el artículo):
  P_el = √3 · 2.4 kV · I · cos φ, con cos φ = 0.9 (placa del motor, tesis Tabla 4.1).
  Factores de emisión UPME SIN 2022 (Res. 000705/2024): 0.112 (inventario) y 0.391 (mitigación) tCO2eq/MWh.
Estilo funcional; semilla fija.
"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
V_KV, COS_PHI = 2.4, 0.9
FE = {'inventario': 0.112, 'mitigacion': 0.391}
STATES = ['Apagado', 'Baja carga', 'Productivo', 'Transitorio/anómalo']
COLORS = {'Apagado': '#c2c2c2', 'Baja carga': '#f47230', 'Productivo': '#257de0', 'Transitorio/anómalo': '#f2a600'}
EN = {'Apagado': 'Off', 'Baja carga': 'Low load', 'Productivo': 'Productive', 'Transitorio/anómalo': 'Transient/anomalous'}
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'

# ------------------------------------------------------------------ datos
def power_kw(a):
    return np.sqrt(3) * V_KV * a * COS_PHI

def load(path):
    d = pd.read_csv(path, parse_dates=['ts']).set_index('ts')
    d = d[~d.index.duplicated()].asfreq('h')
    return d.assign(P=power_kw(d.A.clip(lower=0)), interp=d.interp.fillna(False).astype(bool))

def classify(d):
    on = d.A > 150
    prod = (d.R.between(40, 80) & (d.A > 175) & (d.B1.between(35, 55) | d.B2.between(45, 75)) & ~d.interp)
    low = on & (d.R < 40)
    state = np.select([~on | d.A.isna(), low, prod], STATES[:3], default=STATES[3])
    return d.assign(state=pd.Categorical(state, categories=STATES))

# ------------------------------------------------------------------ estadística
def block_indices(n, block, rng):
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block, 1), size=nb)
    return (starts[:, None] + np.arange(block)).ravel()[:n]

def block_bootstrap(fn, arrays, block=24, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = np.array([fn(*[a[idx] for a in arrays]) for idx in (block_indices(n, block, rng) for _ in range(B))])
    return np.percentile(vals, [2.5, 97.5])

def gap_saving_mwh(E, R, q):
    ref = np.quantile(E, q)
    return float(np.sum((E - np.minimum(E, ref)) * R) / 1e3)

# ------------------------------------------------------------------ tablas
def state_table(d):
    g = d.groupby('state', observed=False)
    t = pd.DataFrame({'horas': g.size(), 'energia_MWh': g.P.sum() / 1e3, 'R_medio_t_h': g.R.mean(), 'A_medio': g.A.mean()})
    t['pct_energia_motor'] = 100 * t.energia_MWh / t.energia_MWh.drop('Apagado').sum()
    t.loc['Apagado', 'pct_energia_motor'] = np.nan
    return t

def band_table(v):
    bands = pd.cut(v.R, [40, 50, 55, 60, 65, 70, 80])
    rows = []
    for b, grp in v.groupby(bands, observed=True):
        lo, hi = block_bootstrap(lambda e: np.median(e), [grp.E.values], block=6, B=1000)
        rows.append(dict(banda_R=str(b), horas=len(grp), R_mediana=grp.R.median(), E_mediana=grp.E.median(), IC95_lo=lo, IC95_hi=hi,
                         P_media_kW=grp.P.mean()))
    return pd.DataFrame(rows)

def monthly_table(v):
    g = v.groupby(v.index.to_period('M'))
    return pd.DataFrame({'horas_validas': g.size(), 'R_medio': g.R.mean(), 'P_media_kW': g.P.mean(),
                         'E_mediana': g.E.median(), 'E_cociente_medias': g.P.mean() / g.R.mean()})

def savings_table(d, v, annual_factor):
    E, R = v.E.values, v.R.values
    low = d[d.state == 'Baja carga']
    on = d.A > 150
    # incertidumbre de definición: sensibilidad al umbral de rendimiento (30–45 t/h)
    sens = [d.P[on & (d.R < thr)].sum() / 1e3 for thr in (30, 35, 40, 45)]
    lo_low = (min(sens), max(sens))
    E_motor = d.P[d.A > 150].sum() / 1e3
    rows = [dict(palanca='Eliminar operación a baja carga (motor encendido, R<40 t/h)',
                 MWh_periodo=low.P.sum() / 1e3, IC95_lo=lo_low[0], IC95_hi=lo_low[1], condicionado_finura=False,
                 nota_intervalo='rango por umbral R<30..45 t/h')]
    for lbl, q in (('mediana', .5), ('P25', .25)):
        ci = block_bootstrap(lambda e, r: gap_saving_mwh(e, r, q), [E, R])
        rows.append(dict(palanca=f'Cerrar brecha de E a la {lbl} de horas productivas',
                         MWh_periodo=gap_saving_mwh(E, R, q), IC95_lo=ci[0], IC95_hi=ci[1], condicionado_finura=True,
                 nota_intervalo='IC95 bootstrap de bloques 24 h'))
    t = pd.DataFrame(rows)
    t['pct_energia_motor'] = 100 * t.MWh_periodo / E_motor
    t['MWh_anio'] = t.MWh_periodo * annual_factor
    for k, f in FE.items():
        t[f'tCO2_anio_{k}'] = t.MWh_anio * f
    return t

def hyperbola_fit(v):
    """E = P/R; si P≈const, E ≈ P̄/R. R² de esa predicción sin parámetros libres adicionales."""
    pred = v.P.mean() / v.R
    ss = ((v.E - pred) ** 2).sum(); st = ((v.E - v.E.mean()) ** 2).sum()
    return 1 - ss / st, v.P.mean()

# ------------------------------------------------------------------ figuras
def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#c2c2c2')
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    return ax

def save(fig, outdir, name):
    for ext in ('png', 'pdf'):
        fig.savefig(f'{outdir}/{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

def fig_states(d, outdir):
    day = d.groupby([d.index.date, 'state'], observed=False).size().unstack(fill_value=0)[STATES]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = pd.to_datetime(day.index); bottom = np.zeros(len(day))
    for s in STATES:
        ax.bar(x, day[s], bottom=bottom, width=0.85, color=COLORS[s], label=EN[s], edgecolor='white', linewidth=0.4)
        bottom += day[s].values
    style(ax); ax.set_ylabel('Hours per day', color=INK2, fontsize=9); ax.set_ylim(0, 24)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 1.18), labelcolor=INK)
    save(fig, outdir, 'fig1_estados')

def fig_E_vs_R(v, bands, outdir):
    r2, Pm = hyperbola_fit(v)
    fig, (axp, ax) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={'width_ratios': [1, 1.25]})
    axp.scatter(v.R, v.P, s=6, color='#257de0', alpha=0.25, linewidths=0)
    axp.errorbar(bands.R_mediana, bands.P_media_kW, fmt='o', ms=8, color='#f47230', mec='white', mew=2)
    axp.axhline(Pm, color=INK, lw=2); axp.text(79, Pm + 12, f'P̄ = {Pm:.0f} kW', ha='right', fontsize=8, color=INK)
    style(axp); axp.set_ylim(600, 950)
    axp.set_xlabel('Throughput R (t/h)', color=INK2, fontsize=9); axp.set_ylabel('Electrical power P (kW)', color=INK2, fontsize=9)
    axp.set_title('(a)', loc='left', fontsize=10, color=INK); ax.set_title('(b)', loc='left', fontsize=10, color=INK)
    ax.scatter(v.R, v.E, s=6, color='#257de0', alpha=0.25, linewidths=0, label='Productive hours')
    rr = np.linspace(40, 80, 200)
    ax.plot(rr, Pm / rr, color=INK, lw=2, label=f'E = P̄/R  (P̄ = {Pm:.0f} kW, R² = {r2:.2f})')
    ax.errorbar(bands.R_mediana, bands.E_mediana, yerr=[bands.E_mediana - bands.IC95_lo, bands.IC95_hi - bands.E_mediana],
                fmt='o', ms=8, color='#f47230', mec='white', mew=2, ecolor='#f47230', lw=2, label='Band median (95 % CI)')
    ax.axvspan(50, 60, color='#efefef', zorder=0); ax.text(55, 18.6, 'Plant target\nrange', ha='center', fontsize=8, color=INK2)
    style(ax); ax.set_xlabel('Throughput R (t/h)', color=INK2, fontsize=9); ax.set_ylabel('Specific energy E (kWh/t)', color=INK2, fontsize=9)
    ax.set_ylim(9, 20); ax.legend(frameon=False, fontsize=8, loc='lower left', labelcolor=INK)
    save(fig, outdir, 'fig2_E_vs_R')
    return r2, Pm

def fig_dist(v, outdir):
    q = v.E.quantile([.1, .25, .5, .75, .9])
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.hist(v.E, bins=np.arange(9, 20.01, 0.25), color='#257de0', edgecolor='white', linewidth=0.6)
    top = ax.get_ylim()[1]
    for k, lab, ha, yf in ((.25, 'P25', 'right', 0.97), (.5, 'Median', 'left', 1.06), (.75, 'P75', 'left', 0.97)):
        ax.axvline(q[k], color=INK, lw=1.2, ls='--' if k != .5 else '-')
        ax.text(q[k] + (0.08 if ha == 'left' else -0.08), top * yf, f'{lab} {q[k]:.2f}', fontsize=8, color=INK, va='top', ha=ha)
    ax.set_ylim(0, top * 1.1)
    style(ax); ax.set_xlabel('Specific energy E (kWh/t)', color=INK2, fontsize=9); ax.set_ylabel('Hours', color=INK2, fontsize=9)
    save(fig, outdir, 'fig3_dist_E')

def fig_savings(s, outdir):
    labels = ['Low-load\noperation', 'Gap to\nmedian E*', 'Gap to\nP25 of E*']
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    y = s.MWh_anio.values; f = s.MWh_anio / s.MWh_periodo
    lo, hi = s.IC95_lo * f, s.IC95_hi * f
    ax.bar(labels, y, width=0.55, color=['#f47230', '#257de0', '#257de0'], edgecolor='white', linewidth=2)
    ax.errorbar(labels, y, yerr=[y - lo, hi - y], fmt='none', ecolor=INK, lw=1.2, capsize=4)
    for i, (val, pct) in enumerate(zip(y, s.pct_energia_motor)):
        ax.text(i, hi.iloc[i] + 12, f'{val:.0f} MWh/yr\n({pct:.1f} %)', ha='center', fontsize=8, color=INK)
    style(ax); ax.set_ylabel('Saving potential (MWh/yr)', color=INK2, fontsize=9); ax.set_ylim(0, hi.max() * 1.35)
    ax.text(0, -0.25, '* conditioned on keeping product fineness within specification', transform=ax.transAxes, fontsize=7.5, color=INK2)
    save(fig, outdir, 'fig4_ahorros')

# ------------------------------------------------------------------ main
def main(path, outdir):
    d = classify(load(path))
    days = (d.index.max() - d.index.min()).total_seconds() / 86400
    annual = 365 / days
    v = d[d.state == 'Productivo'].assign(E=lambda x: x.P / x.R)
    st, bands, mon = state_table(d), band_table(v), monthly_table(v)
    sav = savings_table(d, v, annual)
    restarts = int(((d.state == 'Productivo') & (d.state.shift(1) != 'Productivo')).sum())
    r2, Pm = fig_E_vs_R(v, bands, outdir)
    fig_states(d, outdir); fig_dist(v, outdir); fig_savings(sav, outdir)
    for name, t in (('tabla_estados', st), ('tabla_E_bandas', bands), ('tabla_E_mensual', mon), ('tabla_ahorros', sav)):
        t.round(3).to_csv(f'{outdir}/{name}.csv')
    lines = [f'Periodo: {d.index.min()} a {d.index.max()} ({days:.1f} días; factor anual {annual:.3f})',
             f'Horas productivas: {len(v)}; reinicios de tramos productivos: {restarts}',
             f'E mediana {v.E.median():.2f} kWh/t; cociente de medias {v.P.mean()/v.R.mean():.2f}; P10–P90 {v.E.quantile(.1):.2f}–{v.E.quantile(.9):.2f}',
             f'CV P = {v.P.std()/v.P.mean():.3f}; CV R = {v.R.std()/v.R.mean():.3f}; corr(E,R) = {v.E.corr(v.R):.3f}',
             f'Hipérbola E = P̄/R con P̄ = {Pm:.1f} kW: R² = {r2:.3f}',
             f'A medio productivo = {v.A.mean():.1f} A ({100*v.A.mean()/187:.0f} % de I_n = 187 A)',
             f'Horas productivas con A > I_n: {100*(v.A>187).mean():.1f} %']
    open(f'{outdir}/resumen_energia.txt', 'w').write('\n'.join(lines))
    with pd.option_context('display.width', 220, 'display.max_columns', 20):
        print('\n'.join(lines)); print(st.round(2)); print(bands.round(2)); print(mon.round(2)); print(sav.round(2).T)

if __name__ == '__main__':
    main(*sys.argv[1:])
