"""Additional analyses (manuscript Sections 3.4, 3.5, 4.3, 4.4; Tables 6-7, S11-S12; Fig. S1).

(Comments in Spanish.) Análisis adicionales:

1. Ahorro por baja carga a producción equivalente (neto del tonelaje que hay que volver a moler).
2. Curva de partición de los hidrociclones de MP1 (campañas 16-ago y 22-oct-2022), modelo de Whiten con bypass.
3. Finos (−75 µm) devueltos al molino y energía por tonelada de finos nuevos.
4. Formulación reducida: caudal máximo compatible con un P80 máximo (Bond a W_io constante, potencia fija).

Entradas: mp1_clean.csv (data_xlsx.py), psd_mp1_2022.csv. Reutiliza fase3_energia.py y psd_analysis.py.
Estilo funcional; sin estado; semilla fija donde aplica.
Uso: python mejoras_revisor.py <codigo_dir> <mp1_clean.csv> <psd.csv> <outdir>
"""
import sys, os, math
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ANNUAL = 365 / 229.0
FE = (0.112, 0.391)


# ------------------------------------------------------------ 1. ahorro neto por baja carga
def near_stop_mask(d, k=2):
    off = (d.state == 'Apagado').values
    near = np.zeros(len(d), dtype=bool)
    for s in range(-k, k + 1):
        near |= np.roll(off, s)
    return near


def low_load_net(d, v, thresholds=(30, 35, 40, 45)):
    on = d.A > 150
    e_mean = v.P.mean() / v.R.mean()          # energía marginal de moler 1 t en régimen productivo (cociente de medias)
    e_med = v.E.median()
    near = near_stop_mask(d)
    rows = []
    for thr in thresholds:
        m = (on & (d.R < thr)).values
        for lab, mm in (('todas', m), ('a mitad de tramo', m & ~near), ('±2 h de parada', m & near)):
            sub = d[mm]
            gross = sub.P.sum() / 1e3
            tons = sub.R.clip(lower=0).sum()
            rows.append(dict(umbral_t_h=thr, subconjunto=lab, horas=int(mm.sum()), toneladas=tons,
                             bruto_MWh=gross, remolienda_MWh=tons * e_mean / 1e3, neto_MWh=gross - tons * e_mean / 1e3,
                             neto_MWh_Emediana=gross - tons * e_med / 1e3))
    t = pd.DataFrame(rows)
    t['neto_MWh_anio'] = t.neto_MWh * ANNUAL
    t['bruto_MWh_anio'] = t.bruto_MWh * ANNUAL
    t['tCO2_anio_lo'] = t.neto_MWh_anio * FE[0]
    t['tCO2_anio_hi'] = t.neto_MWh_anio * FE[1]
    return t, e_mean, e_med


# ------------------------------------------------------------ 2. partición del ciclón
def class_table(g):
    """g: tabla ancha (size_um ascendente) con % pasante de sump, fines, return. Devuelve fracciones por clase."""
    g = g.sort_values('size_um', ascending=False)
    sizes = g.size_um.values
    rows = []
    for i in range(len(sizes)):
        upper = sizes[i - 1] if i > 0 else None
        lower = sizes[i]
        if upper is None:
            continue
        rows.append(dict(lo=lower, hi=upper, x=math.sqrt(lower * upper),
                         **{s: (g[s].values[i - 1] - g[s].values[i]) / 100 for s in ('sump', 'fines', 'return')}))
    last = g.iloc[-1]
    rows.append(dict(lo=0, hi=last.size_um, x=last.size_um / 2, **{s: last[s] / 100 for s in ('sump', 'fines', 'return')}))
    return pd.DataFrame(rows)


def partition(ct, C):
    """Fracción de cada clase del alimento al ciclón que va a la descarga (underflow). Alimento reconstruido o + C·u."""
    u, o = ct['return'] * C, ct['fines']
    return ct.assign(E_obs=u / (u + o), feed_rec=(u + o) / (1 + C))


def whiten(x, rf, d50c, alpha):
    z = np.exp(alpha * x / d50c)
    ec = (z - 1) / (z + math.exp(alpha) - 2)
    return rf + (1 - rf) * ec


def fit_whiten(p):
    p = p[p.feed_rec > 0.005]
    w = np.sqrt(p.feed_rec.values)
    res = lambda th: w * (whiten(p.x.values, *th) - p.E_obs.values)
    sol = least_squares(res, x0=[0.3, 400, 2.0], bounds=([0, 50, 0.3], [0.9, 3000, 10]))
    rf, d50c, a = sol.x
    # d50 real: E(d50) = 0.5
    xs = np.logspace(1, 4, 4000)
    d50 = float(xs[np.argmin(np.abs(whiten(xs, rf, d50c, a) - 0.5))])
    rmse = float(np.sqrt(np.mean((whiten(p.x.values, *sol.x) - p.E_obs.values) ** 2)))
    return dict(Rf=rf, d50c_um=d50c, alpha=a, d50_um=d50, rmse=rmse, n=len(p))


# ------------------------------------------------------------ 3. finos devueltos y energía por t de finos nuevos
def passing_at(df, stream, size):
    s = df[df.stream == stream].sort_values('size_um')
    x, y = np.log(s.size_um.values), s.passing_pct.values
    if size < s.size_um.min():
        return np.nan
    return float(np.interp(math.log(size), x, y))


def fines_table(psd, C_by, e_values):
    rows = []
    for c, s in psd.groupby('campaign'):
        C = C_by[c]
        o75 = passing_at(s, 'fines', 75)
        u75 = passing_at(s, 'return', 75)
        f75 = passing_at(s, 'feed', 75)
        f_upper = f75 if not np.isnan(f75) else passing_at(s, 'feed', 150)   # cota superior si no hay tamiz de 75 µm
        rec = C * u75 / o75
        for lab, e in e_values.items():
            new = (o75 - f_upper) / 100
            rows.append(dict(campaign=c, C=C, overflow_pass75=o75, underflow_pass75=u75,
                             feed_pass75=f75, feed_pass75_usado=f_upper,
                             finos_devueltos_por_t_finos_producto=rec,
                             fraccion_finos_alim_ciclon_a_descarga=C * u75 / (C * u75 + o75),
                             energia=lab, E_kWh_t=e, finos_nuevos_t_por_t=new, E75_kWh_por_t_finos=e / new))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 4. caudal máximo según finura
def bond_term(p80, f80):
    return 1 / math.sqrt(p80) - 1 / math.sqrt(f80)


def qmax_table(P_mean, calibs, p80_max=(150, 200, 217, 250, 272, 300, 350)):
    """Q_max = P̄ / E(P80max), con E(P80) = E_cal · bond_term(P80)/bond_term(P80_cal) (W_io y η_d constantes)."""
    rows = []
    for lab, (e_cal, p80_cal, f80) in calibs.items():
        for pm in p80_max:
            e = e_cal * bond_term(pm, f80) / bond_term(p80_cal, f80)
            rows.append(dict(calibracion=lab, P80_max_um=pm, E_kWh_t=e, Q_max_t_h=P_mean / e))
    return pd.DataFrame(rows)


def main(code_dir, data_path, psd_path, outdir):
    sys.path.insert(0, code_dir)
    import fase3_energia as f3
    import psd_analysis as pa
    os.makedirs(outdir, exist_ok=True)
    d = f3.classify(f3.load(data_path))
    v = d[d.state == 'Productivo'].assign(E=lambda x: x.P / x.R)

    ll, e_mean, e_med = low_load_net(d, v)
    psd = pd.read_csv(psd_path, comment='#')
    sv = pa.survey_table(psd)
    C_by = dict(zip(sv.campaign, sv.circulating_ratio_C))

    parts, fits = [], []
    for c, s in psd.groupby('campaign'):
        wide = s.pivot(index='size_um', columns='stream', values='passing_pct').dropna(subset=['sump', 'fines', 'return']).reset_index()
        p = partition(class_table(wide), C_by[c]).assign(campaign=c)
        parts.append(p)
        fits.append(dict(campaign=c, C=C_by[c], **fit_whiten(p)))
    parts, fits = pd.concat(parts), pd.DataFrame(fits)

    day = v.loc['2022-08-16']
    fn = fines_table(psd, C_by, {'mediana periodo': v.E.median(), 'mediana 16-ago': day.E.median()})

    f80 = dict(zip(sv.campaign, sv.F80_um)); p80 = dict(zip(sv.campaign, sv.P80_overflow_um))
    P_mean = v.P.mean()
    calibs = {'16-ago (E del día, R = %.1f t/h)' % day.R.mean(): (day.E.median(), p80['2022-08-16'], f80['2022-08-16']),
              '16-ago (E = P̄/R̄ del día)': (day.P.mean() / day.R.mean(), p80['2022-08-16'], f80['2022-08-16'])}
    qm = qmax_table(P_mean, calibs)

    # Coherencia de las dos campañas con Bond a W_io constante: qué caudal habría hecho falta el 22-oct para P80 = 272 µm
    e_oct_pred = day.E.median() * bond_term(p80['2022-10-22'], f80['2022-10-22']) / bond_term(p80['2022-08-16'], f80['2022-08-16'])
    coh = pd.DataFrame([dict(P80_ago=p80['2022-08-16'], P80_oct=p80['2022-10-22'], F80_ago=f80['2022-08-16'], F80_oct=f80['2022-10-22'],
                             R_ago=day.R.mean(), E_ago=day.E.median(), E_oct_predicha=e_oct_pred,
                             R_oct_predicha_Pmedia=P_mean / e_oct_pred, R_oct_predicha_P750=750 / e_oct_pred,
                             Wio_oct_si_R60_P750_sobre_Wio_ago=(750 / 60) / e_oct_pred)])

    for name, t in (('ahorro_baja_carga_neto', ll), ('particion_clases', parts), ('particion_whiten', fits),
                    ('finos_devueltos_E75', fn), ('qmax_finura', qm), ('coherencia_campanas', coh)):
        t.round(4).to_csv(f'{outdir}/{name}.csv', index=False)
        with pd.option_context('display.width', 250, 'display.max_columns', 30):
            print(f'== {name}\n', t.round(3).to_string(index=False))
    print('E marginal (P̄/R̄) =', round(e_mean, 3), 'E mediana =', round(e_med, 3), 'P̄ =', round(P_mean, 1),
          '| 16-ago: horas', len(day), 'R medio', round(day.R.mean(), 2), 'P medio', round(day.P.mean(), 1))


if __name__ == '__main__':
    main(*sys.argv[1:])
