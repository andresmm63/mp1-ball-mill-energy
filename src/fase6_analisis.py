"""Fase 6 — Análisis de respuesta al simulacro de revisión (MME).

A1  R1.1  Sensibilidad a cos φ.
A2  R1.3b Factores de eficiencia de Rowland (EF3, EF4) en el análisis de Bond.
A3  R1.5  Residuo de E respecto a P̄/R frente a la bomba activa (proxy de carga circulante).
A4  R1.6  Horas de baja carga: adyacentes a arranque/parada vs. a mitad de corrida.
A5  R2.4  Información libre de modelo de A sobre R (correlación, parcial, información mutua).
A6  R2.2  Evaluación con origen móvil (expanding window, 5 bloques de test).
A7  R2.1  Mejora mínima detectable (MDE) por la prueba DM con varianza HAC.
A8  R2.3  Corrección de Holm sobre los p-valores DM de la fase 2.
A9  R2.6  Importancia por permutación (T2 h=1 con A).
A10 R2.7  Sensibilidad a excluir los 30 registros resueltos por continuidad; MASE; n_eff.

Estilo funcional, semilla fija. Uso: python fase6_analisis.py <mp1_clean.csv> <outdir> [<fase2_resultados.csv>]
"""
import sys, json, math
import numpy as np, pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

import fase2_modelos as f2
import fase3_energia as f3

SEED = 42
WI, F80, D, J, PHI_C, MB, SS = 14.15, 18078.0, 3.35, 0.2386, 0.685, 49.14, 1.04
ETAS = (1.00, 0.92, 0.85)

# ------------------------------------------------------------------ física
def rowland_kw_per_t(ss):
    return 4.879 * D ** 0.3 * (3.2 - 3 * J) * PHI_C * (1 - 0.1 / 2 ** (9 - 10 * PHI_C)) + ss

def ef4(p80, wi=WI, f80=F80):
    fo = 4000 * math.sqrt(13 / wi); rr = f80 / p80
    return (rr + (wi - 7) * (f80 - fo) / fo) / rr

EF3 = (2.44 / D) ** 0.2

def bond_term(p80):
    return 10 * (1 / math.sqrt(p80) - 1 / math.sqrt(F80))

def wio(E, eta, p80, corrected):
    w = eta * E / bond_term(p80)
    return w / (EF3 * ef4(p80)) if corrected else w

def p80_where_wio_eq_wi(E, eta, corrected):
    grid = np.arange(50, 400, 0.5)
    vals = np.array([wio(E, eta, p, corrected) - WI for p in grid])
    i = np.argmin(np.abs(vals))
    return float(grid[i])

def a1_cosphi(v):
    rows = []
    for c in (0.85, 0.90, 0.95):
        k = c / f3.COS_PHI
        rows.append(dict(cos_phi=c, P_media_kW=v.P.mean() * k, E_mediana=v.E.median() * k,
                         ratio_Rowland_624=v.P.mean() * k / (rowland_kw_per_t(SS) * MB),
                         ratio_Rowland_573=v.P.mean() * k / (rowland_kw_per_t(0) * MB)))
    return pd.DataFrame(rows)

def a2_bond(E_med):
    rows = []
    for eta in ETAS:
        rows.append(dict(eta_d=eta, P80_WioEqWi_sin_EF=p80_where_wio_eq_wi(E_med, eta, False),
                         P80_WioEqWi_con_EF=p80_where_wio_eq_wi(E_med, eta, True),
                         **{f'Wio_corr_P80_{p}': wio(E_med, eta, p, True) for p in (75, 90, 103, 120, 150)}))
    ef = pd.DataFrame([dict(P80=p, EF4=ef4(p), EF3=EF3, EF3xEF4=EF3 * ef4(p)) for p in (75, 80, 90, 100, 120, 130, 150)])
    return pd.DataFrame(rows), ef

# ------------------------------------------------------------------ circuito y baja carga
def a3_pump(v):
    v = v.assign(resid=v.E - v.P.mean() / v.R, p2=(v.B2 > 20))
    v = v.assign(pump=np.where(v.p2, v.B2, v.B1))
    rows = []
    for name, g in v.groupby('p2'):
        z = (g.pump - g.pump.mean()) / g.pump.std()
        r, p = stats.spearmanr(z, g.resid)
        rE, pE = stats.spearmanr(g.pump, g.E)
        rR, pR = stats.spearmanr(g.pump, g.R)
        rows.append(dict(bomba='B2' if name else 'B1', horas=len(g), rho_residuoE=r, p_residuo=p,
                         rho_E=rE, p_E=pE, rho_R=rR, p_R=pR))
    # el p-valor no corrige autocorrelación; se reporta como descriptivo
    return pd.DataFrame(rows)

def a4_lowload(d, annual):
    off = d.state == 'Apagado'
    near = pd.Series(False, index=d.index)
    for k in range(-2, 3):
        near |= off.shift(k, fill_value=False)
    low = d.state == 'Baja carga'
    t = pd.DataFrame({
        'clase': ['adyacente a parada/arranque (±2 h)', 'a mitad de corrida'],
        'horas': [int((low & near).sum()), int((low & ~near).sum())],
        'MWh_periodo': [d.P[low & near].sum() / 1e3, d.P[low & ~near].sum() / 1e3]})
    t['MWh_anio'] = t.MWh_periodo * annual
    for k, f in f3.FE.items():
        t[f'tCO2_anio_{k}'] = t.MWh_anio * f
    # longitud de episodios de baja carga
    g = (low != low.shift()).cumsum()
    ep = low.groupby(g).agg(['first', 'size'])
    ep = ep[ep['first']]['size']
    return t, ep.describe()

# ------------------------------------------------------------------ información libre de modelo
def a5_info(d2):
    v = d2[d2.valid]
    out = {}
    out['n'] = int(len(v))
    out['pearson_A_R'], _ = stats.pearsonr(v.A, v.R)
    out['spearman_A_R'], _ = stats.spearmanr(v.A, v.R)
    out['R2_lineal_A'] = out['pearson_A_R'] ** 2
    # parcial dado R(t-1), solo con historia contigua
    run = f2.run_length(d2.valid)
    m = d2.valid & (run > 1)
    x = pd.DataFrame({'R': d2.R, 'A': d2.A, 'R1': d2.R.shift(1), 'A1': d2.A.shift(1)})[m].dropna()
    res = lambda y, X: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    X1 = np.column_stack([np.ones(len(x)), x.R1])
    out['n_parcial'] = int(len(x))
    out['parcial_A_R_dado_R1'], _ = stats.pearsonr(res(x.A.values, X1), res(x.R.values, X1))
    out['parcial_dA_dR'], _ = stats.pearsonr(x.A - x.A1, x.R - x.R1)
    # información mutua (k-NN, Kraskov) en nats; referencia: MI de R(t) con R(t-1)
    rng = SEED
    out['MI_A_R_nats'] = float(mutual_info_regression(v[['A']].values, v.R.values, random_state=rng)[0])
    out['MI_R1_R_nats'] = float(mutual_info_regression(x[['R1']].values, x.R.values, random_state=rng)[0])
    out['MI_A_resR_dado_R1_nats'] = float(mutual_info_regression(x[['A']].values, res(x.R.values, X1), random_state=rng)[0])
    # cota superior de R² implícita por MI gaussiana: 1 - exp(-2 MI)
    out['R2_cota_MI_A_R'] = 1 - math.exp(-2 * out['MI_A_R_nats'])
    out['R2_cota_MI_A_resR'] = 1 - math.exp(-2 * out['MI_A_resR_dado_R1_nats'])
    return out

# ------------------------------------------------------------------ evaluación temporal
def hac_var(dd, lag=24):
    n, dm = len(dd), dd - dd.mean()
    g = [np.dot(dm[k:], dm[:n - k]) / n for k in range(lag + 1)]
    return g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))

def mde(y, p_model, p_ref, alpha=.05, power=.8, lag=24):
    dd = (y - p_model) ** 2 - (y - p_ref) ** 2
    se = math.sqrt(hac_var(dd, lag) / len(dd))
    mse_ref = float(np.mean((y - p_ref) ** 2))
    mde_mse = (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se
    return dict(n=len(y), SE_dMSE=se, MSE_ref=mse_ref, MDE_MSE_pct=100 * mde_mse / mse_ref,
                MDE_RMSE_pct=100 * (1 - math.sqrt(max(1 - mde_mse / mse_ref, 0))))

def n_eff(e):
    r = np.corrcoef(e[:-1], e[1:])[0, 1]
    return r, len(e) * (1 - r) / (1 + r)

def mase(y, p, y_dev_series):
    scale = np.mean(np.abs(np.diff(y_dev_series)))
    return float(np.mean(np.abs(y - p)) / scale)

def quick_models():
    return {'Ridge': make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30))),
            'HistGB': HistGradientBoostingRegressor(random_state=SEED, learning_rate=0.03, max_depth=3,
                                                    min_samples_leaf=50, l2_regularization=1.0, max_iter=300)}

def a6_rolling(X, y, ref_fn, label, n_blocks=5, min_frac=.4):
    n = len(X); start = int(min_frac * n); edges = np.linspace(start, n, n_blocks + 1).astype(int)
    rows = []
    for b in range(n_blocks):
        i0, i1 = edges[b], edges[b + 1]
        Xd, yd, Xt, yt = X.iloc[:i0 - 24], y.iloc[:i0 - 24], X.iloc[i0:i1], y.iloc[i0:i1]
        ref = ref_fn(Xd, yd, Xt)
        rmse_ref = mean_squared_error(yt, ref) ** .5
        for name, est in quick_models().items():
            p = est.fit(Xd, yd).predict(Xt)
            dm, pv = f2.diebold_mariano(yt.values, p, ref)
            rows.append(dict(tarea=label, bloque=b + 1, inicio=str(Xt.index[0].date()), fin=str(Xt.index[-1].date()),
                             n_test=len(yt), modelo=name, RMSE_ref=rmse_ref, RMSE=mean_squared_error(yt, p) ** .5,
                             ratio=(mean_squared_error(yt, p) ** .5) / rmse_ref, DM=dm, p_DM=pv))
    return pd.DataFrame(rows)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj
    return out

def a8_holm(res):
    r = res[res.p_DM.notna()].copy()
    r['p_Holm'] = r.groupby('task').p_DM.transform(lambda s: holm(s.values))
    return r[['task', 'model', 'RMSE', 'p_DM', 'p_Holm']]

def a9_perm(X, y):
    cut = X.index[int(.8 * len(X))]
    Xd, yd, Xt, yt = X[X.index < cut], y[y.index < cut], X[X.index >= cut], y[y.index >= cut]
    est = quick_models()['Ridge'].fit(Xd, yd)
    pi = permutation_importance(est, Xt, yt, n_repeats=50, random_state=SEED, scoring='neg_root_mean_squared_error')
    t = pd.DataFrame({'variable': X.columns, 'imp_RMSE': pi.importances_mean, 'sd': pi.importances_std})
    t['grupo'] = np.where(t.variable.str.startswith(('A', 'dA')), 'amperaje',
                          np.where(t.variable.str.startswith('R'), 'rendimiento', 'otros'))
    return t.sort_values('imp_RMSE', ascending=False)

def eval_selected(d2, f, h, cols, ref_fn, ref_name, label):
    X, y = f2.task_frame(d2, f, h, cols)
    out, meta, params, preds, yt = f2.evaluate_task(label, X, y, ref_fn, ref_name)
    cut = X.index[int(.8 * len(X))]
    ydev = y[y.index < cut].values
    sel = out.loc[out.selected_by_cv, 'model'].iloc[0]
    rows = []
    for name in (ref_name, sel):
        e = yt.values - preds[name]
        r1, ne = n_eff(e)
        rows.append(dict(tarea=label, modelo=name, n_test=len(yt), RMSE=mean_squared_error(yt, preds[name]) ** .5,
                         MASE=mase(yt.values, preds[name], ydev), rho1_err=r1, n_eff=ne))
    m = mde(yt.values, preds[sel], preds[ref_name])
    return out, pd.DataFrame(rows), dict(tarea=label, modelo=sel, **m)

# ------------------------------------------------------------------ main
def main(path, outdir, fase2_csv='fase2_resultados.csv'):
    import os; os.makedirs(outdir, exist_ok=True)
    np.random.seed(SEED)
    d = f3.classify(f3.load(path))
    v = d[d.state == 'Productivo'].assign(E=lambda x: x.P / x.R)
    annual = 365 / 229
    summary = {}

    a1 = a1_cosphi(v); a1.round(4).to_csv(f'{outdir}/A1_cosphi.csv', index=False)
    a2, ef = a2_bond(v.E.median()); a2.round(3).to_csv(f'{outdir}/A2_bond_EF.csv', index=False)
    ef.round(4).to_csv(f'{outdir}/A2_EF_tabla.csv', index=False)
    a3 = a3_pump(v); a3.round(4).to_csv(f'{outdir}/A3_bomba.csv', index=False)
    a4, ep = a4_lowload(d, annual); a4.round(2).to_csv(f'{outdir}/A4_baja_carga.csv', index=False)
    summary['A4_episodios'] = ep.round(2).to_dict()

    d2 = f2.load(path); f = f2.features(d2); f['R_now'] = d2.R.where(d2.valid)
    summary['A5'] = {k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in a5_info(d2).items()}

    all_cols = [c for c in f.columns if c != 'R_now']
    t1_cols = [c for c in all_cols if not c.startswith('R_')]
    t2_cols = all_cols + ['R_now']
    X1, y1 = f2.task_frame(d2, f, 0, t1_cols)
    X2, y2 = f2.task_frame(d2, f, 1, t2_cols)
    a6 = pd.concat([a6_rolling(X1, y1, f2.mean_ref, 'T1 soft sensor'),
                    a6_rolling(X2, y2, f2.persist_h(1), 'T2 h=1 (con A)')])
    a6['p_Holm'] = a6.groupby('tarea').p_DM.transform(lambda s: holm(s.values))
    a6.round(4).to_csv(f'{outdir}/A6_origen_movil.csv', index=False)

    res = pd.read_csv(fase2_csv)
    a8_holm(res).round(4).to_csv(f'{outdir}/A8_holm.csv', index=False)

    a9 = a9_perm(X2, y2); a9.round(5).to_csv(f'{outdir}/A9_permutacion.csv', index=False)
    summary['A9_por_grupo'] = a9.groupby('grupo').imp_RMSE.sum().round(5).to_dict()

    # A7 + A10: evaluación completa (6 modelos) con todos los registros y sin los 30 empates
    tie = pd.read_csv(path, parse_dates=['ts']).set_index('ts')
    tie = tie[~tie.index.duplicated()].asfreq('h').parse_flag.eq('tie')
    rows_sel, rows_mde, rows_full = [], [], []
    for tag, dd in (('todos', d2), ('sin_empates', d2.assign(valid=d2.valid & ~tie.reindex(d2.index, fill_value=False)))):
        ff = f2.features(dd); ff['R_now'] = dd.R.where(dd.valid)
        for h, cols, ref, rn, lab in ((0, t1_cols, f2.mean_ref, 'Media (desarrollo)', 'T1 soft sensor'),
                                      (1, t2_cols, f2.persist_h(1), 'Persistencia R(t)', 'T2 h=1 (con A)')):
            out, sel, m = eval_selected(dd, ff, h, cols, ref, rn, lab)
            rows_full.append(out.assign(datos=tag)); rows_sel.append(sel.assign(datos=tag)); rows_mde.append({**m, 'datos': tag})
    pd.concat(rows_full).round(4).to_csv(f'{outdir}/A10_eval_completa.csv', index=False)
    pd.concat(rows_sel).round(4).to_csv(f'{outdir}/A10_MASE_neff.csv', index=False)
    pd.DataFrame(rows_mde).round(4).to_csv(f'{outdir}/A7_MDE.csv', index=False)
    summary['n_empates_en_validos'] = int((tie.reindex(d2.index, fill_value=False) & d2.valid).sum())

    json.dump(summary, open(f'{outdir}/resumen.json', 'w'), indent=1, default=str)
    for name in sorted(os.listdir(outdir)):
        if name.endswith('.csv'):
            print(f'\n== {name}'); print(pd.read_csv(f'{outdir}/{name}').to_string(index=False, max_rows=40))
    print(json.dumps(summary, indent=1, default=str))

if __name__ == '__main__':
    main(*sys.argv[1:])
