"""Fase 2 — Reanálisis predictivo (camino A).

Tareas
  T1 soft sensor : R(t) a partir de A(t), su historia, estado de bombas y tiempo; sin rezagos de R.
  T2 pronóstico  : R(t+h), h ∈ {1,3,6}, con rezagos de R; ablación con/sin variables de amperaje.

Protocolo
  * Datos válidos: R∈[40,80], A>175, alguna bomba activa, sin tramos interpolados.
  * Variables construidas solo con historia contigua válida (sin cruzar paradas).
  * Desarrollo = primer 80 % cronológico; prueba = último 20 % (se evalúa una sola vez).
  * Selección de hiperparámetros: TimeSeriesSplit(5, gap=24 h) dentro de desarrollo.
  * Métricas en prueba con IC95 por bootstrap de bloques (24 h); test Diebold–Mariano
    (pérdida cuadrática, varianza HAC) frente a la referencia de cada tarea.
Estilo funcional, semilla fija.
Uso: python fase2_modelos.py <mp1_clean.csv> <outdir>
"""
import os
import sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
N_ITER = int(os.environ.get('MP1_N_ITER', 25))   # 25 in the manuscript; lower only for smoke tests
LAGS = (1, 2, 3, 6)

# ---------------------------------------------------------------- datos y variables
def load(path):
    d = pd.read_csv(path, parse_dates=['ts']).dropna(subset=['R']).set_index('ts').asfreq('h')
    d['valid'] = (d.R.between(40, 80) & (d.A > 175)
                  & (d.B1.between(35, 55) | d.B2.between(45, 75))
                  & ~d.interp.fillna(True).astype(bool)).fillna(False)
    return d

def run_length(valid):
    """Horas consecutivas válidas hasta t (incluida): proxy de tiempo desde arranque."""
    g = (~valid).cumsum()
    return valid.groupby(g).cumsum().where(valid, 0)

def features(d):
    v, run = d.valid, run_length(d.valid)
    ok = lambda k: run.shift(0) > k            # historia contigua de k horas disponible
    f = pd.DataFrame(index=d.index)
    f['A'] = d.A
    for k in LAGS:
        f[f'A_lag{k}'] = d.A.shift(k).where(ok(k))
        f[f'R_lag{k}'] = d.R.shift(k).where(ok(k))
    for w in (3, 6):
        f[f'A_mean{w}'] = d.A.rolling(w).mean().where(ok(w - 1))
        f[f'A_std{w}'] = d.A.rolling(w).std().where(ok(w - 1))
        f[f'R_mean{w}'] = d.R.shift(1).rolling(w).mean().where(ok(w))
    f['dA'] = d.A.diff().where(ok(1))
    f['pump2_on'] = (d.B2 > 20).astype(float)
    f['pump_amp'] = np.where(d.B2 > 20, d.B2, d.B1)
    f['run_h'] = np.log1p(run)
    f['hour_sin'], f['hour_cos'] = np.sin(2 * np.pi * d.index.hour / 24), np.cos(2 * np.pi * d.index.hour / 24)
    return f

A_COLS = lambda cols: [c for c in cols if c.startswith(('A', 'dA'))]
R_COLS = lambda cols: [c for c in cols if c.startswith('R_')]

def task_frame(d, f, h, cols):
    y = d.R.shift(-h).where(d.valid.shift(-h, fill_value=False) & (run_length(d.valid).shift(-h) > h) if h else d.valid)
    X = f[cols]
    m = d.valid & y.notna() & X.notna().all(axis=1)
    return X[m], y[m]

# ---------------------------------------------------------------- modelos
def model_space():
    return {
        'Ridge': (make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': np.logspace(-3, 3, 30)}),
        'kNN': (make_pipeline(StandardScaler(), KNeighborsRegressor()),
                {'kneighborsregressor__n_neighbors': [5, 10, 20, 50, 100], 'kneighborsregressor__weights': ['uniform', 'distance']}),
        'RandomForest': (RandomForestRegressor(random_state=SEED, n_jobs=-1),
                         {'n_estimators': [200, 400], 'max_depth': [3, 5, 8, 12, None], 'min_samples_leaf': [5, 10, 20, 50],
                          'max_features': [0.3, 0.6, 1.0]}),
        'ExtraTrees': (ExtraTreesRegressor(random_state=SEED, n_jobs=-1),
                       {'n_estimators': [200, 400], 'max_depth': [3, 5, 8, 12, None], 'min_samples_leaf': [5, 10, 20, 50],
                        'max_features': [0.3, 0.6, 1.0]}),
        'HistGB': (HistGradientBoostingRegressor(random_state=SEED),
                   {'learning_rate': [0.01, 0.03, 0.1], 'max_depth': [2, 3, 5, None], 'max_leaf_nodes': [7, 15, 31],
                    'min_samples_leaf': [10, 20, 50, 100], 'l2_regularization': [0, 0.1, 1, 10], 'max_iter': [100, 300, 600]}),
        'MLP': (make_pipeline(StandardScaler(), MLPRegressor(random_state=SEED, max_iter=2000, early_stopping=True)),
                {'mlpregressor__hidden_layer_sizes': [(16,), (32,), (32, 16)], 'mlpregressor__alpha': np.logspace(-4, 1, 12),
                 'mlpregressor__learning_rate_init': [1e-3, 3e-3]}),
    }

def tune(name, est, grid, X, y):
    cv = TimeSeriesSplit(n_splits=5, gap=24)
    s = RandomizedSearchCV(est, grid, n_iter=N_ITER, cv=cv, scoring='neg_mean_squared_error',
                           random_state=SEED, n_jobs=-1, error_score=np.nan)
    s.fit(X, y)
    return s.best_estimator_, -s.best_score_, s.best_params_

# ---------------------------------------------------------------- evaluación
def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** .5,
                MAPE=100 * np.mean(np.abs((y - p) / y)), R2=r2_score(y, p))

def block_bootstrap_ci(y, p, fn, block=24, B=1000, rng=np.random.default_rng(SEED)):
    n = len(y); nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]
    vals = np.array([fn(y[i], p[i]) for i in idx])
    return np.percentile(vals, [2.5, 97.5])

def diebold_mariano(y, p_model, p_ref, lag=24):
    d = (y - p_model) ** 2 - (y - p_ref) ** 2
    n, dm = len(d), d - d.mean()
    gamma = [np.dot(dm[k:], dm[:n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(var / n)
    return stat, 2 * stats.norm.sf(abs(stat))

def evaluate_task(label, X, y, ref_pred_fn, ref_name):
    cut = X.index[int(.8 * len(X))]
    Xd, yd, Xt, yt = X[X.index < cut], y[y.index < cut], X[X.index >= cut], y[y.index >= cut]
    ref = ref_pred_fn(Xd, yd, Xt)
    rows = [dict(task=label, model=ref_name, cv_mse=np.nan, **metrics(yt.values, ref), DM=np.nan, p_DM=np.nan,
                 RMSE_CI=tuple(block_bootstrap_ci(yt.values, ref, lambda a, b: mean_squared_error(a, b) ** .5)))]
    preds = {ref_name: ref}
    params = {}
    for name, (est, grid) in model_space().items():
        best, cv_mse, bp = tune(name, est, grid, Xd, yd)
        p = best.predict(Xt)
        dm, pv = diebold_mariano(yt.values, p, ref)
        rows.append(dict(task=label, model=name, cv_mse=cv_mse, **metrics(yt.values, p), DM=dm, p_DM=pv,
                         RMSE_CI=tuple(block_bootstrap_ci(yt.values, p, lambda a, b: mean_squared_error(a, b) ** .5))))
        preds[name], params[name] = p, bp
    out = pd.DataFrame(rows)
    sel = out.loc[out.cv_mse.idxmin(), 'model']          # selección por CV, no por test
    out['selected_by_cv'] = out.model == sel
    return out, dict(n_dev=len(Xd), n_test=len(Xt), cut=str(cut)), params, preds, yt

mean_ref = lambda Xd, yd, Xt: np.full(len(Xt), yd.mean())
persist_ref = lambda Xd, yd, Xt: Xt['R_lag1'].values if 'R_lag1' in Xt else None

def persist_h(h):
    # para horizonte h el último R observado es R(t) = columna 'R_now'
    return lambda Xd, yd, Xt: Xt['R_now'].values

# ---------------------------------------------------------------- main
def main(path, outdir):
    d = load(path)
    f = features(d)
    f['R_now'] = d.R.where(d.valid)
    all_cols = [c for c in f.columns if c != 'R_now']
    t1_cols = [c for c in all_cols if not c.startswith('R_')]
    results, meta = [], {}
    # T1: soft sensor (R(t) | A, historia de A, bombas, tiempo)
    X, y = task_frame(d, f, 0, t1_cols)
    r, m, p, _, _ = evaluate_task('T1 soft sensor', X, y, mean_ref, 'Media (desarrollo)')
    results.append(r); meta['T1'] = dict(**m, params=p)
    # T2: pronóstico a h horas, con y sin amperaje
    for h in (1, 3, 6):
        for tag, cols in (('con A', all_cols + ['R_now']), ('sin A', [c for c in all_cols + ['R_now'] if c not in A_COLS(all_cols)])):
            X, y = task_frame(d, f, h, cols)
            r, m, p, _, _ = evaluate_task(f'T2 h={h} ({tag})', X, y, persist_h(h), 'Persistencia R(t)')
            results.append(r); meta[f'T2 h={h} {tag}'] = dict(**m, params=p)
    res = pd.concat(results, ignore_index=True)
    res['RMSE_lo'] = res.RMSE_CI.map(lambda c: c[0]); res['RMSE_hi'] = res.RMSE_CI.map(lambda c: c[1])
    res = res.drop(columns='RMSE_CI')
    res.round(4).to_csv(f'{outdir}/fase2_resultados.csv', index=False)
    pd.Series({k: str(v) for k, v in meta.items()}).to_csv(f'{outdir}/fase2_meta.csv')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(res.round(3).to_string(index=False))
    for k, v in meta.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != 'params'})

if __name__ == '__main__':
    main(*sys.argv[1:])
