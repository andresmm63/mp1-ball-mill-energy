"""Power–throughput decoupling across the four primary mills (MP1–MP4).

Motor voltages of MP2–MP4 are not documented, so the test uses motor current A, which is
proportional to electrical power at constant voltage and power factor. For each mill:
productive hours = motor running (A > 0.7 × median running current), 40 t/h ≤ R ≤ P99.5 of R,
one slurry pump running (B1 or B2 > 20 A), not in an interpolated segment.
Reported: CV of A and R, Spearman ρ(A, R), spread of band-mean current across throughput
quintiles, and R² of the parameter-free hyperbola A/R = Ā/R (specific-energy proxy).
Functional style. Usage: python four_mills.py <dir with mpX_clean.csv> <outdir>
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats


def load(path):
    d = pd.read_csv(path, parse_dates=['ts']).set_index('ts')
    return d[~d.index.duplicated()]


def productive(d):
    run_ref = d.A[d.A > 20].median()
    r_hi = d.R[d.R > 40].quantile(0.995)
    m = (d.A > 0.7 * run_ref) & d.R.between(40, r_hi) & ((d.B1 > 20) | (d.B2 > 20)) & ~d.interp.astype(bool)
    return d[m]


def summary(name, v):
    q = pd.qcut(v.R, 5)
    band = v.groupby(q, observed=True).agg(R=('R', 'median'), A=('A', 'mean'))
    e = v.A / v.R
    pred = v.A.mean() / v.R
    r2 = 1 - ((e - pred) ** 2).sum() / ((e - e.mean()) ** 2).sum()
    rho, p = stats.spearmanr(v.A, v.R)
    return dict(mill=name, hours=len(v), R_mean=v.R.mean(), R_cv=v.R.std() / v.R.mean(), A_mean=v.A.mean(),
                A_cv=v.A.std() / v.A.mean(), rho_AR=rho, band_A_spread_pct=100 * (band.A.max() - band.A.min()) / v.A.mean(),
                R2_hyperbola=r2), band.assign(mill=name, A_rel=band.A / v.A.mean(), R_rel=band.R / v.R.median())


def main(indir, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows, bands, prods = [], [], {}
    for k in ('mp1', 'mp2', 'mp3', 'mp4'):
        v = productive(load(f'{indir}/{k}_clean.csv'))
        s, b = summary(k.upper(), v)
        rows.append(s); bands.append(b); prods[k.upper()] = v
    t = pd.DataFrame(rows)
    t.round(4).to_csv(f'{outdir}/four_mills_summary.csv', index=False)
    pd.concat(bands).round(4).to_csv(f'{outdir}/four_mills_bands.csv')
    print(t.round(3).to_string(index=False))
    return t, pd.concat(bands), prods


if __name__ == '__main__':
    main(*sys.argv[1:])
