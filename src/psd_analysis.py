"""Circuit surveys of MP1 (16 Aug and 22 Oct 2022): product size, circulating load, Bond efficiency,
and the Bond–Rowland power check with the ball charge measured on 17 Jan 2023.

Inputs: psd_mp1_2022.csv (cumulative % passing, transcribed from the plant survey files),
mp1_clean.csv (hourly historian data). Uses bond_dyna.py (W_test = 11.22 kWh/t; Rowland factors).
Functional style. Usage: python psd_analysis.py psd_mp1_2022.csv mp1_clean.csv <outdir>
"""
import sys, os, math
import numpy as np
import pandas as pd
import fase3_energia as f3
import bond_dyna as bd

ETAS = (1.00, 0.92, 0.85)
D, J, PHI = 3.35, 0.2386, 0.685
SS_90MM = 1.04                     # Rowland ball-size term for 90-mm top balls, D > 3.3 m
CHARGES = {'measured 17 Jan 2023': 44.253, 'recommended': 49.14}


def size_at(df, p):
    d = df.sort_values('size_um')
    s, y = d.size_um.values, d.passing_pct.values
    i = int(np.searchsorted(y, p))
    return float(np.exp(np.log(s[i - 1]) + (p - y[i - 1]) / (y[i] - y[i - 1]) * np.log(s[i] / s[i - 1])))


def circulating_ratio(g):
    """Underflow/overflow ratio C from cyclone feed f, overflow o and underflow u (least squares over sieves)."""
    g = g[g.sump < 99.5]
    a = (g.fines - g.sump).values
    b = (g.sump - g['return']).values
    return float((a * b).sum() / (b * b).sum())


def survey_table(psd):
    rows = []
    for c, s in psd.groupby('campaign'):
        wide = s.pivot(index='size_um', columns='stream', values='passing_pct').dropna(subset=['sump', 'fines', 'return'])
        fines = s[s.stream == 'fines']
        rows.append(dict(campaign=c, F80_um=size_at(s[s.stream == 'feed'], 80), P80_overflow_um=size_at(fines, 80),
                         P80_cyclone_feed_um=size_at(s[s.stream == 'sump'], 80),
                         passing_75um_overflow_pct=float(fines.loc[(fines.size_um - 75).abs() < 1, 'passing_pct'].iloc[0]),
                         circulating_ratio_C=circulating_ratio(wide)))
    return pd.DataFrame(rows)


def efficiency(e, eta, p80, f80):
    wi = bd.W_TEST * bd.EF3 * bd.ef4(p80, f80=f80) * bd.ef5(p80)
    wio = eta * e / (10 * (1 / math.sqrt(p80) - 1 / math.sqrt(f80)))
    return wio / wi, wi


def efficiency_table(surveys, e_values):
    rows = []
    for _, r in surveys.iterrows():
        for lab, e in e_values.items():
            for eta in ETAS:
                ratio, wi = efficiency(e, eta, r.P80_overflow_um, r.F80_um)
                rows.append(dict(campaign=r.campaign, energy=lab, E_kWh_t=e, eta_d=eta, Wi_corr=wi, Wio_over_Wi=ratio))
    return pd.DataFrame(rows)


def rowland_kw_per_t(ss):
    return 4.879 * D ** 0.3 * (3.2 - 3 * J) * PHI * (1 - 0.1 / 2 ** (9 - 10 * PHI)) + ss


def rowland_table(p_mean):
    rows = []
    for lab, m in CHARGES.items():
        lo, hi = rowland_kw_per_t(0) * m, rowland_kw_per_t(SS_90MM) * m
        rows.append(dict(charge=lab, Mb_t=m, pinion_kW_lo=lo, pinion_kW_hi=hi, shaft_kW_lo=0.92 * p_mean, shaft_kW_hi=0.95 * p_mean,
                         excess_lo=0.92 * p_mean / hi - 1, excess_hi=0.95 * p_mean / lo - 1))
    return pd.DataFrame(rows)


def main(psd_path, data_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    psd = pd.read_csv(psd_path, comment='#')
    d = f3.classify(f3.load(data_path))
    v = d[d.state == 'Productivo'].assign(E=lambda x: x.P / x.R)
    day = v.loc['2022-08-16']
    sv = survey_table(psd)
    ef = efficiency_table(sv, {'period median': v.E.median(), '16 Aug 2022 median': day.E.median()})
    rw = rowland_table(v.P.mean())
    for name, t in (('surveys', sv), ('bond_efficiency', ef), ('rowland_charge', rw)):
        t.round(4).to_csv(f'{outdir}/{name}.csv', index=False)
        print(f'== {name}\n', t.round(3).to_string(index=False))
    print('16 Aug 2022: productive hours', len(day), 'median E', round(day.E.median(), 2), 'mean R', round(day.R.mean(), 1))


if __name__ == '__main__':
    main(*sys.argv[1:])
