"""Generate a small SYNTHETIC plant-historian workbook with the same layout as the confidential one.

The values are random draws chosen only so that every script of the pipeline runs end to end
(operating states, duty/standby pumps, interpolated segments, a survey day on 2022-08-16).
They are NOT plant data and reproduce none of the manuscript's numbers.

Layout (as read by src/data_xlsx.py): one sheet per mill (MP1..MP4), no header, five columns:
  0 timestamp 'dd-mm-YYYY HH:MM:SS' | 1 R throughput (t/h) | 2 A main-motor current (A)
  3 B1 pump-1 current (A) | 4 B2 pump-2 current (A)
Functional style, fixed seed. Usage: python tools/make_synthetic.py <out.xlsx> [hours]
"""
import sys
import numpy as np
import pandas as pd

SEED = 42
START = '2022-01-01 01:18'
STATES = ('off', 'low', 'prod', 'trans')
# Markov transition matrix between hourly states (rows: from, cols: to)
P = np.array([[0.90, 0.04, 0.04, 0.02],
              [0.10, 0.55, 0.30, 0.05],
              [0.010, 0.012, 0.965, 0.013],
              [0.10, 0.10, 0.60, 0.20]])
MILLS = {'MP1': (61.0, 211.0), 'MP2': (58.0, 205.0), 'MP3': (63.0, 215.0), 'MP4': (60.0, 208.0)}


def state_chain(n, rng, survey_day):
    s = np.empty(n, dtype=int); s[0] = 2
    for i in range(1, n):
        s[i] = rng.choice(4, p=P[s[i - 1]])
    return np.where(survey_day, 2, s)


def ar1(n, rng, phi=0.8, sd=1.0):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n); x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def pumps(n, rng, on):
    duty2 = (np.arange(n) // (24 * 14)) % 2 == 1          # pumps swap duty every two weeks
    b1 = np.where(on & ~duty2, rng.uniform(38, 52, n), rng.uniform(0, 1, n))
    b2 = np.where(on & duty2, rng.uniform(50, 70, n), rng.uniform(0, 1, n))
    return b1, b2


def interpolate_runs(r, a, rng, n_runs=6, length=6):
    r, a = r.copy(), a.copy()
    for i0 in rng.integers(100, len(r) - 100, n_runs):
        i1 = i0 + length
        r[i0:i1 + 1] = np.linspace(r[i0], r[i1], length + 1)
        a[i0:i1 + 1] = np.linspace(a[i0], a[i1], length + 1)
    return r, a


def mill_frame(ts, r_mean, a_mean, rng):
    n = len(ts)
    st = state_chain(n, rng, ts.normalize() == pd.Timestamp('2022-08-16'))
    drift = np.where(ts >= pd.Timestamp('2022-06-01'), -6.0, 0.0)  # lower charge level, second half
    r_prod = np.clip(r_mean + 7 * ar1(n, rng), 41, 79)
    a_prod = a_mean + drift + 3 * ar1(n, rng, 0.6) + 0.02 * (r_prod - r_mean)
    r = np.select([st == 0, st == 1, st == 2], [0.0, rng.uniform(5, 38, n), r_prod], rng.uniform(40, 80, n))
    a = np.select([st == 0, st == 1, st == 2], [rng.uniform(0, 2, n), a_mean - 8 + rng.normal(0, 3, n), a_prod],
                  rng.uniform(155, 174, n))
    r, a = interpolate_runs(r, a, rng)
    b1, b2 = pumps(n, rng, st != 0)
    return pd.DataFrame({0: ts.strftime('%d-%m-%Y %H:%M:%S'), 1: r, 2: a, 3: b1, 4: b2})


def main(out, hours=None):
    rng = np.random.default_rng(SEED)
    end = pd.Timestamp('2022-08-18 02:18')
    ts = pd.date_range(START, end, freq='h') if hours is None else pd.date_range(START, periods=int(hours), freq='h')
    with pd.ExcelWriter(out) as w:
        for name, (rm, am) in MILLS.items():
            head = pd.DataFrame({0: ['Fecha'], 1: ['R'], 2: ['A'], 3: ['B1'], 4: ['B2']})  # header row, dropped by the reader
            pd.concat([head, mill_frame(ts, rm, am, rng)]).to_excel(w, sheet_name=name, header=False, index=False)
    print('synthetic workbook:', out, len(ts), 'hours x 4 mills')


if __name__ == '__main__':
    main(*sys.argv[1:])
