"""Load the plant-historian workbook 'Rendimiento y Amperaje Molinos Primarios 2022.xlsx' (sheets MP1–MP4).

Replaces the CSV parser (parse_mp1.py): the workbook stores clean floats, so no token
reconstruction is needed. Output schema matches the earlier mp1_clean.csv so that the
phase-2/3/6 scripts run unchanged: ts, R, A, B1, B2, parse_flag, interp.

interp flags records inside runs that the historian filled by linear interpolation:
a run of >= MIN_RUN consecutive hours whose second differences of R and of A are both
below TOL (exactly straight segments in both signals at once).
Functional style; no state. Usage: python data_xlsx.py <workbook.xlsx> <outdir>
"""
import sys, os
import numpy as np
import pandas as pd

TOL, MIN_RUN = 1e-4, 4   # workbook stores float32-like values: straight segments show |d2| ~ 1e-5
COLS = ['ts', 'R', 'A', 'B1', 'B2']


def read_sheet(path, sheet):
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    ts = pd.to_datetime(raw[0], format='%d-%m-%Y %H:%M:%S', errors='coerce')
    d = raw[ts.notna()].iloc[:, :5].copy()
    d.columns = COLS
    d['ts'] = ts[ts.notna()]
    return d.astype({c: float for c in COLS[1:]}).reset_index(drop=True)


def straight(x, tol=TOL):
    d2 = np.abs(np.diff(x, n=2))
    s = np.zeros(len(x), dtype=bool)
    s[1:-1] = d2 < tol           # point i is the middle of a straight triple
    return s


def run_flags(mask, min_run=MIN_RUN):
    g = (mask != np.roll(mask, 1)).cumsum()
    sizes = pd.Series(mask).groupby(g).transform('size').values
    core = mask & (sizes >= min_run - 2)
    out = core.copy()
    out[:-1] |= core[1:]          # include the end points of each straight run
    out[1:] |= core[:-1]
    return out


def interp_flags(d):
    m = straight(d.R.values) & straight(d.A.values)
    return run_flags(m) & d.A.gt(5).values   # ignore flat zeros of a stopped mill


def to_clean(d):
    return d.assign(parse_flag='ok', interp=interp_flags(d))


def main(path, outdir):
    os.makedirs(outdir, exist_ok=True)
    for sh in ('MP1', 'MP2', 'MP3', 'MP4'):
        c = to_clean(read_sheet(path, sh))
        c.to_csv(f'{outdir}/{sh.lower()}_clean.csv', index=False)
        print(sh, len(c), c.ts.min(), c.ts.max(), 'interp flagged:', int(c.interp.sum()))


if __name__ == '__main__':
    main(*sys.argv[1:])
