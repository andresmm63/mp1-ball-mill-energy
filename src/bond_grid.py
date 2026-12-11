"""Bond grid of Table S7 (second block): Rowland efficiency factors, plant-corrected Bond work index
W_i(P80) and operating work index W_io at the median specific energy, for three drive efficiencies.

Uses bond_dyna.py (W_test = 11.22 kWh/t, F80 = 18 078 µm). E_MED is the median productive specific
energy of MP1 (fase3_energia.py, resumen_energia.txt); pass another value as second argument.
Functional style. Usage: python bond_grid.py <out.csv> [E_median_kWh_t]
"""
import sys
import pandas as pd
import bond_dyna as bd

E_MED = 12.7909
P80S = (75, 90, 100, 120, 150, 200, 217, 272, 300, 460.46)
ETAS = (1.00, 0.92, 0.85)


def grid(e_med=E_MED, p80s=P80S, etas=ETAS):
    return pd.DataFrame([dict(P80_um=p, EF3=bd.EF3, EF4=bd.ef4(p), EF5=bd.ef5(p), Wi_corr=bd.wi_corr(p),
                              **{f'Wio_eta{e:.2f}': bd.wio(e_med, e, p) for e in etas},
                              **{f'Wio_over_Wi_eta{e:.2f}': bd.efficiency_ratio(e_med, e, p) for e in etas})
                         for p in p80s])


def main(out, e_med=E_MED):
    t = grid(float(e_med))
    t.round(4).to_csv(out, index=False)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
