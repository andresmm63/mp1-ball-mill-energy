"""Recompute only the rolling-origin table (A6) of fase6_analisis.py. Usage: python ro_only.py <mp1_clean.csv> <out.csv>"""
import sys
import fase6_analisis as f6
import fase2_modelos as f2


def main(path, out):
    d2 = f2.load(path); f = f2.features(d2); f['R_now'] = d2.R.where(d2.valid)
    all_cols = [c for c in f.columns if c != 'R_now']
    t1 = [c for c in all_cols if not c.startswith('R_')]
    X1, y1 = f2.task_frame(d2, f, 0, t1)
    X2, y2 = f2.task_frame(d2, f, 1, all_cols + ['R_now'])
    a6 = f6.pd.concat([f6.a6_rolling(X1, y1, f2.mean_ref, 'T1 soft sensor'),
                       f6.a6_rolling(X2, y2, f2.persist_h(1), 'T2 h=1 (con A)')])
    a6['p_Holm'] = a6.groupby('tarea').p_DM.transform(lambda s: f6.holm(s.values))
    a6.round(4).to_csv(out, index=False)
    print(a6.round(3).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
