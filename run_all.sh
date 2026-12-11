#!/usr/bin/env bash
# Run the full analysis pipeline.
#   ./run_all.sh                                  -> synthetic demo data (generated if missing)
#   ./run_all.sh <historian.xlsx> <outdir>        -> real plant workbook (available on request)
# Set MP1_N_ITER (default 25, as in the manuscript) to a small value for a quick smoke test.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
WB=${1:-data/synthetic/synthetic_historian.xlsx}
OUT=${2:-results/run_synthetic}
PSD=data/psd_mp1_2022.csv
[ -f "$WB" ] || $PY tools/make_synthetic.py "$WB"
mkdir -p "$OUT"/{clean,energy,models,review,surveys,four_mills,additional,figures}

echo "== 1/9 data curation";         $PY src/data_xlsx.py "$WB" "$OUT/clean"
echo "== 2/9 energy analysis";       $PY src/fase3_energia.py "$OUT/clean/mp1_clean.csv" "$OUT/energy"
echo "== 3/9 predictive models";     $PY src/fase2_modelos.py "$OUT/clean/mp1_clean.csv" "$OUT/models"
echo "== 4/9 sensitivity + ML checks"; $PY src/fase6_analisis.py "$OUT/clean/mp1_clean.csv" "$OUT/review" "$OUT/models/fase2_resultados.csv"
echo "== 5/9 circuit surveys, Bond"; $PY src/psd_analysis.py "$PSD" "$OUT/clean/mp1_clean.csv" "$OUT/surveys"
echo "== 6/9 four mills";            $PY src/four_mills.py "$OUT/clean" "$OUT/four_mills"
echo "== 7/9 net savings, cyclones"; $PY src/mejoras_revisor.py src "$OUT/clean/mp1_clean.csv" "$PSD" "$OUT/additional"
echo "== 8/9 Fig 3, Fig S1";         $PY src/figs_v6_2.py src "$OUT/clean/mp1_clean.csv" "$PSD" "$OUT/figures"
echo "== 9/9 Figs 1, 2, 4, 5, 6";    $PY src/make_figs_600.py "$OUT/clean" "$OUT/review/A6_origen_movil.csv" "$PSD" "$OUT/figures"
echo "== extra: Bond grid (Table S7)"; $PY src/bond_grid.py "$OUT/surveys/bond_grid_S7.csv" "$(grep -oP "E mediana \K[0-9.]+" "$OUT/energy/resumen_energia.txt")"
echo "done: $OUT"
