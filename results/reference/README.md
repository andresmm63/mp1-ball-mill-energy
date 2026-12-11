# Reference results (real plant data)

Aggregate tables produced by `src/mejoras_revisor.py` from the confidential plant data, as reported in the manuscript (Tables 6–7, S11, S12, Section 4.4). They contain no hourly records. Use them to check a run on the real workbook.

| File | Manuscript |
|---|---|
| `ahorro_baja_carga_neto.csv` | Table 6 (net low-load saving), Table S11, Fig. 3 |
| `particion_clases.csv` | Table S12, Fig. S1 |
| `particion_whiten.csv` | Table 7 (bypass R_f, d50c), Fig. S1 |
| `finos_devueltos_E75.csv` | Table 7 (fines returned to the mill), Section 4.4 |
| `qmax_finura.csv` | Section 4.4 (largest throughput for a P80 limit, Eq. 7) |
| `coherencia_campanas.csv` | Section 4.4 (consistency of the two surveys with Bond at constant W_io) |
| `tableS2_search_space.md` | Table S2 (hyperparameter search spaces of `src/fase2_modelos.py`) |

Column names are in Spanish (e.g. `umbral_t_h` = threshold, `neto_MWh_anio` = net MWh per year, `bruto` = gross, `remolienda` = regrinding energy, `todas` = all hours, `a mitad de tramo` = mid-run, `±2 h de parada` = within ±2 h of a stop or start).
