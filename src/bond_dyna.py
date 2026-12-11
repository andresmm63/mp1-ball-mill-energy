"""Bond analysis of MP1 with the laboratory work index of Colorado-Arango et al. (2023, DYNA).

W_test = 11.22 kWh/t (IM-CIMEX laboratory Bond test) and F80 = 18 078.17 µm (DYNA Table 1, mill M1 = MP1).
The plant-corrected index is Wi(P80) = W_test · EF3 · EF4(P80) · EF5(P80) (Rowland efficiency factors).
Check: Wi(460.46 µm) = 14.15 kWh/t, the value DYNA reports for M1.
Functional style; no state.
"""
import math

W_TEST, F80, D = 11.22, 18078.17, 3.35
EF3 = (2.44 / D) ** 0.2


def ef4(p80, wi=W_TEST, f80=F80):
    fo = 4000 * math.sqrt(13 / wi)
    rr = f80 / p80
    return (rr + (wi - 7) * (f80 - fo) / fo) / rr


def ef5(p80):
    return (p80 + 10.3) / (1.145 * p80) if p80 < 75 else 1.0


def wi_corr(p80):
    return W_TEST * EF3 * ef4(p80) * ef5(p80)


def bond_term(p80, f80=F80):
    return 10 * (1 / math.sqrt(p80) - 1 / math.sqrt(f80))


def wio(e, eta, p80):
    return eta * e / bond_term(p80)


def efficiency_ratio(e, eta, p80):
    return wio(e, eta, p80) / wi_corr(p80)


def implied_p80(e_band, e_ref, eta, p80_cal):
    w = eta * e_ref / bond_term(p80_cal)
    return (eta * e_band / (10 * w) + 1 / math.sqrt(F80)) ** -2
