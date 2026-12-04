"""
21-aging-exposure-and-pooled-test.py

Purpose
-------
Complements the aging analysis of stage 11: aging exposure per institution and one pooled aging test.

A  Exposure against the processability window: per institution, the equivalent aging time at the 23 degC reference
   (Arrhenius index, Ea = 65 kJ/mol and the least temperature-sensitive value of the grid, Ea = 20 kJ/mol) and the plain
   calendar time since dispatch, each for the first and the last specimen and, for the last specimen, plus the
   upper bound of 16 d unlogged pre-dispatch aging (7 d manufacture to arrival at IVW + at most 9 d at IVW; same
   constant as stage 11). Compared with the 12-week (84 d) room-temperature processability window of the resin.
   For the institutions whose logger record ended early (ECN, KIT, UOB, WMG) the equivalent times are lower bounds.
B  One pooled aging test: work per volume z-scored within cell (institution x material x specimen size x closing
   distance) against the aging index centred within institution, pooled over JKU, RISE, TUM and UTW (same set
   as stage 11). Pearson r, two-sided t-test p, 95 % Fisher-z interval,
   for Ea = 65 kJ/mol, and the range over the whole Ea grid 20-200 kJ/mol. The same test with plain calendar time
   (Ea = 0). The within-institution Spearman correlation of the index with the test sequence is reported alongside.

Input:
    results/05_specimens_with_work.csv, results/07_specimens_aging.csv, results/07_specimens_aging_ea_sweep.csv
Output:
    results/21_aging_exposure_by_institution.csv
    results/21_aging_pooled_within_institution.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _log import log
from _tables import write_table

try:
    from _paths import RESULTS_DIR
except ImportError:  # fallback: results/ next to this script
    RESULTS_DIR = Path(__file__).resolve().parent / "results"

warnings.filterwarnings("ignore")

SHELF_LIFE_DAYS = 84.0
PRE_DISPATCH_AGING_DAYS = 16.0
TESTABLE = ["JKU", "RISE", "TUM", "UTW"]
CELL = ["institution", "material_grade", "sample_size", "tool_closing_distance_mm"]
KEY = ["institution", "material_grade", "test_id"]


def load():
    s = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv", dtype={"test_id": str})
    s = s[(s.institution != "IVW") & s.work_per_volume_MJ_m3.notna()
          & ~((s.institution == "KUL") & (s.sample_size == "100x100"))].copy()
    a = pd.read_csv(RESULTS_DIR / "07_specimens_aging.csv", dtype={"test_id": str})
    sw = pd.read_csv(RESULTS_DIR / "07_specimens_aging_ea_sweep.csv", dtype={"test_id": str})
    d = s.merge(a[KEY + ["test_datetime_resolved", "dispatch_reference_start", "arrhenius_equivalent_days_Ea65", "sensor_used"]],
                on=KEY, how="inner")
    # calendar time from dispatch to the specimen's own test (not truncated at the end of the logger record)
    d["calendar_days"] = (pd.to_datetime(d.test_datetime_resolved) - pd.to_datetime(d.dispatch_reference_start)).dt.total_seconds() / 86400
    d = d.merge(sw, on=KEY, how="inner")
    d = d[d.arrhenius_equivalent_days_Ea65.notna()].copy()
    d["W"] = d.work_per_volume_MJ_m3.astype(float)
    return d


def part_exposure(d):
    rows = []
    for inst, g in d.groupby("institution"):
        cal, e65, e20 = g.calendar_days, g.eq_days_Ea065, g.eq_days_Ea020
        rows.append(dict(
            institution=inst, n=len(g),
            n_logger_ended_early=int((g.sensor_used != "fixed").sum()),
            calendar_first_d=cal.min(), calendar_last_d=cal.max(),
            eq_ea65_first_d=e65.min(), eq_ea65_last_d=e65.max(),
            eq_ea20_last_d=e20.max(),
            calendar_last_plus_prior_d=cal.max() + PRE_DISPATCH_AGING_DAYS,
            eq_ea65_last_plus_prior_d=e65.max() + PRE_DISPATCH_AGING_DAYS,
            eq_ea20_last_plus_prior_d=e20.max() + PRE_DISPATCH_AGING_DAYS,
            n_above_window_calendar=int(((cal + PRE_DISPATCH_AGING_DAYS) > SHELF_LIFE_DAYS).sum()),
            n_above_window_ea65=int(((e65 + PRE_DISPATCH_AGING_DAYS) > SHELF_LIFE_DAYS).sum()),
            n_above_window_ea20=int(((e20 + PRE_DISPATCH_AGING_DAYS) > SHELF_LIFE_DAYS).sum()),
            window_d=SHELF_LIFE_DAYS))
    T = pd.DataFrame(rows).round(2)
    write_table(T, RESULTS_DIR / "21_aging_exposure_by_institution.csv")
    return T


def pooled_r(g, col):
    x = g[col] - g.groupby("institution")[col].transform("mean")
    r, p = stats.pearsonr(x, g.z)
    n = len(g)
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(np.arctanh(r) - 1.959964 * se), np.tanh(np.arctanh(r) + 1.959964 * se)
    return r, p, n, t, lo, hi


def part_pooled(d):
    g = d[d.institution.isin(TESTABLE)].copy()
    g["z"] = g.groupby(CELL).W.transform(lambda v: (v - v.mean()) / v.std(ddof=1))
    g = g.dropna(subset=["z"])
    rows = []
    ea_cols = [c for c in g.columns if c.startswith("eq_days_Ea")]
    for label, col in [("aging index Ea=65 kJ/mol", "eq_days_Ea065"), ("aging index Ea=20 kJ/mol", "eq_days_Ea020"),
                       ("aging index Ea=200 kJ/mol", "eq_days_Ea200"), ("calendar time (Ea=0)", "eq_days_Ea000")]:
        r, p, n, t, lo, hi = pooled_r(g, col)
        rows.append(dict(quantity=label, r=r, p=p, n=n, t=t, df=n - 2, ci_lo=lo, ci_hi=hi))
    grid = [(pooled_r(g, c), c) for c in ea_cols if 20 <= int(c[len("eq_days_Ea"):]) <= 200]
    rs = np.array([x[0][0] for x in grid]); ps = np.array([x[0][1] for x in grid])
    rows.append(dict(quantity="range over Ea grid 20-200 kJ/mol (min)", r=rs.min(), p=ps.min(), n=len(g)))
    rows.append(dict(quantity="range over Ea grid 20-200 kJ/mol (max)", r=rs.max(), p=ps.max(), n=len(g)))
    # collinearity of the index with the test sequence, within institution
    seq = g.institution_sequence_number
    cs = []
    for inst, h in g.groupby("institution"):
        cs.append(stats.spearmanr(h.eq_days_Ea065, h.institution_sequence_number)[0])
        rows.append(dict(quantity="Spearman rho, index Ea=65 vs test sequence, " + inst, r=cs[-1], n=len(h)))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "21_aging_pooled_within_institution.csv")
    return T


def main():
    d = load()
    A = part_exposure(d)
    B = part_pooled(d)
    m = A.set_index("institution")
    b = B.set_index("quantity")
    log("21-aging-exposure-and-pooled-test: upper bound incl. 16 d pre-dispatch aging, last specimen: calendar %.0f d at most (ECN %.1f, JKU %.1f; %d specimens above the 84 d window), "
        "Ea=20 equivalent %.1f d at most, Ea=65 %.1f d at most; pooled within-institution aging test (JKU, RISE, TUM, UTW, n=%d): "
        "r=%+.3f (95%% CI %+.3f to %+.3f), p=%.3f, over the Ea grid r %+.3f to %+.3f, p %.3f to %.3f. -> 21_*.csv."
        % (m.calendar_last_plus_prior_d.max(), m.loc["ECN", "calendar_last_plus_prior_d"], m.loc["JKU", "calendar_last_plus_prior_d"], int(m.n_above_window_calendar.sum()),
           m.eq_ea20_last_plus_prior_d.max(), m.eq_ea65_last_plus_prior_d.max(), int(b.loc["aging index Ea=65 kJ/mol", "n"]),
           b.loc["aging index Ea=65 kJ/mol", "r"], b.loc["aging index Ea=65 kJ/mol", "ci_lo"], b.loc["aging index Ea=65 kJ/mol", "ci_hi"],
           b.loc["aging index Ea=65 kJ/mol", "p"],
           b.loc["range over Ea grid 20-200 kJ/mol (min)", "r"], b.loc["range over Ea grid 20-200 kJ/mol (max)", "r"],
           b.loc["range over Ea grid 20-200 kJ/mol (min)", "p"], b.loc["range over Ea grid 20-200 kJ/mol (max)", "p"]))


if __name__ == "__main__":
    main()
