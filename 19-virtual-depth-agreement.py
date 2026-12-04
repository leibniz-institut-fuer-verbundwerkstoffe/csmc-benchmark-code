"""
19-virtual-depth-agreement.py

Purpose
-------
Complements stages 09 and 10 for the virtual (data-augmentation) results.

A  Specimen reuse. At 50 x 50 mm^2, KIT, KUL, TUM, UTW and WMG have physical results only at 3 mm; their
   5 and 7 mm results are virtual, read from the same 3 mm curves. The table counts how many specimens feed
   more than one closing-distance statistic.
B  Agreement of virtual and physical results (institutions with both): Bland-Altman style limits of
   agreement. Per institution x material cell, the relative difference 100 (virtual - physical) / mean of the
   two cell means; mean, standard deviation and mean +/- 1.96 SD per specimen size and closing distance.
   Cells with a mean at or below zero (work at the measurement floor) are counted and left out.
C  The paired cross-depth tests of stage 10 (Friedman on Mandel h, Brown-Forsythe on Mandel k) split by the
   origin of the 5 and 7 mm values: blocks from laboratories with physical results at all three depths
   (independent specimens at every depth), and blocks from laboratories whose 5 and 7 mm values are virtual
   (derived from the same specimens as their 3 mm values).

Input:
    results/09_virtual_experiments.csv, results/09_virtual_precondition1_check.csv,
    results/10_paired_cross_depth_50x50_cells.csv, results/10_paired_cross_depth_100x100_cells.csv
Output:
    results/19_virtual_specimen_reuse.csv
    results/19_virtual_agreement_limits.csv
    results/19_depth_tests_by_source.csv
"""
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


def part_reuse():
    v = pd.read_csv(RESULTS_DIR / "09_virtual_experiments.csv")
    used = v[~v.institution_has_real_data_at_this_depth]
    rows = []
    for size, g in used.groupby("sample_size"):
        rows.append(dict(sample_size=size, laboratories=",".join(sorted(g.institution.unique())),
                         n_virtual_values_used=len(g), n_distinct_source_specimens=len(g[["institution", "material_grade", "source_test_id"]].drop_duplicates())))
    if not rows:
        rows.append(dict(sample_size="100x100", laboratories="", n_virtual_values_used=0, n_distinct_source_specimens=0))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "19_virtual_specimen_reuse.csv")
    return T, sorted(used[used.sample_size == "50x50"].institution.unique())


def part_limits():
    c = pd.read_csv(RESULTS_DIR / "09_virtual_precondition1_check.csv")
    ok = c[(c.real_mean_MJ_m3 > 0) & (c.virtual_mean_MJ_m3 > 0)].copy()
    ok["rel"] = 100 * (ok.virtual_mean_MJ_m3 - ok.real_mean_MJ_m3) / ((ok.virtual_mean_MJ_m3 + ok.real_mean_MJ_m3) / 2)
    rows = []
    for size in ("50x50", "100x100"):
        for gap in (5.0, 7.0, None):
            g = ok[(ok.sample_size == size) & ((ok.target_gap_mm == gap) if gap else True)]
            n_all = int(((c.sample_size == size) & ((c.target_gap_mm == gap) if gap else True)).sum())
            m, sd = g.rel.mean(), g.rel.std(ddof=1)
            rows.append(dict(sample_size=size, closing_distance_mm=gap if gap else "5 and 7", n_cells=len(g), n_cells_at_floor_excluded=n_all - len(g),
                             mean_rel_diff_pct=m, sd_rel_diff_pct=sd, loa_lo_pct=m - 1.96 * sd, loa_hi_pct=m + 1.96 * sd,
                             median_pct_diff_virtual_vs_real=float(c[(c.sample_size == size) & ((c.target_gap_mm == gap) if gap else True)].pct_diff_virtual_vs_real.median())))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "19_virtual_agreement_limits.csv")
    return T


def part_depth_tests(virtual_labs):
    rows = []
    for size in ("50x50", "100x100"):
        c = pd.read_csv(RESULTS_DIR / f"10_paired_cross_depth_{size}_cells.csv")
        sets = [("all blocks (stage 10)", c)]
        if size == "50x50":
            sets += [("physical results at all three depths", c[~c.institution.isin(virtual_labs)]),
                     ("virtual results at 5 and 7 mm", c[c.institution.isin(virtual_labs)])]
        for name, m in sets:
            h = [m.h_3mm, m.h_5mm, m.h_7mm]; k = [m.k_3mm, m.k_5mm, m.k_7mm]
            fr, bf = stats.friedmanchisquare(*h), stats.levene(*k, center="median")
            rk = m[["h_3mm", "h_5mm", "h_7mm"]].rank(axis=1).mean()
            rows.append(dict(sample_size=size, blocks=name, n_blocks=len(m), n_laboratories=m.institution.nunique(),
                             friedman_h_chi2=fr.statistic, friedman_h_p=fr.pvalue,
                             mean_rank_h_3mm=rk.iloc[0], mean_rank_h_5mm=rk.iloc[1], mean_rank_h_7mm=rk.iloc[2],
                             brown_forsythe_k_F=bf.statistic, brown_forsythe_k_p=bf.pvalue))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "19_depth_tests_by_source.csv")
    return T


def main():
    R, virtual_labs = part_reuse()
    L = part_limits()
    D = part_depth_tests(virtual_labs)
    print(R.to_string(index=False)); print(L.round(1).to_string(index=False)); print(D.round(3).to_string(index=False))
    l5 = L[(L.sample_size == "50x50") & (L.closing_distance_mm == 5.0)].iloc[0]
    d = D[(D.sample_size == "50x50")].set_index("blocks")
    log("19-virtual-depth-agreement: virtual-vs-physical limits of agreement at 50x50/5 mm %.0f to %+.0f%% (mean %+.1f%%); "
        "Friedman test on h at 50x50: all blocks p=%.2f, physical-only blocks p=%.3f, virtual-based blocks p=%.4f. -> 19_*.csv."
        % (l5.loa_lo_pct, l5.loa_hi_pct, l5.mean_rel_diff_pct, d.loc["all blocks (stage 10)", "friedman_h_p"],
           d.loc["physical results at all three depths", "friedman_h_p"], d.loc["virtual results at 5 and 7 mm", "friedman_h_p"]))


if __name__ == "__main__":
    main()
