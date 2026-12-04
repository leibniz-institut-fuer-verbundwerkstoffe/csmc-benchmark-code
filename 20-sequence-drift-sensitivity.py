"""
20-sequence-drift-sensitivity.py

Purpose
-------
Complements the test-sequence (drift) analysis of stage 10.

A  Campaign coverage: the span of each cell's specimens along the institution's sequence (sequence fraction =
   position in the institution's test order / its total number of specimens; IVW excluded).
B  Expected number of per-cell tests with p < 0.05 by chance. The per-cell p-values are exact permutation
   p-values of a Spearman correlation, which are discrete: a cell with n = 4 cannot reach p < 0.05, one with
   n = 5 does so with probability 1/60, one with n = 6 with probability 1/30 under the null. The expected count
   is the sum over cells; the probability of the observed count or more follows from the exact distribution
   of a sum of independent Bernoulli variables. Also: Benjamini-Hochberg and Benjamini-Yekutieli (valid under
   any dependence) adjusted p-values of the stage-10 per-cell tests.
C  Mixed-model sensitivity: log work per volume ~ material x specimen size x closing distance (fixed effects,
   i.e. cell means) + sequence fraction, random intercept per institution, with and without a random sequence
   slope; all closing distances and each closing distance alone. IVW and KUL's 100 x 100 mm^2 excluded, work
   per volume > 0. The slope is the change in log work per volume over the whole campaign (sequence fraction
   0 to 1); 'pct_change' = 100 (exp(slope) - 1).
D  Per institution: Spearman correlation between the planned test position and the recorded test date-time.

Input:
    results/05_specimens_with_work.csv, results/10_sequence_tier1.csv, results/07_specimens_aging.csv
Output:
    results/20_sequence_cell_span.csv
    results/20_sequence_expected_by_chance.csv
    results/20_sequence_mixed_model.csv
    results/20_sequence_plan_vs_date.csv
"""
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from _log import log
from _tables import write_table

try:
    from _paths import RESULTS_DIR
except ImportError:  # fallback: results/ next to this script
    RESULTS_DIR = Path(__file__).resolve().parent / "results"

warnings.filterwarnings("ignore")


def load():
    s = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv")
    s = s[(s.institution != "IVW") & s.work_per_volume_MJ_m3.notna()
          & ~((s.institution == "KUL") & (s.sample_size == "100x100"))].copy()   # the 790 specimens of the statistics
    s["frac"] = s.institution_sequence_number / s.institution_total_specimens
    return s


def part_span(s):
    c = s.groupby(["institution", "material_grade", "sample_size", "tool_closing_distance_mm"]).frac.agg(lambda v: v.max() - v.min())
    rows = [dict(scope=i, n_cells=int(len(x)), median_span=float(x.median()), share_cells_span_above_half=float((x > 0.5).mean()))
            for i, x in c.groupby(level=0)]
    rows.append(dict(scope="all institutions", n_cells=int(len(c)), median_span=float(c.median()), share_cells_span_above_half=float((c > 0.5).mean())))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "20_sequence_cell_span.csv")
    return T


def p_reach(n, alpha=0.05):
    """Probability under H0 that the exact two-sided Spearman permutation p-value of a cell with n specimens is <= alpha."""
    if n < 4:
        return 0.0
    r = np.arange(1, n + 1)
    vals = np.array([abs(stats.spearmanr(r, perm)[0]) for perm in itertools.permutations(range(1, n + 1))])
    p = np.array([np.mean(vals >= v - 1e-12) for v in vals])
    return float(np.mean(p <= alpha))


def part_expected():
    t = pd.read_csv(RESULTS_DIR / "10_sequence_tier1.csv")
    reach = {n: p_reach(n) for n in sorted(t.n.unique())}
    rows = []
    for flag, label in ((False, "full dataset"), (True, "without institutional outliers")):
        d = t[t.outliers_excluded == flag]
        pr = d.n.map(reach).values
        dist = np.array([1.0])
        for p in pr:
            dist = np.convolve(dist, [1 - p, p])
        observed = int((d.spearman_p < 0.05).sum())
        p = np.sort(d.spearman_p.values); m = len(p); c = np.sum(1 / np.arange(1, m + 1))
        bh = np.minimum(1, np.minimum.accumulate((p * m / np.arange(1, m + 1))[::-1])[::-1])
        by = np.minimum(1, np.minimum.accumulate((p * m * c / np.arange(1, m + 1))[::-1])[::-1])
        rows.append(dict(dataset=label, n_cells=m, cells_n4=int((d.n == 4).sum()), cells_n5=int((d.n == 5).sum()), cells_n6=int((d.n == 6).sum()),
                         expected_cells_p_below_005=float(pr.sum()), observed_cells_p_below_005=observed,
                         prob_observed_or_more=float(dist[observed:].sum()),
                         min_bh_adjusted_p=float(bh.min()), min_by_adjusted_p=float(by.min()),
                         cells_surviving_bh=int((bh < 0.05).sum()), cells_surviving_by=int((by < 0.05).sum())))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "20_sequence_expected_by_chance.csv")
    return T


def part_mixed(s):
    d = s[~((s.institution == "KUL") & (s.sample_size == "100x100"))].copy()
    d["W"] = pd.to_numeric(d.work_per_volume_MJ_m3, errors="coerce")
    d = d[d.W > 0].copy()
    d["lw"] = np.log(d.W)
    d["cd"] = d.tool_closing_distance_mm.astype(str)
    rows = []
    sets = [("all closing distances", d)] + [(f"{c} mm", g) for c, g in d.groupby("cd")]
    for label, g in sets:
        f = "lw ~ C(material_grade) * C(sample_size)" + (" * C(cd)" if g.cd.nunique() > 1 else "") + " + frac"
        for slope in (True, False):
            m = smf.mixedlm(f, g, groups=g.institution, re_formula="~frac" if slope else None).fit(reml=True, method="lbfgs")
            b, se = float(m.params["frac"]), float(m.bse["frac"])
            rows.append(dict(closing_distance=label, random_slope_by_institution=slope, n_specimens=len(g), slope_log=b, se=se,
                             p_value=float(m.pvalues["frac"]), pct_change_over_campaign=100 * (np.exp(b) - 1),
                             pct_ci_lo=100 * (np.exp(b - 1.96 * se) - 1), pct_ci_hi=100 * (np.exp(b + 1.96 * se) - 1)))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "20_sequence_mixed_model.csv")
    return T


def part_plan_order(s):
    """Spearman correlation between the planned position (institution_sequence_number) and the recorded
    test date-time (from stage 07), per institution."""
    a = pd.read_csv(RESULTS_DIR / "07_specimens_aging.csv", dtype={"test_id": str})
    a["test_datetime_resolved"] = pd.to_datetime(a["test_datetime_resolved"], errors="coerce")
    m = s.astype({"test_id": str}).merge(a[["institution", "material_grade", "test_id", "test_datetime_resolved"]],
                                         on=["institution", "material_grade", "test_id"], how="left")
    rows = []
    for inst, g in m.groupby("institution"):
        g = g.dropna(subset=["test_datetime_resolved"])
        rho, p = stats.spearmanr(g.institution_sequence_number, g.test_datetime_resolved.astype("int64"))
        rows.append(dict(institution=inst, n=len(g), n_test_days=int(g.test_datetime_resolved.dt.date.nunique()),
                         spearman_rho_plan_vs_date=float(rho), p_value=float(p)))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "20_sequence_plan_vs_date.csv")
    return T


def main():
    s = load()
    A, B, C = part_span(s), part_expected(), part_mixed(s)
    D = part_plan_order(s); print(D.round(3).to_string(index=False))
    print(A.round(2).to_string(index=False)); print(B.round(3).T.to_string(header=False)); print(C.round(3).to_string(index=False))
    b, a = B.iloc[0], A[A.scope == "all institutions"].iloc[0]
    c = C[(C.closing_distance == "all closing distances") & C.random_slope_by_institution].iloc[0]
    log("20-sequence-drift-sensitivity: cells span a median %.0f%% of the campaign; %d of %d cells with p<0.05 against %.1f expected by chance "
        "(probability of that many or more %.2f); BY-adjusted minimum p %.2f; mixed model, all depths: %+.0f%% over the campaign (p=%.2f). -> 20_*.csv."
        % (100 * a.median_span, b.observed_cells_p_below_005, b.n_cells, b.expected_cells_p_below_005, b.prob_observed_or_more,
           b.min_by_adjusted_p, c.pct_change_over_campaign, c.p_value))


if __name__ == "__main__":
    main()
