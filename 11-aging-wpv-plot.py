"""
11-aging-wpv-plot.py

Joins stage 5's work-per-volume results to stage 7's Arrhenius-weighted
aging estimates (07-compute-aging-estimates.py) and computes pooled and
per-institution Pearson correlations of work per volume vs. aging index.

EXCLUDED_INSTITUTIONS and EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS (as in
stage 10) are removed before any correlation is computed. The
per-institution comparison further leaves out CONSTANT_INPUT_INSTITUTIONS
and SMALL_N_EXCLUDED_INSTITUTIONS; these stay in the pooled correlation.

Every Pearson correlation is reported with r, p, n, t-statistic, degrees
of freedom and a 95% confidence interval (Fisher z-transform). A QC plot
shows work per volume vs. Arrhenius-equivalent aging for the institutions
of the per-institution comparison, each with its linear-regression line.

Activation-energy sweep
-----------------------
The aging index uses Ea = 65 kJ/mol. Section "Ea robustness sweep"
repeats the per-institution Pearson test for every Ea in
07_specimens_aging_ea_sweep.csv (0..200 kJ/mol in 5 kJ/mol steps; Ea = 0
is plain elapsed days). For each institution and each significance
threshold (alpha = 0.05, and Bonferroni alpha = 0.05/4 = 0.0125) it
reports the nearest Ea below and above 65 kJ/mol at which the
significance decision differs from that at 65 kJ/mol. Per Ea, it also
counts the specimens whose equivalent aging time plus
PRE_DISPATCH_AGING_DAYS exceeds SHELF_LIFE_DAYS, and it tabulates the
calendar time from first logger sample to test per institution.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/05_specimens_with_work.csv
    results/07_specimens_aging.csv
    results/07_specimens_aging_ea_sweep.csv
Output:
    figures/aging_vs_wpv.png
    figures/qc/aging_vs_wpv_per_institution.png
    figures/aging_ea_sweep.png
    results/11_aging_per_institution_wpv.csv
    results/11_aging_pooled_wpv.json
    results/11_aging_ea_sweep.csv
    results/11_aging_ea_sweep_boundaries.csv
    results/11_aging_calendar_time_check.csv
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _log import log
from _paths import PLOT_DIR, QC_PLOT_DIR, RESULTS_DIR
from _tables import write_table
import _plotstyle as ps

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = PLOT_DIR
QC_DIR = QC_PLOT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
QC_DIR.mkdir(parents=True, exist_ok=True)

# Institutions and institution/specimen-size pairs left out of all
# statistics (as in 10-work-per-volume-analysis.py).
EXCLUDED_INSTITUTIONS = {"IVW"}
EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS = {("KUL", "100x100")}

specimens = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv", dtype={"test_id": str})
aging = pd.read_csv(RESULTS_DIR / "07_specimens_aging.csv", dtype={"test_id": str})

n_before = len(specimens)
specimens = specimens[~specimens["institution"].isin(EXCLUDED_INSTITUTIONS)]
for inst, size in EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS:
    specimens = specimens[~((specimens["institution"] == inst) & (specimens["sample_size"] == size))]
print(f"  excluded {n_before - len(specimens)} specimens ({sorted(EXCLUDED_INSTITUTIONS)} entirely; "
      f"{sorted(EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS)} by institution/sample-size) "
      f"before computing any aging correlation")

aging_lookup = {
    (row["institution"], row["material_grade"], row["test_id"]): row
    for _, row in aging.iterrows()
}

rows = []
for _, r in specimens.iterrows():
    key = (r["institution"], r["material_grade"], r["test_id"])
    a = aging_lookup.get(key)
    wpv = r.get("work_per_volume_MJ_m3")
    if a is None or pd.isna(wpv) or wpv == "" or pd.isna(a.get("arrhenius_equivalent_days_Ea65")):
        continue
    rows.append({
        "institution": r["institution"],
        "material_grade": r["material_grade"],
        "wpv": float(wpv),
        "aging_days_ea65": float(a["arrhenius_equivalent_days_Ea65"]),
        "constant_input": False,
    })
df = pd.DataFrame(rows)
print(f"n={len(df)} specimens with both work_per_volume and aging estimate (post-exclusion)")

# Institutions with the same aging estimate for every specimen (zero
# variance); left out of the per-institution comparison, kept in the
# pooled correlation.
CONSTANT_INPUT_INSTITUTIONS = {"KIT", "UOB", "WMG"}
df.loc[df["institution"].isin(CONSTANT_INPUT_INSTITUTIONS), "constant_input"] = True

# Further institutions left out of the per-institution comparison, kept
# in the pooled correlation.
SMALL_N_EXCLUDED_INSTITUTIONS = {"ECN", "KUL"}
df["excluded_from_per_institution"] = df["institution"].isin(SMALL_N_EXCLUDED_INSTITUTIONS)


def pearson_full_stats(x, y):
    """Pearson r plus the complete significance picture: the t-distribution
    test statistic and degrees of freedom underlying scipy.stats.pearsonr's
    two-sided p-value (t = r*sqrt((n-2)/(1-r^2)), df = n-2), and a 95%
    confidence interval
    for r via the Fisher z-transform (z = arctanh(r), SE = 1/sqrt(n-3))."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    r, p = stats.pearsonr(x, y)
    dfree = n - 2
    t_stat = r * np.sqrt(dfree / (1 - r ** 2)) if abs(r) < 1 else np.inf * np.sign(r)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se_z = 1 / np.sqrt(n - 3) if n > 3 else np.nan
    zcrit = stats.norm.ppf(0.975)
    ci_lo, ci_hi = np.tanh(z - zcrit * se_z), np.tanh(z + zcrit * se_z)
    return {"r": float(r), "p": float(p), "n": int(n), "t": float(t_stat),
            "df": int(dfree), "ci_lo": float(ci_lo), "ci_hi": float(ci_hi)}


_base_fs = plt.rcParams["font.size"]
_fs = _base_fs * 1.5  # 1.5 x the matplotlib default font size
with plt.rc_context({"font.size": _fs}):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    for inst, g in df.groupby("institution"):
        ax.scatter(g["aging_days_ea65"], g["wpv"], s=15, alpha=0.6, label=inst)
    ax.set_xlabel("Arrhenius-equivalent aging (days, Ea=65 kJ/mol, 23C ref.)")
    ax.set_ylabel("Work per volume, full stroke (MJ/m$^3$)")
    ax.set_title("Aging index vs. work-per-volume, by institution")
    ax.legend(fontsize=_fs * 0.65, ncol=2, loc="upper right")

    per_inst = []
    for inst, g in df.groupby("institution"):
        if g["constant_input"].iloc[0]:
            continue
        if g["excluded_from_per_institution"].iloc[0]:
            continue
        if len(g) < 5:
            continue
        stats_row = pearson_full_stats(g["aging_days_ea65"], g["wpv"])
        stats_row["institution"] = inst
        per_inst.append(stats_row)
    per_inst_df = pd.DataFrame(per_inst).sort_values("r")
    print(per_inst_df.to_string(index=False))

    pooled_stats = pearson_full_stats(df["aging_days_ea65"], df["wpv"])
    print(f"pooled r={pooled_stats['r']:.4f} p={pooled_stats['p']:.4g} n={pooled_stats['n']} "
          f"t={pooled_stats['t']:.3f} df={pooled_stats['df']} "
          f"95%CI=({pooled_stats['ci_lo']:.3f},{pooled_stats['ci_hi']:.3f})")

    ax2 = axes[1]
    colors = ["#4C72B0" if p >= 0.05 else "#C44E52" for p in per_inst_df["p"]]
    ax2.barh(per_inst_df["institution"], per_inst_df["r"], color=colors)
    ax2.axvline(0, color="grey", linewidth=0.8)
    ax2.set_xlabel("Pearson r (aging vs. WPV,\nwithin institution)")
    ax2.set_title("Per-institution aging correlation (red = p<0.05)",
                  fontsize=_fs * 0.85)
    fig.tight_layout()
    out = OUT_DIR / "aging_vs_wpv.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("Saved", out)

# --- QC plot: the institutions of the per-institution comparison in one
# plot area, each with its own colour and linear-regression line drawn
# over its own aging range. ---
qc_institutions = list(per_inst_df.sort_values("institution")["institution"])
INST_QC_COLORS = {"JKU": "#55A868", "RISE": "#DD8452", "TUM": "#4C72B0", "UTW": "#C44E52"}
# Canvas width 10 in, included at \textwidth; font sizes from the shared
# apparent-size formula, scaled by _QC_FONT_SCALE.
_qc_fig_w, _qc_frac = 10, 1.0
_qc_rc = ps.rc(_qc_fig_w, _qc_frac)
_QC_FONT_SCALE = 0.85
for _k in ("font.size", "axes.labelsize", "axes.titlesize", "legend.fontsize",
           "xtick.labelsize", "ytick.labelsize"):
    _qc_rc[_k] = _qc_rc[_k] * _QC_FONT_SCALE
with plt.rc_context(_qc_rc):
    fig_qc = plt.figure(figsize=(_qc_fig_w, 4.6 * 0.8))
    axq = fig_qc.add_subplot(111)

    for inst in qc_institutions:
        g = df[df["institution"] == inst]
        x, y = g["aging_days_ea65"].values, g["wpv"].values
        color = INST_QC_COLORS.get(inst, "tab:blue")
        axq.scatter(x, y, s=18, alpha=0.6, color=color, label=inst, zorder=2)
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 50)
        axq.plot(x_line, slope * x_line + intercept, color=color, linewidth=2.2, zorder=3)
    axq.legend(loc="best", frameon=False, markerscale=1.4, ncol=2)
    axq.set_xlabel("Aging (equiv. days, Ea=65 kJ/mol)")
    axq.set_ylabel("Work per volume (MJ/m$^3$)")
    fig_qc.tight_layout()
    out_qc = QC_DIR / "aging_vs_wpv_per_institution.png"
    fig_qc.savefig(out_qc, dpi=150, bbox_inches="tight")
    print("Saved", out_qc)

write_table(per_inst_df, RESULTS_DIR / "11_aging_per_institution_wpv.csv")
with open(RESULTS_DIR / "11_aging_pooled_wpv.json", "w") as f:
    json.dump({
        "pooled_r": pooled_stats["r"], "pooled_p": pooled_stats["p"], "n": pooled_stats["n"],
        "pooled_t": pooled_stats["t"], "pooled_df": pooled_stats["df"],
        "pooled_ci_lo": pooled_stats["ci_lo"], "pooled_ci_hi": pooled_stats["ci_hi"],
    }, f, indent=2)

# ======================================================================
# Ea robustness sweep (see module docstring)
# ======================================================================
# SHELF_LIFE_DAYS: manufacturer-specified processability window at room
# temperature, 12 weeks = 84 days.
# PRE_DISPATCH_AGING_DAYS: upper bound of the unlogged aging before the
# first logger sample (dispatch from IVW), 7 days from manufacture to
# arrival at IVW + 9 days until redispatch; added to every specimen.
# A constant shift does not change any Pearson r or p.
SHELF_LIFE_DAYS = 84.0
PRE_DISPATCH_AGING_DAYS = 16.0
EA_REFERENCE_KJ = 65
ALPHAS = {"nominal_0.05": 0.05, "bonferroni_0.0125": 0.05 / 4}

sweep = pd.read_csv(RESULTS_DIR / "07_specimens_aging_ea_sweep.csv", dtype={"test_id": str})
ea_cols = [c for c in sweep.columns if c.startswith("eq_days_Ea")]
ea_grid = [int(c[len("eq_days_Ea"):]) for c in ea_cols]

sweep_base = specimens.merge(sweep, on=["institution", "material_grade", "test_id"], how="inner")
sweep_base = sweep_base[sweep_base["work_per_volume_MJ_m3"].notna()]
sweep_base = sweep_base[sweep_base[f"eq_days_Ea{EA_REFERENCE_KJ:03d}"].notna()]
assert len(sweep_base) == pooled_stats["n"], (len(sweep_base), pooled_stats["n"])

testable = list(per_inst_df["institution"])  # institutions of the per-institution comparison
sweep_rows = []
POOLED = "POOLED"  # all institutions together (institution-confounded, as in the main table)
for inst, g in list(sweep_base.groupby("institution")) + [(POOLED, sweep_base)]:
    y = g["work_per_volume_MJ_m3"].astype(float).values
    for ea, col in zip(ea_grid, ea_cols):
        x = g[col].astype(float).values
        row = {"institution": inst, "ea_kJ_mol": ea,
               "testable_per_institution": inst in testable,
               "is_pooled": inst == POOLED,
               "min_eq_days": float(x.min()), "max_eq_days": float(x.max()),
               "max_eq_days_incl_pre_dispatch": float(x.max() + PRE_DISPATCH_AGING_DAYS),
               "n_above_shelf_life": int(((x + PRE_DISPATCH_AGING_DAYS) > SHELF_LIFE_DAYS).sum()),
               "n_specimens": len(x)}
        if inst in testable or inst == POOLED:
            row.update(pearson_full_stats(x, y))
            row["sig_nominal_0.05"] = bool(row["p"] < ALPHAS["nominal_0.05"])
            row["sig_bonferroni_0.0125"] = bool(row["p"] < ALPHAS["bonferroni_0.0125"])
        sweep_rows.append(row)
sweep_df = pd.DataFrame(sweep_rows)

# consistency with the main analysis: Ea65 row of the sweep == per-institution table
for _, ref in per_inst_df.iterrows():
    chk = sweep_df[(sweep_df["institution"] == ref["institution"]) & (sweep_df["ea_kJ_mol"] == EA_REFERENCE_KJ)].iloc[0]
    # the main table's Ea65 column is rounded to 0.01 d, the sweep keeps 4
    # decimals, so r/p agree to rounding (tolerance 5e-4 on r, 2e-3 on p)
    assert abs(chk["r"] - ref["r"]) < 5e-4 and abs(chk["p"] - ref["p"]) < 2e-3, (ref["institution"], chk["r"], ref["r"])
_pc = sweep_df[(sweep_df["institution"] == POOLED) & (sweep_df["ea_kJ_mol"] == EA_REFERENCE_KJ)].iloc[0]
assert abs(_pc["r"] - pooled_stats["r"]) < 1e-4, (_pc["r"], pooled_stats["r"])
print("Ea sweep reproduces the Ea=65 per-institution table (to the 0.01-day rounding of the main table).")


def decision_boundaries(df_inst, flag_col):
    """Nearest grid Ea below/above the reference at which flag_col differs
    from its value at the reference Ea. Returns (last_unchanged, first_flipped)
    per direction, or (end-of-grid, None) if the decision never changes."""
    d = df_inst.set_index("ea_kJ_mol")[flag_col]
    base = bool(d.loc[EA_REFERENCE_KJ])
    out = {"status_at_ref": base}
    for name, grid in (("lower", [e for e in sorted(d.index, reverse=True) if e < EA_REFERENCE_KJ]),
                       ("upper", [e for e in sorted(d.index) if e > EA_REFERENCE_KJ])):
        last_ok, flipped = EA_REFERENCE_KJ, None
        for e in grid:
            if bool(d.loc[e]) != base:
                flipped = e
                break
            last_ok = e
        out[f"{name}_last_unchanged"] = last_ok
        out[f"{name}_first_flipped"] = flipped
    return out


bound_rows = []
for inst in testable + [POOLED]:
    gi = sweep_df[sweep_df["institution"] == inst]
    for label, col in (("nominal_0.05", "sig_nominal_0.05"), ("bonferroni_0.0125", "sig_bonferroni_0.0125")):
        b = decision_boundaries(gi, col)
        bound_rows.append({"institution": inst, "criterion": f"significant at {label}", **b,
                           "min_p_over_grid": float(gi["p"].min()), "max_p_over_grid": float(gi["p"].max()),
                           "r_range_over_grid": f"{gi['r'].min():+.3f}..{gi['r'].max():+.3f}"})
for inst in sorted(i for i in sweep_df["institution"].unique() if i != POOLED):
    gi = sweep_df[sweep_df["institution"] == inst].copy()
    gi["any_above_shelf"] = gi["n_above_shelf_life"] > 0
    b = decision_boundaries(gi, "any_above_shelf")
    bound_rows.append({"institution": inst, "criterion": f"any specimen above shelf life ({SHELF_LIFE_DAYS:.0f} d, incl. {PRE_DISPATCH_AGING_DAYS:.0f} d pre-dispatch aging)", **b,
                       "min_p_over_grid": np.nan, "max_p_over_grid": np.nan, "r_range_over_grid": ""})
bound_df = pd.DataFrame(bound_rows)
print(bound_df.to_string(index=False))
# Calendar time (independent of Ea and temperature): days from first logger
# sample to the test date, including the unmeasured gap where the logger had
# stopped, plus the pre-dispatch aging bound.
_cal = aging.copy()
_cal = _cal[_cal["naive_elapsed_days"].notna()]
_cal["calendar_days_incl_pre_dispatch"] = (_cal["naive_elapsed_days"] + _cal["unmeasured_gap_days"].fillna(0)
                                        + PRE_DISPATCH_AGING_DAYS)
_cal = _cal[~_cal["institution"].isin(EXCLUDED_INSTITUTIONS)]
cal_tab = _cal.groupby("institution").agg(
    n=("calendar_days_incl_pre_dispatch", "size"),
    min_days=("calendar_days_incl_pre_dispatch", "min"),
    max_days=("calendar_days_incl_pre_dispatch", "max"),
    n_above_window=("calendar_days_incl_pre_dispatch", lambda v: int((v > SHELF_LIFE_DAYS).sum())),
    max_unmeasured_gap_days=("unmeasured_gap_days", "max")).round(1).reset_index()
print(cal_tab.to_string(index=False))
write_table(cal_tab, RESULTS_DIR / "11_aging_calendar_time_check.csv")
write_table(sweep_df, RESULTS_DIR / "11_aging_ea_sweep.csv")
write_table(bound_df, RESULTS_DIR / "11_aging_ea_sweep_boundaries.csv")

_sweep_colors = {"JKU": "#55A868", "RISE": "#DD8452", "TUM": "#4C72B0", "UTW": "#C44E52"}
fig_s, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for inst in testable:
    gi = sweep_df[sweep_df["institution"] == inst]
    axs[0].plot(gi["ea_kJ_mol"], gi["p"], marker="o", ms=3, color=_sweep_colors.get(inst), label=inst)
    axs[1].plot(gi["ea_kJ_mol"], gi["r"], marker="o", ms=3, color=_sweep_colors.get(inst), label=inst)
axs[0].set_yscale("log")
axs[0].axhline(0.05, color="grey", ls="--", lw=0.9)
axs[0].axhline(0.05 / 4, color="grey", ls=":", lw=0.9)
axs[0].text(201, 0.05, "0.05", va="center", fontsize=8, color="grey")
axs[0].text(201, 0.05 / 4, "0.0125", va="center", fontsize=8, color="grey")
axs[0].set_ylabel("Two-sided p (aging vs. WPV)")
axs[1].axhline(0, color="grey", lw=0.8)
axs[1].set_ylabel("Pearson r (aging vs. WPV)")
for inst in sorted(i for i in sweep_df["institution"].unique() if i != POOLED):
    gi = sweep_df[sweep_df["institution"] == inst]
    axs[2].plot(gi["ea_kJ_mol"], gi["max_eq_days_incl_pre_dispatch"], lw=1.2,
                color=_sweep_colors.get(inst, "#999999"), ls="-" if inst in testable else ":",
                label=inst)
axs[2].axhline(SHELF_LIFE_DAYS, color="k", lw=1.0)
axs[2].text(2, SHELF_LIFE_DAYS, f"12-week processability window ({SHELF_LIFE_DAYS:.0f} d)", va="bottom", fontsize=8)
axs[2].set_ylabel(f"Max. equivalent aging time + {PRE_DISPATCH_AGING_DAYS:.0f} d (days)")
for a in axs:
    a.axvline(EA_REFERENCE_KJ, color="k", ls="--", lw=0.8)
    a.set_xlabel("Assumed activation energy Ea (kJ/mol)")
    a.set_xlim(0, 200)
axs[0].legend(fontsize=8, ncol=2)
axs[2].legend(fontsize=7, ncol=2, loc="center right")
axs[2].set_title("dotted: not in the per-institution comparison", fontsize=8)
fig_s.tight_layout()
fig_s.savefig(OUT_DIR / "aging_ea_sweep.png", dpi=150, bbox_inches="tight")
print("Saved", OUT_DIR / "aging_ea_sweep.png")

log(
    "11-aging-wpv-plot: Ea robustness sweep (0-200 kJ/mol, 5 kJ/mol steps) for %s -> "
    "results/11_aging_ea_sweep.csv, 11_aging_ea_sweep_boundaries.csv, figures/aging_ea_sweep.png."
    % ", ".join(testable)
)

log(
    "11-aging-wpv-plot: plotted aging-vs-work-per-volume for %d specimens "
    "(pooled r=%.3f p=%.3g, IVW and KUL/100x100mm excluded) "
    "to figures/aging_vs_wpv.png; per-institution QC plot with linear fits to "
    "figures/qc/aging_vs_wpv_per_institution.png."
    % (pooled_stats["n"], pooled_stats["r"], pooled_stats["p"])
)
