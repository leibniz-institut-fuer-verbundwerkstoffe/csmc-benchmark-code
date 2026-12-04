"""
10-work-per-volume-analysis.py

Full statistical analysis of the C-SMC benchmark using total work of
compression per unit specimen volume (full stroke, work_per_volume_MJ_m3)
as the sole primary response variable.

Implements:
  - iterative Grubbs' test for institutional outliers
  - ASTM E691-23 Mandel h/k statistics, critical values, r/R limits
    (critical values checked against the standard's tabulated values in
    self_test())
  - Tier-1/Tier-2 sequence-drift analysis (exact permutation p-value)
  - institution-level mean Mandel h and k (equipment comparison) and specimen-level mixed
    model covariate analysis

Grouping: institution x material_grade x sample_size x closing_distance_mm
(work_per_volume is a single full-stroke, domain-cropped integral per
specimen, see 05-compute-work-integral.py).

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/05_specimens_with_work.csv (output of stage 5;
    work_per_volume_MJ_m3 is computed from the domain-cropped curves)
    results/09_virtual_experiments.csv (output of stage 9)

Output (results/ and figures/):
    10_institutional_group_statistics.csv, 10_global_group_statistics.csv
    10_e691_<stratum>.csv              (pooled E691 table, one row per
                                          material; strata: headline_50x50_3mm,
                                          secondary_100x100_3mm and the
                                          supplementary 5mm/7mm strata)
    10_e691_<stratum>_per_lab.csv      (same, one row per institution x
                                          material -- h_i/k_i/flags detail)
    10_paired_cross_depth_*.csv
    10_sequence_tier1.csv, 10_sequence_tier2.csv
    10_institution_attributes_bias_precision.csv
    10_institution_attribute_groups.csv
    10_attribute_power.csv
    10_specimen_level_mixed_model.csv
    10_specimen_level_height_density_models.csv (density-only, height-only,
                                          density+height and mass mixed models)
    figures/*.png

Every table is written as CSV with an .xlsx twin.
"""
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import seaborn as sns

from _paths import PLOT_DIR, RESULTS_DIR
from _tables import write_table
import _plotstyle as ps

warnings.filterwarnings("ignore")

# work_per_volume_MJ_m3 from stage 5 (05-compute-work-integral.py).
DATA_FILE = RESULTS_DIR / "05_specimens_with_work.csv"
OUT_DIR = RESULTS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA_E691 = 0.005
ALPHA_GRUBBS = 0.05
GROUP_COLS = ["institution", "material_grade", "sample_size", "closing_distance_mm"]
# Grouping cell for outlier detection, sequence-drift z-scoring and the
# specimen-level mixed model; each terminal closing distance is its own
# cell. The E691 tables are stratified by closing distance separately
# (e691_for_sample_size / e691_augmented_with_virtual).
MIN_N_SEQ = 4

# Institutions and institution/specimen-size pairs left out of all
# statistics from this stage on (selection as described in the article).
EXCLUDED_INSTITUTIONS = {"IVW"}

EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS = {("KUL", "100x100")}

ISSUE_KEYWORDS = ["interrupt", "not measured", "missing", "fehlt", "adjust",
                  "problem", "strange", "repeat", "crack", "fail"]

DISPLACEMENT_FAMILY = {
    "Crosshead displacement": "Crosshead",
    "Crosshead displacement (LVDT)": "Crosshead",
    "LVDT (dual, press-compliance calibrated) + stopper blocks at 7/5/3 mm": "LVDT (other)",
    "LVDT (machine piston, compliance checked via DIC)": "LVDT (other)",
    "Video extensometer (70-80 mm range)": "Video extensometer",
}


# =======================================================================
# Load + flatten
# =======================================================================
def has_issue_keyword(comment):
    if not comment:
        return False
    c = comment.lower()
    return any(kw in c for kw in ISSUE_KEYWORDS)


def load_dataframe(keep_kul_100=False):
    # keep_kul_100=True keeps the KUL 100x100 mm data (sensitivity table only).
    # DATA_FILE has one row per specimen: metadata, institution attributes
    # and work results as plain columns.
    raw = pd.read_csv(DATA_FILE, dtype={"test_id": str})
    n_records = len(raw)
    n_excluded_inst = int(raw["institution"].isin(EXCLUDED_INSTITUTIONS).sum())
    raw = raw[~raw["institution"].isin(EXCLUDED_INSTITUTIONS)]
    if n_excluded_inst:
        print(f"  excluded {n_excluded_inst} specimens from {sorted(EXCLUDED_INSTITUTIONS)} "
              f"(EXCLUDED_INSTITUTIONS)")
    n_excluded_kul_100 = int(((raw["institution"] == "KUL") & (raw["sample_size"] == "100x100")).sum())
    for inst, size in ([] if keep_kul_100 else EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS):
        raw = raw[~((raw["institution"] == inst) & (raw["sample_size"] == size))]
    if n_excluded_kul_100 and not keep_kul_100:
        print(f"  excluded {n_excluded_kul_100} specimens from KUL/100x100mm "
              f"(EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS)")
    raw = raw[raw["work_per_volume_MJ_m3"].notna() & (raw["work_per_volume_MJ_m3"] != "")]
    # pandas reads a bare "None" as NaN; restore the literal "None" (no film).
    raw["tool_surface_film"] = raw["tool_surface_film"].fillna("None")

    df = pd.DataFrame({
        "institution": raw["institution"],
        "material_grade": raw["material_grade"],
        "sample_size": raw["sample_size"],
        "closing_distance_mm": pd.to_numeric(raw["tool_closing_distance_mm"], errors="coerce"),
        "test_id": raw["test_id"],
        "value": pd.to_numeric(raw["work_per_volume_MJ_m3"], errors="coerce"),
        "work_integral_source": raw["work_integral_source"],
        "density": pd.to_numeric(raw["initial_density_kg_m3"], errors="coerce"),
        "height": pd.to_numeric(raw["specimen_height_mm"], errors="coerce"),
        "mass": pd.to_numeric(raw["specimen_weight_g"], errors="coerce"),
        "issue_flag": raw["comments"].fillna("").apply(has_issue_keyword),
        "seq_number": pd.to_numeric(raw["institution_sequence_number"], errors="coerce"),
        "seq_total": pd.to_numeric(raw["institution_total_specimens"], errors="coerce"),
    })
    # Institution-level attributes (one value repeated per specimen), used by
    # build_institution_attribute_table().
    for col in ["machine_type", "heating_method", "tool_surface_film",
                "displacement_measurement", "load_cell_capacity_kN",
                "effective_length_mm"]:
        df[col] = raw[col]

    df = df.dropna(subset=["value"])
    df["sequence_fraction"] = df["seq_number"] / df["seq_total"]
    print(f"Loaded {len(df)} specimens with a valid work_per_volume_MJ_m3 "
          f"(dataset has {n_records} total specimens)")
    print(f"work_integral_source values: {df['work_integral_source'].value_counts().to_dict()}")
    return df


# =======================================================================
# Iterative Grubbs' test
# =======================================================================
def descriptive_stats(values):
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "n": n, "mean": mean, "std": std, "variance": std ** 2,
        "min": float(np.min(arr)), "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "cv_percent": (std / mean * 100.0) if mean != 0 else None,
        "sem": (std / np.sqrt(n)) if n > 0 else None,
    }


def iterative_grubbs(values, alpha=ALPHA_GRUBBS):
    values = np.array(values, dtype=float)
    flags = np.array([False] * len(values))
    remaining = list(range(len(values)))
    while len(remaining) > 2:
        subset = values[remaining]
        mean_val = np.mean(subset)
        std_val = np.std(subset, ddof=1)
        if std_val == 0:
            break
        N = len(subset)
        diffs = np.abs(subset - mean_val)
        max_i = np.argmax(diffs)
        G = diffs[max_i] / std_val
        t = stats.t.ppf(1 - alpha / (2 * N), N - 2)
        Gcrit = ((N - 1) / np.sqrt(N)) * np.sqrt(t * t / (N - 2 + t * t))
        if G > Gcrit:
            flags[remaining[max_i]] = True
            remaining.pop(max_i)
        else:
            break
    return flags


def run_outliers_and_groupstats(df):
    # Iterative Grubbs test (alpha ALPHA_GRUBBS) within each institutional
    # group (GROUP_COLS); no cross-institution ("global") Grubbs pass.
    df = df.copy()
    df["institutional_outlier"] = False
    df["global_outlier"] = False  # always False: no global Grubbs pass

    inst_stats = []
    for key, g in df.groupby(GROUP_COLS):
        idx = g.index
        vals = g["value"].values
        flags = iterative_grubbs(vals) if len(vals) >= 3 else np.array([False] * len(vals))
        df.loc[idx, "institutional_outlier"] = flags
        block = descriptive_stats(vals)
        entry = dict(zip(GROUP_COLS, key))
        entry.update(block)
        entry["n_outliers"] = int(flags.sum())
        inst_stats.append(entry)
    inst_df = pd.DataFrame(inst_stats)
    print(f"\nInstitutional groups: {len(inst_df)}, "
          f"total institutional outliers: {inst_df['n_outliers'].sum()}")

    # Descriptive statistics pooled across institutions per condition
    # (10_global_group_statistics.csv), institutional outliers removed.
    glob_stats = []
    glob_cols = ["material_grade", "sample_size", "closing_distance_mm"]
    clean = df[~df["institutional_outlier"]]
    for key, g in clean.groupby(glob_cols):
        vals = g["value"].values
        block = descriptive_stats(vals)
        entry = dict(zip(glob_cols, key))
        entry.update(block)
        entry["n_outliers"] = 0  # no global Grubbs pass
        glob_stats.append(entry)
    glob_df = pd.DataFrame(glob_stats)
    print(f"Global groups: {len(glob_df)} "
          f"(no global Grubbs pass)")

    write_table(inst_df, OUT_DIR / "10_institutional_group_statistics.csv")
    write_table(glob_df, OUT_DIR / "10_global_group_statistics.csv")

    return df, inst_df, glob_df


# =======================================================================
# ASTM E691 Mandel h/k analysis
# =======================================================================
def h_critical(p):
    if p < 3:
        return None
    t = stats.t.ppf(1 - ALPHA_E691 / 2, p - 2)
    return (p - 1) * t / np.sqrt(p * (t ** 2 + p - 2))


def k_critical_unbalanced(N, p, n_i):
    if n_i < 2 or p < 2:
        return None
    p_i = (N - p) / (n_i - 1)
    df2 = N - p - n_i + 1
    if df2 <= 0:
        return None
    F = stats.f.ppf(1 - ALPHA_E691, n_i - 1, df2)
    return np.sqrt(p_i / (1 + (p_i - 1) / F))


def self_test():
    h8 = h_critical(8)
    assert abs(h8 - 2.15) < 0.01
    k83 = k_critical_unbalanced(24, 8, 3)
    assert abs(k83 - 2.06) < 0.01
    k86 = k_critical_unbalanced(48, 8, 6)
    assert abs(k86 - 1.72) < 0.01
    print("E691 critical-value self-test passed.")


def e691_for_sample_size(df, sample_size, label, closing_distance_mm=None):
    """E691 table for one sample_size and closing distance
    (closing_distance_mm=None pools all closing distances). Uses all
    replicates; Grubbs flags are not applied."""
    subset = df[(df["sample_size"] == sample_size)]
    if closing_distance_mm is not None:
        subset = subset[subset["closing_distance_mm"] == closing_distance_mm]
    return _e691_core(subset[["institution", "material_grade", "value"]], label)


def e691_augmented_with_virtual(df, virtual_df, sample_size, closing_distance_mm, label):
    """E691 table for one (sample_size, closing_distance_mm) stratum, with
    the real data augmented by virtual work-per-volume values (stage 9:
    3mm-terminal curves truncated at the 5mm/7mm gap). Virtual rows are
    added only for institutions without real data in this stratum. No
    Grubbs screening. Returns (results, csv_df), n_real_inst, n_virtual_inst."""
    real_subset = df[
        (df["sample_size"] == sample_size)
        & (df["closing_distance_mm"] == closing_distance_mm)
    ][["institution", "material_grade", "value"]]
    real_institutions = set(real_subset["institution"].unique())

    virt = virtual_df[
        (virtual_df["sample_size"] == sample_size)
        & (virtual_df["virtual_target_gap_mm"] == closing_distance_mm)
        & (~virtual_df["institution_has_real_data_at_this_depth"])
        & (~virtual_df["institution"].isin(real_institutions))
    ].copy()
    virt = virt.rename(columns={"virtual_work_per_volume_MJ_m3": "value"})
    virt = virt[["institution", "material_grade", "value"]]
    virt["value"] = pd.to_numeric(virt["value"], errors="coerce")
    virt = virt.dropna(subset=["value"])
    combined = pd.concat([real_subset, virt], ignore_index=True)
    n_real_inst = len(real_institutions)
    n_virtual_inst = virt["institution"].nunique()
    print(f"  [{label}] real institutions: {n_real_inst}, "
          f"virtual-augmented institutions added: {n_virtual_inst}")
    return _e691_core(combined, label), n_real_inst, n_virtual_inst


def _e691_lab_statistics(mat_df):
    """E691 laboratory statistics of one material (Sec. 15-17): per-lab mean and SD from all replicates,
    weighted grand mean, repeatability SD s_r, SD of lab means s_x_bar, between-lab variance s_L^2, and Mandel h_i = d_i / s_x_bar, k_i = s_i / s_r. Returns None for fewer than three laboratories.
    Shared by _e691_core (precision tables, h/k flags) and mean_mandel_per_institution (equipment comparison)."""
    institutions = sorted(mat_df["institution"].unique())
    per_lab = {}
    for inst in institutions:
        valid = mat_df[mat_df["institution"] == inst]["value"].values
        n_i = len(valid)
        if n_i == 0:
            continue
        per_lab[inst] = {
            "n_i": n_i,
            "x_bar_i": float(np.mean(valid)),
            "s_i": float(np.std(valid, ddof=1)) if n_i > 1 else 0.0,
        }
    p = len(per_lab)
    if p < 3:
        return None
    N = sum(v["n_i"] for v in per_lab.values())
    x_bar_bar = sum(v["n_i"] * v["x_bar_i"] for v in per_lab.values()) / N
    d_i = {inst: v["x_bar_i"] - x_bar_bar for inst, v in per_lab.items()}
    num = sum((v["n_i"] - 1) * v["s_i"] ** 2 for v in per_lab.values() if v["n_i"] > 1)
    den = sum((v["n_i"] - 1) for v in per_lab.values() if v["n_i"] > 1)
    s_r = float(np.sqrt(num / den)) if den > 0 else 0.0
    s_x_bar = float(np.sqrt(sum(d ** 2 for d in d_i.values()) / (p - 1)))
    n_star = (N - (1 / N) * sum(v["n_i"] ** 2 for v in per_lab.values())) / (p - 1)
    s_L2 = max(0.0, s_x_bar ** 2 - (s_r ** 2 / n_star) if n_star > 0 else s_x_bar ** 2)
    h_i = {inst: (d_i[inst] / s_x_bar if s_x_bar > 0 else 0.0) for inst in per_lab}
    k_i = {inst: (v["s_i"] / s_r if s_r > 0 else 0.0) for inst, v in per_lab.items()}
    return dict(per_lab=per_lab, p=p, N=N, x_bar_bar=x_bar_bar, d_i=d_i, s_r=s_r, s_x_bar=s_x_bar,
                n_star=n_star, s_L2=s_L2, h_i=h_i, k_i=k_i)


def mean_mandel_per_institution(df):
    """One value per institution for the comparison with equipment attributes: the mean
    of the institution's Mandel h and k over every physical condition (material x specimen size x closing
    distance) in which at least three laboratories tested, with the E691 definitions of _e691_lab_statistics
    (all replicates, no Grubbs trimming, no virtual results). Mean h: average position of the laboratory among
    the laboratories (0 = typical); mean k: its own scatter relative to the pooled within-laboratory scatter
    (1 = typical)."""
    rows = []
    for (size, cd, mat), mat_df in df.groupby(["sample_size", "closing_distance_mm", "material_grade"]):
        st = _e691_lab_statistics(mat_df[["institution", "material_grade", "value"]])
        if st is None:
            continue
        for inst in st["h_i"]:
            rows.append(dict(institution=inst, h=st["h_i"][inst], k=st["k_i"][inst]))
    r = pd.DataFrame(rows)
    return r.groupby("institution").agg(mean_mandel_h=("h", "mean"), mean_mandel_k=("k", "mean"),
                                        n_conditions=("h", "size"))


def _e691_core(subset, label):
    materials = sorted(subset["material_grade"].unique())
    results = {}
    rows_csv = []
    rows_per_lab = []
    for mat in materials:
        mat_df = subset[subset["material_grade"] == mat]
        st = _e691_lab_statistics(mat_df)
        if st is None:
            results[mat] = {"note": "p<3"}
            continue
        per_lab, p, N, x_bar_bar, d_i, s_r = st["per_lab"], st["p"], st["N"], st["x_bar_bar"], st["d_i"], st["s_r"]
        s_x_bar = st["s_x_bar"]
        n_star = st["n_star"]
        s_L2 = st["s_L2"]
        s_L = float(np.sqrt(s_L2))
        s_R = float(np.sqrt(s_L2 + s_r ** 2))
        h_crit = h_critical(p)
        h_i, k_i, h_flag, k_flag = {}, {}, {}, {}
        for inst, v in per_lab.items():
            h_i[inst] = d_i[inst] / s_x_bar if s_x_bar > 0 else 0.0
            h_flag[inst] = bool(h_crit is not None and abs(h_i[inst]) > h_crit)
            k_i[inst] = v["s_i"] / s_r if s_r > 0 else 0.0
            kc = k_critical_unbalanced(N, p, v["n_i"])
            k_flag[inst] = bool(kc is not None and k_i[inst] > kc)
            rows_per_lab.append({
                "material": mat, "institution": inst, "n_i": v["n_i"],
                "x_bar_i": v["x_bar_i"], "s_i": v["s_i"], "d_i": d_i[inst],
                "h_i": h_i[inst], "h_flag": h_flag[inst],
                "k_crit": kc, "k_i": k_i[inst], "k_flag": k_flag[inst],
            })
        block = {
            "p": p, "N": N, "x_bar_bar": x_bar_bar, "s_r": s_r, "s_x_bar": s_x_bar,
            "s_L": s_L, "s_R": s_R, "r_limit": 2.8 * s_r, "R_limit": 2.8 * s_R,
            "pct_between": 100 * s_L2 / s_R ** 2 if s_R > 0 else None,
            "h_crit": h_crit, "h_i": h_i, "h_flag": h_flag, "k_i": k_i, "k_flag": k_flag,
            "per_lab": per_lab,
        }
        results[mat] = block
        rows_csv.append({
            "material": mat, "N": N, "p": p, "mean": round(x_bar_bar, 4),
            "s_r": round(s_r, 4), "s_L": round(s_L, 4), "s_R": round(s_R, 4),
            "pct_between": round(block["pct_between"], 1),
            "cv_R_pct": round(100 * s_R / x_bar_bar, 1) if x_bar_bar else None,
            "h_crit": round(h_crit, 3) if h_crit is not None else None,
            # largest |h| a single laboratory can reach among p laboratories, (p-1)/sqrt(p)
            "h_max_attainable": round((p - 1) / np.sqrt(p), 3),
            "h_flags": sum(h_flag.values()), "k_flags": sum(k_flag.values()),
            "h_flag_insts": ",".join(i for i, f in h_flag.items() if f),
            "k_flag_insts": ",".join(i for i, f in k_flag.items() if f),
        })
    write_table(pd.DataFrame(rows_per_lab), OUT_DIR / f"10_e691_{label}_per_lab.csv")
    csv_df = pd.DataFrame(rows_csv)
    write_table(csv_df, OUT_DIR / f"10_e691_{label}.csv")
    print(f"\n=== E691 {label} ===")
    print(csv_df.to_string(index=False))
    return results, csv_df


# =======================================================================
# Sequence-drift Tier 1 / Tier 2
# =======================================================================
from itertools import permutations as _permutations


def exact_spearman_p(x, y):
    """Exact two-sided permutation p-value for Spearman's rho, enumerating
    all n! permutations for 3 <= n <= 9; scipy's asymptotic p-value
    otherwise."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    obs_rho, _ = stats.spearmanr(x, y)
    if n > 9 or n < 3:
        _, p = stats.spearmanr(x, y)
        return obs_rho, p
    y_ranks = stats.rankdata(y)
    count = 0
    total = 0
    for perm in _permutations(y_ranks):
        r, _ = stats.spearmanr(x, np.array(perm))
        if abs(r) >= abs(obs_rho) - 1e-9:
            count += 1
        total += 1
    return obs_rho, count / total


def tier1_analysis(df, label):
    results = []
    for keys, g in df.groupby(GROUP_COLS, dropna=False):
        g = g.dropna(subset=["value", "sequence_fraction"])
        n = len(g)
        if n < MIN_N_SEQ:
            continue
        rho, p_rho = exact_spearman_p(g["sequence_fraction"], g["value"])
        tau, p_tau = stats.kendalltau(g["sequence_fraction"], g["value"])
        slope, intercept, r, p_lin, se = stats.linregress(g["sequence_fraction"], g["value"])
        results.append(dict(zip(GROUP_COLS, keys), **{
            "n": n, "spearman_rho": rho, "spearman_p": p_rho,
            "kendall_tau": tau, "kendall_p": p_tau, "ols_slope": slope,
        }))
    res = pd.DataFrame(results)
    if len(res):
        res["spearman_p_fdr"] = multipletests(res["spearman_p"], method="fdr_bh")[1]
    res["outliers_excluded"] = (label == "excl_outliers")
    return res


def zscore_within_group(df, cols, value_col):
    grp = df.groupby(cols)[value_col]
    mean = grp.transform("mean")
    std = grp.transform("std").replace(0, np.nan)
    return (df[value_col] - mean) / std


def tier2_analysis(df, label):
    d = df.copy()
    d["value_z"] = zscore_within_group(d, GROUP_COLS, "value")
    d = d.dropna(subset=["value_z", "sequence_fraction"])
    if d["institution"].nunique() < 3 or len(d) < 20:
        return {"status": "skipped"}
    def fit_mixedlm(re_formula):
        model = smf.mixedlm("value_z ~ sequence_fraction", data=d,
                             groups=d["institution"], re_formula=re_formula)
        for method in ("lbfgs", "cg", "powell"):
            try:
                fit = model.fit(reml=True, method=method, maxiter=500)
                if fit.converged:
                    return fit, method
            except Exception:
                continue
        return fit, f"{method} (not converged)"
    fit, method = fit_mixedlm("~sequence_fraction")
    re_kind = "random slope + intercept"
    if not fit.converged:
        fit, method = fit_mixedlm("~1")
        re_kind = "random intercept only"
    return {
        "outliers_excluded": label == "excl_outliers",
        "n_obs": len(d), "n_institutions": d["institution"].nunique(),
        "coef": float(fit.params.get("sequence_fraction", np.nan)),
        "se": float(fit.bse.get("sequence_fraction", np.nan)),
        "p": float(fit.pvalues.get("sequence_fraction", np.nan)),
        "converged": bool(fit.converged), "method": method, "re_kind": re_kind,
    }


def plot_tier1_heatmap(res, label):
    # Cell colour: Spearman rho (sequence position vs. value) on a diverging
    # scale [-1, 1]; cell text: rho, with an asterisk for FDR-significant
    # cells (Benjamini-Hochberg, q < 0.05). No title.
    pivot = res.pivot_table(index="institution", columns="material_grade", values="spearman_rho")
    sig = res.pivot_table(index="institution", columns="material_grade", values="spearman_p_fdr")
    annot = pivot.round(2).astype(str)
    is_sig = sig.notna() & (sig < 0.05)
    annot = annot.where(~is_sig, annot + "*")
    mask = pivot.isna()
    # Font size from the shared apparent-size formula (_plotstyle.py),
    # for an inclusion width of 0.48\textwidth.
    fig_w, frac = 7, 0.48
    fs, _tick_fs = ps.font_sizes(fig_w, frac)
    with plt.rc_context(ps.rc(fig_w, frac)):
        fig, ax = plt.subplots(figsize=(fig_w, 6))
        sns.heatmap(pivot, annot=annot, fmt="", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                    ax=ax, annot_kws={"fontsize": fs * 0.8}, mask=mask,
                    cbar_kws={"label": "Spearman $\\rho$", "shrink": 0.8, "pad": 0.03},
                    linewidths=0.5, linecolor="white")
        ax.set_xlabel("Material")
        ax.set_ylabel("Institution")
        fig.tight_layout()
        out = PLOT_DIR / f"tier1_heatmap_wpv_{label}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out


# =======================================================================
# Covariate analysis: Part A (institution) + Part B (specimen)
# =======================================================================
def build_institution_attribute_table(df):
    # One row per institution; load_cell_kN is the largest number in the
    # recorded load-cell capacity text.
    rows = {}
    for _, r in df.drop_duplicates("institution").iterrows():
        load_cell_raw = r["load_cell_capacity_kN"]
        if isinstance(load_cell_raw, str):
            nums = [float(x) for x in re.findall(r"[\d.]+", load_cell_raw)]
            load_cell_kN = max(nums) if nums else np.nan
        else:
            load_cell_kN = float(load_cell_raw) if pd.notna(load_cell_raw) else np.nan
        rows[r["institution"]] = {
            "institution": r["institution"],
            "machine_type": r["machine_type"],
            "heating_method": r["heating_method"],
            "tool_surface_film": r["tool_surface_film"],
            "displacement_family": DISPLACEMENT_FAMILY.get(r["displacement_measurement"], "Other"),
            "load_cell_kN": load_cell_kN,
            "platen_effective_length_mm": float(r["effective_length_mm"]) if pd.notna(r["effective_length_mm"]) else np.nan,
        }
    return pd.DataFrame(rows.values())


def part_b_mixed_model(df, outliers_excluded=False):
    # Specimen-level mixed models (random intercept per institution) on
    # variables z-scored within GROUP_COLS. outliers_excluded only tags the
    # results; the caller passes the corresponding subset.
    d = df.copy()
    d["value_z"] = zscore_within_group(d, GROUP_COLS, "value")
    d["density_z"] = zscore_within_group(d, GROUP_COLS, "density")
    d["height_z"] = zscore_within_group(d, GROUP_COLS, "height")
    d["mass_z"] = zscore_within_group(d, GROUP_COLS, "mass")
    d = d.dropna(subset=["value_z", "density_z", "height_z"])

    def _fit(formula, data=None):
        data = d if data is None else data
        model = smf.mixedlm(formula, data=data, groups=data["institution"])
        fit = model.fit(reml=True, method="lbfgs", maxiter=500)
        return {
            "n_obs": len(data),
            "mass_z_coef": float(fit.params.get("mass_z", np.nan)),
            "mass_z_p": float(fit.pvalues.get("mass_z", np.nan)),
            "outliers_excluded": outliers_excluded,
            "density_z_coef": float(fit.params.get("density_z", np.nan)),
            "density_z_p": float(fit.pvalues.get("density_z", np.nan)),
            "height_z_coef": float(fit.params.get("height_z", np.nan)),
            "height_z_p": float(fit.pvalues.get("height_z", np.nan)),
            "issue_flag_coef": float(fit.params.get("issue_flag[T.True]", np.nan)),
            "issue_flag_p": float(fit.pvalues.get("issue_flag[T.True]", np.nan)),
            "converged": bool(fit.converged),
        }

    result_density_only = {"model": "density_only", **_fit("value_z ~ density_z + issue_flag")}
    result_height_only = {"model": "height_only", **_fit("value_z ~ height_z + issue_flag")}
    result_combined = {"model": "density_plus_height", **_fit("value_z ~ density_z + height_z + issue_flag")}

    # Initial specimen mass models, fitted on the subset with a recorded mass.
    dm = d.dropna(subset=["mass_z"])
    result_mass_only = {"model": "mass_only", **_fit("value_z ~ mass_z + issue_flag", dm)}
    result_mass_height = {"model": "mass_plus_height", **_fit("value_z ~ mass_z + height_z + issue_flag", dm)}
    result_mass_density = {"model": "mass_plus_density", **_fit("value_z ~ mass_z + density_z + issue_flag", dm)}
    mass_height_r, _ = stats.pearsonr(dm["mass_z"], dm["height_z"])
    mass_density_r, _ = stats.pearsonr(dm["mass_z"], dm["density_z"])

    dens_height_r, dens_height_p = stats.pearsonr(d["density_z"], d["height_z"])
    print(f"\ndensity_z vs height_z collinearity (outliers_excluded={outliers_excluded}): "
          f"Pearson r={dens_height_r:.3f}, p={dens_height_p:.4g}, n={len(d)}")

    results = [result_density_only, result_height_only, result_combined,
               result_mass_only, result_mass_height, result_mass_density]
    for r in results[3:]:
        r["mass_height_r"] = mass_height_r
        r["mass_density_r"] = mass_density_r
    for r in results:
        r["density_height_r"] = dens_height_r
        r["density_height_p"] = dens_height_p

    # Returns the density-only result dict, the full model comparison
    # list and the data frame used for fitting.
    return result_density_only, results, d


def height_by_closing_distance(d):
    rows, pair_rows, est = [], [], {}
    for cd, g in d.dropna(subset=["height_z", "value_z"]).groupby("closing_distance_mm"):
        r, p = stats.pearsonr(g["height_z"], g["value_z"])
        n = len(g)
        z = np.arctanh(r); se = 1 / np.sqrt(n - 3)
        lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
        est[cd] = (z, n)
        rows.append({"closing_distance_mm": cd, "n": n, "pearson_r": float(r), "ci95_lo": float(lo),
                     "ci95_hi": float(hi), "p_value": float(p)})
    cds = sorted(est)
    for i in range(len(cds)):
        for j in range(i + 1, len(cds)):
            (z1, n1), (z2, n2) = est[cds[i]], est[cds[j]]
            zdiff = (z1 - z2) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
            pair_rows.append({"comparison": f"{cds[i]:.0f} mm vs {cds[j]:.0f} mm", "z": float(zdiff),
                              "p_value": float(2 * stats.norm.sf(abs(zdiff)))})
    T = pd.DataFrame(rows)
    P = pd.DataFrame(pair_rows)
    print("\nHeight vs work per volume by closing distance (z-scored within cell):")
    print(T.round(4).to_string(index=False)); print(P.round(4).to_string(index=False))
    write_table(T, OUT_DIR / "10_height_wpv_by_closing_distance.csv")
    write_table(P, OUT_DIR / "10_height_wpv_by_closing_distance_fisher_tests.csv")
    return T, P


def plot_density_vs_value(d):
    # Sized for a half-textwidth inclusion; no title; rho/p/n annotation
    # in mathtext.
    fig_w, frac = 6, 0.5
    with plt.rc_context(ps.rc(fig_w, frac)):
        fig, ax = plt.subplots(figsize=(fig_w, 6.3))
        sub = d.dropna(subset=["density_z", "value_z"])
        ax.scatter(sub["density_z"], sub["value_z"], s=15, alpha=0.6)
        # headroom for the annotation
        ax.margins(y=0.14)
        rho, p = stats.spearmanr(sub["density_z"], sub["value_z"])
        ax.text(0.02, 0.98, f"{ps.rho_str(rho)}, {ps.p_str(p)}, {ps.n_str(len(sub))}",
                transform=ax.transAxes, va="top")
        ax.axhline(0, color="grey", linewidth=0.5)
        ax.axvline(0, color="grey", linewidth=0.5)
        ax.set_xlabel("initial density\n(z-scored within group)")
        ax.set_ylabel("work per volume\n(z-scored within group)")
        fig.tight_layout()
        out = PLOT_DIR / "density_vs_value_wpv.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out, rho, p


def plot_height_vs_value(d):
    # Same data frame and layout as plot_density_vs_value.
    fig_w, frac = 6, 0.5
    with plt.rc_context(ps.rc(fig_w, frac)):
        fig, ax = plt.subplots(figsize=(fig_w, 6.3))
        sub = d.dropna(subset=["height_z", "value_z"])
        ax.scatter(sub["height_z"], sub["value_z"], s=15, alpha=0.6, color="tab:orange")
        ax.margins(y=0.14)
        rho, p = stats.spearmanr(sub["height_z"], sub["value_z"])
        ax.text(0.02, 0.98, f"{ps.rho_str(rho)}, {ps.p_str(p)}, {ps.n_str(len(sub))}",
                transform=ax.transAxes, va="top")
        ax.axhline(0, color="grey", linewidth=0.5)
        ax.axvline(0, color="grey", linewidth=0.5)
        ax.set_xlabel("initial specimen height\n(z-scored within group)")
        ax.set_ylabel("work per volume\n(z-scored within group)")
        fig.tight_layout()
        out = PLOT_DIR / "height_vs_value_wpv.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out, rho, p


# Equipment figure: 2 x 2 grid, rows = platen
# effective length / load-cell capacity (log x), columns = mean Mandel h /
# mean Mandel k. BIAS_FIG_FRAC is the \\includegraphics width as a
# fraction of \\textwidth; the canvas is drawn at its print size so the
# in-figure text prints at (BIAS_FONT_SCALE x) the shared apparent size.
BIAS_FIG_FRAC = 0.8
BIAS_FONT_SCALE = 0.85


# One fixed colour per institution (Okabe-Ito based) for marker and label.
INST_COLORS = {
    "ECN": "#D55E00", "JKU": "#0072B2", "KIT": "#009E73", "KUL": "#CC79A7",
    "RISE": "#56B4E9", "TUM": "#8C6D00", "UOB": "#7B3294", "UTW": "#E69F00",
    "WMG": "#000000",
}


def _place_point_labels(ax, xs, ys, names, avoid):
    """Greedy label placement for a small scatter panel. For every point it
    tries 16 candidate offsets (8 directions x 2 distances), renders each
    candidate and takes the one with the least overlap with the already
    placed labels, all markers, the artists in `avoid` (panel title,
    statistics text) and the axes frame."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0
    marker_r = 4.5 * pt
    pix = ax.transData.transform(np.column_stack([xs, ys]))
    boxes = [a.get_window_extent(renderer).padded(6) for a in avoid]
    markers = [(x - marker_r, y - marker_r, x + marker_r, y + marker_r) for x, y in pix]
    axbox = ax.get_window_extent(renderer)
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]

    def overlap(b1, b2):
        w = min(b1[2], b2[2]) - max(b1[0], b2[0])
        h = min(b1[3], b2[3]) - max(b1[1], b2[1])
        return w * h if w > 0 and h > 0 else 0.0

    placed = []
    # most crowded points first (fewest free neighbours get first pick)
    order = sorted(range(len(xs)), key=lambda i: min(
        [np.hypot(*(pix[i] - pix[j])) for j in range(len(xs)) if j != i] or [1e9]))
    fs = plt.rcParams["font.size"] * 0.8
    for i in order:
        best = None
        for dist in (3, 6, 10):
            for dx, dy in dirs:
                ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
                va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
                t = ax.annotate(names[i], (xs[i], ys[i]), textcoords="offset points",
                                xytext=(dx * dist, dy * dist), ha=ha, va=va, fontsize=fs,
                                fontweight="bold")
                bb = t.get_window_extent(renderer)
                box = (bb.x0, bb.y0, bb.x1, bb.y1)
                pen = sum(overlap(box, (o.x0, o.y0, o.x1, o.y1)) for o in boxes) * 200
                pen += sum(overlap(box, m) for j, m in enumerate(markers)) * 3
                pen += sum(overlap(box, q) for q in placed) * 2
                inside = (box[0] >= axbox.x0 and box[2] <= axbox.x1
                          and box[1] >= axbox.y0 and box[3] <= axbox.y1)
                if not inside:
                    pen += 1e6
                pen += dist * 25.0  # strongly prefer the closer candidate
                # ownership: the label centre must be nearer to its own marker
                # than to any other marker, otherwise it reads as that one's
                cen = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                d_own = np.hypot(*(cen - pix[i]))
                d_oth = min([np.hypot(*(cen - pix[j])) for j in range(len(xs)) if j != i] or [1e9])
                if d_oth < d_own * 1.15:
                    pen += 4000
                t.remove()
                if best is None or pen < best[0]:
                    best = (pen, dx, dy, dist, ha, va, box)
        _, dx, dy, dist, ha, va, box = best
        col = INST_COLORS.get(names[i], "0.2")
        ax.annotate(names[i], (xs[i], ys[i]), textcoords="offset points",
                    xytext=(dx * dist, dy * dist), ha=ha, va=va, fontsize=fs,
                    fontweight="bold", color=col,
                    arrowprops=(dict(arrowstyle="-", lw=0.7, color=col, shrinkA=1, shrinkB=3)
                                if dist > 3 else None))
        placed.append(box)


def _draw_bias_panel(ax, table, x_col, x_label, metric, title, log_scale=False):
    cols = [INST_COLORS.get(n, "C0") for n in table["institution"]]
    ax.scatter(table[x_col], table[metric], s=34, c=cols, edgecolors="white",
               linewidths=0.6, zorder=3)
    ax.axhline(0 if metric == "mean_mandel_h" else 1, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel(x_label)
    if log_scale:
        ax.set_xscale("log")
        # fixed decade range so that 10^1, 10^2 and 10^3 are all labelled
        ax.set_xlim(10, 1000)
        ax.set_xticks([10, 100, 1000])
        ax.set_xticklabels([r"$10^{1}$", r"$10^{2}$", r"$10^{3}$"])
        ax.minorticks_off()
    rho, p = stats.spearmanr(table[x_col], table[metric])
    stat_text = ax.text(0.03, 0.03, f"{ps.rho_str(rho)}, {ps.p_str(p)}",
                        transform=ax.transAxes, va="bottom")
    title_text = ax.text(0.03, 0.97, title, transform=ax.transAxes, ha="left", va="top",
                         fontweight="bold")
    ax.margins(y=0.22) if log_scale else ax.margins(x=0.12, y=0.22)
    return stat_text, title_text


def plot_bias_vs_equipment(table, out_name="bias_precision_vs_equipment_wpv.png"):
    fig_w = BIAS_FIG_FRAC * ps.TEXTWIDTH_IN
    rc = ps.rc(fig_w, BIAS_FIG_FRAC)
    for k in ("font.size", "axes.labelsize", "axes.titlesize", "legend.fontsize",
              "xtick.labelsize", "ytick.labelsize"):
        rc[k] = rc[k] * BIAS_FONT_SCALE
    rows = [("platen_effective_length_mm", "platen effective length (mm)", False),
            ("load_cell_kN", "load-cell capacity (kN)", True)]
    cols = [("mean_mandel_h", "Mean Mandel $h$"), ("mean_mandel_k", "Mean Mandel $k$")]
    letters = iter("abcd")
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_w * 0.72))
        drawn = []
        for r, (x_col, x_label, log_scale) in enumerate(rows):
            for c, (metric, title) in enumerate(cols):
                ax = axes[r, c]
                avoid = _draw_bias_panel(ax, table, x_col, x_label, metric,
                                         f"({next(letters)}) {title}", log_scale)
                drawn.append((ax, x_col, metric, avoid))
        fig.tight_layout()
        # labels are placed after the layout is final (pixel geometry)
        for ax, x_col, metric, avoid in drawn:
            _place_point_labels(ax, table[x_col].values, table[metric].values,
                                list(table["institution"]), list(avoid))
        out = PLOT_DIR / out_name
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return out


def plot_h_k_bars(e691_results, label):
    materials = sorted(e691_results.keys())
    institutions = sorted({i for m in e691_results.values() if "per_lab" in m for i in m["per_lab"]})
    # Font size from the shared apparent-size formula, inclusion width
    # 0.95\textwidth.
    fig_w, frac = 13, 0.95
    fs, _tick_fs = ps.font_sizes(fig_w, frac)
    with plt.rc_context(ps.rc(fig_w, frac)):
        fig, axes = plt.subplots(1, 2, figsize=(fig_w, 5))
        width = 0.15
        x = np.arange(len(institutions))
        colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(materials)))
        for mi, mat in enumerate(materials):
            block = e691_results[mat]
            if "per_lab" not in block:
                continue
            h_vals = [block["h_i"].get(i, np.nan) for i in institutions]
            k_vals = [block["k_i"].get(i, np.nan) for i in institutions]
            h_flag = [block["h_flag"].get(i, False) for i in institutions]
            k_flag = [block["k_flag"].get(i, False) for i in institutions]
            bars_h = axes[0].bar(x + mi * width, h_vals, width, color=colors[mi], label=mat)
            for b, f in zip(bars_h, h_flag):
                if f:
                    b.set_color("red")
            bars_k = axes[1].bar(x + mi * width, k_vals, width, color=colors[mi], label=mat)
            for b, f in zip(bars_k, k_flag):
                if f:
                    b.set_color("red")
            # k_crit(N, p, n_i) per cell, drawn as a segment over that bar.
            N, p = block["N"], block["p"]
            for ii, inst in enumerate(institutions):
                lab = block["per_lab"].get(inst)
                if lab is None:
                    continue
                kc = k_critical_unbalanced(N, p, lab["n_i"])
                if kc is None:
                    continue
                xpos = x[ii] + mi * width
                axes[1].plot([xpos - width / 2, xpos + width / 2], [kc, kc],
                             color="black", linestyle="--", linewidth=1,
                             label="$k_{crit}$ (per cell)" if (mi == 0 and ii == 0) else None)
        # One pair of +-h_crit lines per distinct h_crit (p may differ
        # between materials).
        hcs = sorted({round(r["h_crit"], 4) for r in e691_results.values()
                      if r.get("h_crit") is not None})
        for hi, hc in enumerate(hcs):
            ls = "--" if hi == 0 else ":"
            axes[0].axhline(hc, color="black", linestyle=ls, linewidth=1)
            axes[0].axhline(-hc, color="black", linestyle=ls, linewidth=1)
        # one label for the pair of lines (the values are close together)
        if len(hcs) > 1:
            hc_txt = f"{hcs[0]:.2f}\u2013{hcs[-1]:.2f}"
        else:
            hc_txt = f"{hcs[0]:.2f}"
        axes[0].text(x[-1] + width * len(materials), hcs[-1], f"$h_{{crit}}={hc_txt}$  ",
                     ha="right", va="bottom", fontsize=fs * 0.7)
        axes[0].text(x[-1] + width * len(materials), -hcs[-1], f"$-h_{{crit}}={hc_txt}$  ",
                     ha="right", va="top", fontsize=fs * 0.7)
        # Headroom for the in-panel labels and h_crit annotations.
        for ax in axes:
            ax.margins(y=0.22)
        # In-panel labels (top centre) instead of titles.
        axes[0].text(0.5, 0.98, f"Mandel $h$ ({label})", transform=axes[0].transAxes,
                     ha="center", va="top", fontsize=fs * 0.8, fontweight="bold")
        axes[1].text(0.5, 0.98, f"Mandel $k$ ({label})", transform=axes[1].transAxes,
                     ha="center", va="top", fontsize=fs * 0.8, fontweight="bold")
        for ax in axes:
            ax.set_xticks(x + width * (len(materials) - 1) / 2)
            ax.set_xticklabels(institutions, rotation=30, ha="right")
        # Legend handles with each material's viridis colour (flagged bars
        # are drawn red).
        legend_handles = [Patch(color=colors[mi], label=mat) for mi, mat in enumerate(materials)]
        fig.legend(handles=legend_handles, fontsize=fs * 0.7, ncol=len(materials),
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False)
        fig.tight_layout()
        out = PLOT_DIR / f"hk_bars_wpv_{label}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out


def plot_variance_decomp(e691_results, label):
    materials = sorted(e691_results.keys())
    s_r2 = [e691_results[m]["s_r"] ** 2 for m in materials]
    s_L2 = [e691_results[m]["s_L"] ** 2 for m in materials]
    # Font size from the shared apparent-size formula, inclusion width
    # 0.425\textwidth; in-panel text instead of a title.
    fig_w, frac = 5.0, 0.425
    fs, _tick_fs = ps.font_sizes(fig_w, frac)
    with plt.rc_context(ps.rc(fig_w, frac)):
        fig, ax = plt.subplots(figsize=(fig_w, 4.75))
        # Black/white stacked bars; between-lab component hatched.
        ax.bar(materials, s_r2, width=0.55, label="within-lab (repeatability)",
               color="white", edgecolor="black", linewidth=1.0)
        ax.bar(materials, s_L2, width=0.55, bottom=s_r2, label="between-lab",
               color="white", edgecolor="black", linewidth=1.0, hatch="///")
        for i, m in enumerate(materials):
            pct = e691_results[m]["pct_between"]
            ax.text(i, s_r2[i] + s_L2[i], f"{pct:.0f}%", ha="center", va="bottom", fontsize=fs * 0.75)
        ax.set_ylabel("Variance\n(MJ/m$^3$)$^2$")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        # Top headroom for the in-panel label.
        ax.set_ylim(top=ax.get_ylim()[1] * 1.55)
        ax.text(0.02, 0.98, f"Variance decomp. ({label})",
                transform=ax.transAxes, ha="left", va="top", fontsize=fs * 0.7, fontweight="bold")
        ax.legend(fontsize=fs * 0.75, loc="upper center", bbox_to_anchor=(0.5, -0.42),
                  ncol=1, frameon=False, handlelength=1.4, handletextpad=0.5)
        fig.tight_layout()
        out = PLOT_DIR / f"variance_decomp_wpv_{label}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out


def plot_outlier_and_cv(inst_df):
    # Institutional outlier counts per institution; in-panel text instead
    # of a title.
    fig_w, frac = 8, 0.6
    with plt.rc_context(ps.rc(fig_w, frac)):
        fig, ax = plt.subplots(figsize=(fig_w, 6.5))
        counts = inst_df.groupby("institution")["n_outliers"].sum().sort_values(ascending=False)
        ax.bar(counts.index, counts.values, color="#4C72B0")
        ax.text(0.98, 0.95, "Institutional outlier counts\n(work per volume)",
                transform=ax.transAxes, ha="right", va="top", fontweight="bold")
        ax.set_ylabel("count")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        out = PLOT_DIR / "outlier_counts_wpv.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out


# =======================================================================
def load_virtual_dataframe():
    path = RESULTS_DIR / "09_virtual_experiments.csv"
    if not path.exists():
        print("  WARNING: 09_virtual_experiments.csv not found -- run stage 9 first. "
              "5mm/7mm strata will be real-data-only.")
        return pd.DataFrame(columns=["institution", "material_grade", "sample_size",
                                      "virtual_target_gap_mm", "virtual_work_per_volume_MJ_m3",
                                      "institution_has_real_data_at_this_depth"])
    v = pd.read_csv(path)
    v = v[~v["institution"].isin(EXCLUDED_INSTITUTIONS)]
    v["virtual_target_gap_mm"] = pd.to_numeric(v["virtual_target_gap_mm"], errors="coerce")
    v["institution_has_real_data_at_this_depth"] = v["institution_has_real_data_at_this_depth"].astype(bool)
    return v


def paired_cross_depth_comparison(depth_tables, sample_size):
    """Paired comparison of h_i/k_i across the closing-distance strata,
    over the institution x material cells present at all depths: Friedman
    test on h_i, Brown-Forsythe (Levene, median-centred) test on k_i.
    Writes 10_paired_cross_depth_<sample_size>_cells.csv; returns a
    summary dict."""
    depths = sorted(depth_tables.keys())
    per_lab_by_depth = {}
    for d in depths:
        results, _ = depth_tables[d]
        rows = []
        for mat, block in results.items():
            if "per_lab" not in block:
                continue
            for inst in block["per_lab"]:
                rows.append({
                    "institution": inst, "material_grade": mat,
                    "h_i": block["h_i"][inst], "k_i": block["k_i"][inst],
                })
        per_lab_by_depth[d] = pd.DataFrame(rows)

    merged = per_lab_by_depth[depths[0]][["institution", "material_grade", "h_i", "k_i"]].rename(
        columns={"h_i": f"h_{depths[0]:.0f}mm", "k_i": f"k_{depths[0]:.0f}mm"})
    for d in depths[1:]:
        merged = merged.merge(
            per_lab_by_depth[d][["institution", "material_grade", "h_i", "k_i"]].rename(
                columns={"h_i": f"h_{d:.0f}mm", "k_i": f"k_{d:.0f}mm"}),
            on=["institution", "material_grade"], how="inner")

    h_cols = [f"h_{d:.0f}mm" for d in depths]
    k_cols = [f"k_{d:.0f}mm" for d in depths]
    n_blocks = len(merged)
    print(f"\n[{sample_size}] paired cross-depth comparison: {n_blocks} institution x material "
          f"cells with h_i/k_i at all {len(depths)} depths ({', '.join(f'{d:.0f}mm' for d in depths)})")
    out = {"sample_size": sample_size, "n_blocks": n_blocks, "depths": ",".join(f"{d:.0f}mm" for d in depths)}
    if n_blocks >= 3:
        h_stat, h_p = stats.friedmanchisquare(*[merged[c].values for c in h_cols])
        print(f"  Friedman test on h_i across depths (location): chi2={h_stat:.3f}, p={h_p:.4f}")
        out["friedman_h_stat"] = float(h_stat)
        out["friedman_h_p"] = float(h_p)
        # Brown-Forsythe on k_i, depths treated as independent groups.
        k_stat, k_p = stats.levene(*[merged[c].values for c in k_cols], center="median")
        print(f"  Brown-Forsythe (Levene, median-centered) on k_i across depths (spread): "
              f"F={k_stat:.3f}, p={k_p:.4f}")
        out["brown_forsythe_k_stat"] = float(k_stat)
        out["brown_forsythe_k_p"] = float(k_p)
    else:
        print("  Too few paired cells (<3) -- tests skipped.")
        out["friedman_h_stat"] = out["friedman_h_p"] = None
        out["brown_forsythe_k_stat"] = out["brown_forsythe_k_p"] = None
    write_table(merged, OUT_DIR / f"10_paired_cross_depth_{sample_size}_cells.csv")
    return out


def main():
    self_test()
    df = load_dataframe()
    virtual_df = load_virtual_dataframe()

    df, inst_df, glob_df = run_outliers_and_groupstats(df)

    # ---- per-closing-distance stratified E691 tables ----
    # 3mm: real data only. 5mm/7mm: real data augmented with virtual
    # work-per-volume (stage 9).
    e691_50_by_depth = {}
    e691_50_by_depth[3.0] = e691_for_sample_size(df, "50x50", "headline_50x50_3mm", closing_distance_mm=3.0)
    for d in (5.0, 7.0):
        (results, csv_df), n_real, n_virt = e691_augmented_with_virtual(
            df, virtual_df, "50x50", d, f"supplementary_50x50_{d:.0f}mm_augmented")
        e691_50_by_depth[d] = (results, csv_df)

    e691_100_by_depth = {}
    e691_100_by_depth[3.0] = e691_for_sample_size(df, "100x100", "secondary_100x100_3mm", closing_distance_mm=3.0)
    for d in (5.0, 7.0):
        (results, csv_df), n_real, n_virt = e691_augmented_with_virtual(
            df, virtual_df, "100x100", d, f"supplementary_100x100_{d:.0f}mm_augmented")
        e691_100_by_depth[d] = (results, csv_df)

    # 3mm tables, used by the figures below.
    e691_50, csv_50 = e691_50_by_depth[3.0]
    e691_100, csv_100 = e691_100_by_depth[3.0]

    # Sensitivity: the 100x100 mm / 3 mm E691 table with the KUL 100x100 mm
    # data included.
    df_kul = load_dataframe(keep_kul_100=True)
    _, csv_100_kul = e691_for_sample_size(df_kul, "100x100", "sensitivity_100x100_3mm_with_KUL", closing_distance_mm=3.0)
    print(f"\n100x100/3mm between-laboratory share, mean over materials: with KUL {csv_100_kul['pct_between'].mean():.1f}%, "
          f"without KUL {csv_100['pct_between'].mean():.1f}%")
    del df_kul

    paired_50 = paired_cross_depth_comparison(e691_50_by_depth, "50x50")
    paired_100 = paired_cross_depth_comparison(e691_100_by_depth, "100x100")
    write_table(pd.DataFrame([paired_50, paired_100]), OUT_DIR / "10_paired_cross_depth_comparison.csv")

    # Sequence drift -- both specimen sizes (institution x material x
    # sample_size groups).
    clean_mask = ~(df["institutional_outlier"] | df["global_outlier"])
    all_tier1, all_tier2 = [], []
    for label, mask in [("all_data", pd.Series(True, index=df.index)),
                         ("excl_outliers", clean_mask)]:
        sub = df[mask]
        t1 = tier1_analysis(sub, label)
        print(f"\nTier1 [{label}]: {len(t1)} groups, "
              f"raw p<0.05: {(t1['spearman_p'] < 0.05).sum()}, "
              f"FDR p<0.05: {(t1['spearman_p_fdr'] < 0.05).sum()}")
        sig = t1[t1["spearman_p_fdr"] < 0.05]
        if len(sig):
            print(sig[["institution", "material_grade", "n", "spearman_rho", "spearman_p", "spearman_p_fdr"]].to_string(index=False))
        all_tier1.append(t1)
        plot_tier1_heatmap(t1, label)

        t2 = tier2_analysis(sub, label)
        print(f"Tier2 [{label}]: {t2}")
        all_tier2.append(t2)

    write_table(pd.concat(all_tier1, ignore_index=True), OUT_DIR / "10_sequence_tier1.csv")
    write_table(pd.DataFrame(all_tier2), OUT_DIR / "10_sequence_tier2.csv")

    # Per-institution mean Spearman rho over Tier-1 groups
    t1_all = all_tier1[0]
    print("\nPer-institution mean Spearman rho (all_data, Tier1 groups):")
    print(t1_all.groupby("institution")["spearman_rho"].mean().sort_values())
    inst_means = []
    for lab, t1 in zip(["all_data", "excl_outliers"], all_tier1):
        g = t1.groupby("institution")["spearman_rho"].agg(["mean", "size"]).reset_index()
        g.columns = ["institution", "mean_spearman_rho", "n_cells"]
        g.insert(0, "dataset", lab)
        inst_means.append(g)
    write_table(pd.concat(inst_means, ignore_index=True), OUT_DIR / "10_sequence_tier1_institution_means.csv")

    # Covariates
    attr_table = build_institution_attribute_table(df)
    bias_prec = mean_mandel_per_institution(df)
    table = attr_table.set_index("institution").join(bias_prec).reset_index()
    write_table(table, OUT_DIR / "10_institution_attributes_bias_precision.csv")
    print("\nInstitution attribute / bias-precision table:")
    print(table.to_string(index=False))

    spearman_rows = []
    for attr in ["load_cell_kN", "platen_effective_length_mm"]:
        rho, p = stats.spearmanr(table[attr], table["mean_mandel_h"])
        rho2, p2 = stats.spearmanr(table[attr], table["mean_mandel_k"])
        print(f"{attr}: mean h rho={rho:.2f} p={p:.2f} | mean k rho={rho2:.2f} p={p2:.2f}")
        n_pairs = int(table[attr].notna().sum())
        for metric, r_, p_ in (("mean_mandel_h", rho, p), ("mean_mandel_k", rho2, p2)):
            spearman_rows.append({"attribute": attr, "metric": metric, "n_institutions": n_pairs,
                                  "spearman_rho": float(r_), "p_value": float(p_)})
    write_table(pd.DataFrame(spearman_rows), OUT_DIR / "10_attribute_spearman.csv")

    # Categorical attributes (machine type, heating method, tool-surface film, displacement family):
    # descriptive group summary of the institutions' mean Mandel h and k (no test).
    group_rows = []
    for attr in ["machine_type", "heating_method", "tool_surface_film", "displacement_family"]:
        # level = text before " (" (model name in parentheses dropped)
        levels = table[attr].fillna("not recorded").astype(str).str.split(" (", regex=False).str[0]
        for level, g in table.groupby(levels):
            group_rows.append({
                "attribute": attr, "level": level, "n_institutions": len(g),
                "institutions": ",".join(sorted(g["institution"])),
                "mean_h_of_group": g["mean_mandel_h"].mean(), "min_mean_h": g["mean_mandel_h"].min(),
                "max_mean_h": g["mean_mandel_h"].max(),
                "mean_k_of_group": g["mean_mandel_k"].mean(), "min_mean_k": g["mean_mandel_k"].min(),
                "max_mean_k": g["mean_mandel_k"].max()})
    groups = pd.DataFrame(group_rows)
    write_table(groups, OUT_DIR / "10_institution_attribute_groups.csv")

    # Power of a two-sided correlation test at alpha = 0.05 for an assumed true |rho| = 0.6 with the
    # number of institutions that have a mean h/k, and the number of institutions needed for 80 % power
    # (Fisher z approximation).
    n_inst = int(table["mean_mandel_h"].notna().sum())
    z_a, z_b = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
    power_rows = []
    for rho_true in (0.6,):
        zr = np.arctanh(rho_true)
        power = stats.norm.cdf(zr * np.sqrt(n_inst - 3) - z_a) + stats.norm.cdf(-zr * np.sqrt(n_inst - 3) - z_a)
        n80 = ((z_a + z_b) / zr) ** 2 + 3
        power_rows.append({"assumed_abs_rho": rho_true, "n_institutions": n_inst, "alpha_two_sided": 0.05,
                           "power_fisher_z": power, "n_for_80pct_power_exact": n80,
                           "n_for_80pct_power": int(np.ceil(n80))})
    write_table(pd.DataFrame(power_rows), OUT_DIR / "10_attribute_power.csv")
    print("Attribute-comparison sensitivity:", power_rows)
    print("\nCategorical attributes vs mean Mandel h / k (descriptive):")
    print(groups.round(2).to_string(index=False))

    # Specimen-level mixed models, on the full dataset and with
    # institutional outliers excluded.
    mixed_result, mixed_results_all, d_z = part_b_mixed_model(df, outliers_excluded=False)
    mixed_result_excl, mixed_results_all_excl, d_z_excl = part_b_mixed_model(
        df[clean_mask], outliers_excluded=True)
    print("\nPart B mixed model (value_z ~ density_z + issue_flag, random intercept institution):")
    print(mixed_result)
    write_table(pd.DataFrame([mixed_result, mixed_result_excl]),
                OUT_DIR / "10_specimen_level_mixed_model.csv")
    print("\nPart B height/density comparison (density-only, height-only, density+height; "
          "random intercept institution), full dataset:")
    for r in mixed_results_all:
        print(f"  {r['model']}: density_z={r['density_z_coef']:.3f} (p={r['density_z_p']:.4g}), "
              f"height_z={r['height_z_coef']:.3f} (p={r['height_z_p']:.4g}), "
              f"mass_z={r['mass_z_coef']:.3f} (p={r['mass_z_p']:.4g}), n={r['n_obs']}")
    print("Part B height/density comparison, institutional outliers excluded:")
    for r in mixed_results_all_excl:
        print(f"  {r['model']}: density_z={r['density_z_coef']:.3f} (p={r['density_z_p']:.4g}), "
              f"height_z={r['height_z_coef']:.3f} (p={r['height_z_p']:.4g}), "
              f"mass_z={r['mass_z_coef']:.3f} (p={r['mass_z_p']:.4g}), n={r['n_obs']}")
    write_table(pd.DataFrame(mixed_results_all + mixed_results_all_excl),
                OUT_DIR / "10_specimen_level_height_density_models.csv")

    # Height vs work per volume by closing distance (both z-scored within
    # cell): Pearson r with Fisher-z 95 % interval per closing distance, and
    # pairwise Fisher r-to-z comparisons between closing distances.
    height_by_closing_distance(d_z)

    # issue flag vs outlier crosstab
    ct = pd.crosstab(df["issue_flag"], df["institutional_outlier"] | df["global_outlier"])
    print("\nissue_flag vs any-outlier crosstab:")
    print(ct)

    # Figures
    plot_h_k_bars(e691_50, "50x50")
    plot_h_k_bars(e691_100, "100x100")
    plot_variance_decomp(e691_50, "50x50")
    plot_outlier_and_cv(inst_df)
    out, rho, p = plot_density_vs_value(d_z)
    print(f"\ndensity_vs_value plot: rho={rho:.3f} p={p:.4f}")
    out_h, rho_h, p_h = plot_height_vs_value(d_z)
    print(f"height_vs_value plot: rho={rho_h:.3f} p={p_h:.4g}")
    plot_bias_vs_equipment(table)

    print("\nDone. All outputs in", OUT_DIR)


if __name__ == "__main__":
    main()
