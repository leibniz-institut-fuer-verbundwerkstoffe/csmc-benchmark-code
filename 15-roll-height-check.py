"""
15-roll-height-check.py

Purpose
-------
Tests whether material roll is associated with initial specimen height,
and whether a roll group's mean height offset is correlated with its mean
work-per-volume offset (roll groups as in 12-roll-homogeneity-check.py).

Method
------
Both checks use the headline 50x50mm/3mm stratum without
EXCLUDED_INSTITUTIONS, as in 12-roll-homogeneity-check.py.

1. Specimen level: one-way permutation ANOVA (eta-squared) of height on
   material roll, per material and pooled (height z-scored within
   material for the pooled test; pooled p also with labels permuted
   within material), with every specimen as a unit. N_PERMUTATIONS
   permutations, seed RNG_SEED.

2. Roll-group level: institution mean height and institution work per
   volume (x_bar_i from the stage 10 headline table), each z-scored
   within material across institutions; Pearson r of height_z vs. wpv_z
   across institution x material cells and across roll-group averages.

Descriptive tables: height by material x roll, and mean height per
institution.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/05_specimens_with_work.csv
    results/03_specimens_clustering.csv
    results/10_e691_headline_50x50_3mm_per_lab.csv  (stage 10 output)
Output:
    figures/roll_height_boxplot.png
    results/15_roll_height_check.csv          (per-material and pooled eta^2/p, height~roll)
    results/15_roll_group_height_vs_wpv.csv   (roll-group-level height_z vs wpv_z, for the correlation)
    results/15_roll_height_descriptive.csv    (mean/variance/SD of height by material x roll,
                                        headline 50x50mm/3mm stratum, IVW excluded)
    results/15_institution_height_summary.csv (mean/SD of height by institution, split by
                                        sample_size, all real specimens, IVW included)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from _log import log
from _paths import PLOT_DIR, RESULTS_DIR
from _tables import write_table
import _plotstyle as ps

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MATERIALS = ["CF4012K", "CF5012K", "CF503K", "CF5050K", "CF6012K"]
EXCLUDED_INSTITUTIONS = {"IVW"}
N_PERMUTATIONS = 100_000
RNG_SEED = 20260908


def eta_squared(values, labels):
    values = np.asarray(values, dtype=float)
    grand_mean = values.mean()
    ss_total = float(np.sum((values - grand_mean) ** 2))
    if ss_total == 0:
        return 0.0
    ss_within = 0.0
    for lab in set(labels):
        mask = [l == lab for l in labels]
        group_vals = values[np.array(mask)]
        ss_within += float(np.sum((group_vals - group_vals.mean()) ** 2))
    ss_between = ss_total - ss_within
    return ss_between / ss_total


def permutation_test(values, labels, n_perm=N_PERMUTATIONS, rng=None):
    rng = rng or np.random.default_rng(RNG_SEED)
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    observed = eta_squared(values, labels)
    count_ge = 0
    for _ in range(n_perm):
        perm_labels = rng.permutation(labels)
        if eta_squared(values, perm_labels) >= observed - 1e-12:
            count_ge += 1
    p = (count_ge + 1) / (n_perm + 1)
    return observed, p


def permutation_test_within_strata(values, labels, strata, n_perm=N_PERMUTATIONS, rng=None):
    """As permutation_test, but the labels are permuted within each stratum
    (here: material). Used for the pooled test, alongside the unstratified p."""
    rng = rng or np.random.default_rng(RNG_SEED)
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    strata = np.asarray(strata)
    observed = eta_squared(values, labels)
    idx_by_stratum = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    count_ge = 0
    perm_labels = labels.copy()
    for _ in range(n_perm):
        for idx in idx_by_stratum:
            perm_labels[idx] = labels[rng.permutation(idx)]
        if eta_squared(values, perm_labels) >= observed - 1e-12:
            count_ge += 1
    return observed, (count_ge + 1) / (n_perm + 1)


def build_institution_height_summary():
    """Mean and SD of initial specimen height per institution and
    sample_size, over all real specimens with a valid work-per-volume value
    (all strata). EXCLUDED_INSTITUTIONS is not applied here (IVW included).
    """
    raw = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv", dtype={"test_id": str})
    raw = raw[raw["work_per_volume_MJ_m3"].notna() & (raw["work_per_volume_MJ_m3"] != "")]
    raw["height"] = pd.to_numeric(raw["specimen_height_mm"], errors="coerce")
    raw = raw.dropna(subset=["height"])

    rows = []
    for inst, g in raw.groupby("institution"):
        row = {"institution": inst}
        for size in ["50x50", "100x100"]:
            h = g.loc[g["sample_size"] == size, "height"].values.astype(float)
            if len(h) == 0:
                row[f"n_{size}"] = 0
                row[f"mean_height_mm_{size}"] = np.nan
                row[f"std_height_mm_{size}"] = np.nan
            else:
                row[f"n_{size}"] = len(h)
                row[f"mean_height_mm_{size}"] = float(h.mean())
                row[f"std_height_mm_{size}"] = float(h.std(ddof=1)) if len(h) > 1 else 0.0
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("institution").reset_index(drop=True)
    write_table(out, RESULTS_DIR / "15_institution_height_summary.csv")
    print("\nAverage initial specimen height by institution (all real specimens, IVW included):")
    print(out.to_string(index=False))
    return out


def main():
    df = pd.read_csv(RESULTS_DIR / "03_specimens_clustering.csv", dtype={"test_id": str})
    df = df[~df["institution"].isin(EXCLUDED_INSTITUTIONS)]
    df = df[(df["sample_size"] == "50x50") & (pd.to_numeric(df["tool_closing_distance_mm"], errors="coerce") == 3)]
    df["height"] = pd.to_numeric(df["specimen_height_mm"], errors="coerce")
    df = df.dropna(subset=["height", "material_roll_id"])
    print(f"{len(df)} specimens (headline 50x50mm/3mm stratum, IVW excluded) across "
          f"{df['institution'].nunique()} institutions")

    inst_height_table = build_institution_height_summary()

    # ---- Check 1: specimen-level height ~ roll, per material + pooled ----
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    pooled_vals, pooled_labels, pooled_strata = [], [], []
    for material in MATERIALS:
        sub = df[df["material_grade"] == material].copy()
        if sub.empty:
            continue
        h = sub["height"].values.astype(float)
        h_z = (h - h.mean()) / h.std(ddof=1) if h.std(ddof=1) > 0 else h - h.mean()
        rolls = sub["material_roll_id"].values
        roll_counts = sub["material_roll_id"].value_counts().to_dict()
        eta2, p = permutation_test(h, rolls, rng=rng)
        rows.append({
            "material_grade": material, "n_specimens": len(sub),
            "n_roll_groups": sub["material_roll_id"].nunique(),
            "roll_group_sizes": ";".join(f"{k}:{v}" for k, v in sorted(roll_counts.items())),
            "eta_squared": eta2, "permutation_p": p,
        })
        pooled_vals.extend(h_z.tolist())
        pooled_labels.extend([f"{material}:{r}" for r in rolls])
        pooled_strata.extend([material] * len(rolls))
        print(f"{material}: n={len(sub)}, roll groups={roll_counts}, "
              f"height eta^2={eta2:.4f}, p={p:.4f}")

    pooled_eta2, pooled_p = permutation_test(pooled_vals, pooled_labels, rng=rng)
    _, pooled_p_strat = permutation_test_within_strata(pooled_vals, pooled_labels, pooled_strata, rng=rng)
    for r in rows:
        r["permutation_p_within_material"] = r["permutation_p"]  # one material: identical null
    rows.append({
        "material_grade": "POOLED", "n_specimens": len(pooled_vals),
        "n_roll_groups": len(set(pooled_labels)), "roll_group_sizes": "",
        "eta_squared": pooled_eta2, "permutation_p": pooled_p,
        "permutation_p_within_material": pooled_p_strat,
    })
    print(f"\nPOOLED: n={len(pooled_vals)}, height eta^2={pooled_eta2:.4f}, p={pooled_p:.4f}")
    write_table(pd.DataFrame(rows), RESULTS_DIR / "15_roll_height_check.csv")

    # ---- Descriptive table: mean/variance/SD of height by material x roll ----
    desc_rows = []
    for material in MATERIALS:
        sub = df[df["material_grade"] == material]
        if sub.empty:
            continue
        for roll, g in sub.groupby("material_roll_id"):
            h = g["height"].values.astype(float)
            desc_rows.append({
                "material_grade": material, "roll_id": roll, "n": len(h),
                "mean_height_mm": float(h.mean()),
                "std_height_mm": float(h.std(ddof=1)) if len(h) > 1 else 0.0,
                "variance_height_mm2": float(h.var(ddof=1)) if len(h) > 1 else 0.0,
                "min_height_mm": float(h.min()), "max_height_mm": float(h.max()),
            })
    desc_df = pd.DataFrame(desc_rows)
    write_table(desc_df, RESULTS_DIR / "15_roll_height_descriptive.csv")
    print("\nMean/variance of initial specimen height by material x roll "
          "(headline 50x50mm/3mm stratum, IVW excluded):")
    print(desc_df.to_string(index=False))

    # ---- Check 2: roll-group-level height_z vs work-per-volume_z ----
    perlab = pd.read_csv(RESULTS_DIR / "10_e691_headline_50x50_3mm_per_lab.csv")
    perlab = perlab[~perlab["institution"].isin(EXCLUDED_INSTITUTIONS)]
    group_rows = []
    for material in MATERIALS:
        h_sub = df[df["material_grade"] == material]
        if h_sub.empty:
            continue
        inst_height = h_sub.groupby("institution")["height"].mean()
        h_all = inst_height.values
        h_mean, h_std = h_all.mean(), h_all.std(ddof=1)
        inst_height_z = (inst_height - h_mean) / h_std if h_std > 0 else inst_height - h_mean

        inst_roll = h_sub.groupby("institution")["material_roll_id"].first()

        wpv_sub = perlab[perlab["material"] == material].set_index("institution")["x_bar_i"]
        w_mean, w_std = wpv_sub.mean(), wpv_sub.std(ddof=1)
        wpv_z = (wpv_sub - w_mean) / w_std if w_std > 0 else wpv_sub - w_mean

        for inst in inst_height.index:
            if inst not in wpv_z.index:
                continue
            group_rows.append({
                "material_grade": material, "institution": inst,
                "roll_id": inst_roll.get(inst, ""),
                "height_z": inst_height_z.get(inst, np.nan),
                "wpv_z": wpv_z.get(inst, np.nan),
            })

    gdf = pd.DataFrame(group_rows).dropna(subset=["height_z", "wpv_z"])
    write_table(gdf, RESULTS_DIR / "15_roll_group_height_vs_wpv.csv")
    r = gdf["height_z"].corr(gdf["wpv_z"])
    from scipy import stats as sstats
    r_val, p_val = sstats.pearsonr(gdf["height_z"], gdf["wpv_z"])
    print(f"\nAcross {len(gdf)} institution x material cells (headline 50x50mm/3mm): "
          f"Pearson r(height_z, wpv_z) = {r_val:.3f}, p = {p_val:.4f}")

    # Roll-group-averaged version (average institution-level z-scores within each roll group)
    roll_group_avg = gdf.groupby(["material_grade", "roll_id"]).agg(
        height_z_mean=("height_z", "mean"), wpv_z_mean=("wpv_z", "mean"), n=("height_z", "size")
    ).reset_index()
    r2, p2 = sstats.pearsonr(roll_group_avg["height_z_mean"], roll_group_avg["wpv_z_mean"])
    print(f"Across {len(roll_group_avg)} material x roll-group cells (institution values averaged "
          f"within roll group first): Pearson r = {r2:.3f}, p = {p2:.4f}")

    # ---- Plot: box + strip plot of height by roll group, one panel per material ----
    # Font sizes from the shared apparent-size formula (\textwidth, 5 in
    # per panel), scaled by _FONT_SCALE; material as in-panel label.
    fig_w, frac = 5 * len(MATERIALS), 1.0
    rc_dict = ps.rc(fig_w, frac)
    _FONT_SCALE = 0.82
    for _k in ("font.size", "axes.labelsize", "axes.titlesize", "legend.fontsize",
               "xtick.labelsize", "ytick.labelsize"):
        rc_dict[_k] = rc_dict[_k] * _FONT_SCALE
    with plt.rc_context(rc_dict):
        # Figure height 7.5 in x 1.25, with room for the vertical x-tick labels.
        fig, axes = plt.subplots(1, len(MATERIALS), figsize=(fig_w, 7.5 * 1.25), sharey=True)
        rng_plot = np.random.default_rng(RNG_SEED)
        # Line widths, box width and marker sizes above matplotlib defaults.
        box_style = dict(
            boxprops=dict(linewidth=1.8),
            whiskerprops=dict(linewidth=1.8),
            capprops=dict(linewidth=1.8),
            medianprops=dict(linewidth=2.2),
            flierprops=dict(marker="o", markersize=9),
        )
        for ax, material in zip(axes, MATERIALS):
            sub = df[df["material_grade"] == material]
            rolls = sorted(sub["material_roll_id"].unique())
            positions = np.arange(len(rolls))
            data_by_roll = [sub.loc[sub["material_roll_id"] == r, "height"].values for r in rolls]
            bp = ax.boxplot(data_by_roll, positions=positions, widths=0.65, showmeans=True,
                             patch_artist=True, **box_style)
            for patch in bp["boxes"]:
                patch.set_facecolor("tab:blue")
                patch.set_alpha(0.35)
            for pos, vals in zip(positions, data_by_roll):
                jitter = rng_plot.uniform(-0.12, 0.12, size=len(vals))
                ax.scatter(pos + jitter, vals, s=32, color="tab:blue", alpha=0.7, zorder=3)
            ax.set_xticks(positions)
            ax.set_xticklabels(rolls, rotation=90, ha="center")
            # Headroom for the in-panel material label.
            ax.margins(y=0.3)
            ax.text(0.5, 0.98, material, transform=ax.transAxes, ha="center", va="top",
                    fontweight="bold")
            ax.set_xlabel("material roll")
        axes[0].set_ylabel("initial specimen\nheight (mm)")
        fig.tight_layout()
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PLOT_DIR / "roll_height_boxplot.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"\nWrote {out_path}")

    log(
        "15-roll-height-check: tested whether material roll confounds with "
        "initial specimen height -- specimen-level pooled eta^2=%.3f (p=%.3f); "
        "roll-group-level height_z vs wpv_z Pearson r=%.3f (p=%.3f, n=%d cells). "
        "-> results/15_roll_height_check.csv, results/15_roll_group_height_vs_wpv.csv, figures/roll_height_boxplot.png."
        % (pooled_eta2, pooled_p, r_val, p_val, len(gdf))
    )


if __name__ == "__main__":
    main()
