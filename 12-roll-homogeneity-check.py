"""
12-roll-homogeneity-check.py

Purpose
-------
Tests whether institutions sharing a physical material roll agree with
each other on work per volume more than institutions on different rolls.
The roll id per institution x material_grade comes from
03-merge-clustering-metadata.py (ROLL_ID_LOOKUP).

Method
------
Unit of analysis: each institution's cell mean x_bar_i of the shared
3 mm / 50 x 50 mm condition. Statistic: eta-squared of the roll grouping
(one-way ANOVA), with a permutation p-value (N_PERMUTATIONS label
permutations, seed RNG_SEED, add-one correction). Computed per material
and pooled across all materials; for pooling, the institution means are
z-scored within material. The pooled test is also reported with labels
permuted within material. IVW is left out (selection as in the article).

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/03_specimens_clustering.csv        (institution x material_grade -> material_roll_id)
    results/10_e691_headline_50x50_3mm_per_lab.csv   (institution x material_grade -> x_bar_i, the headline per-lab means, shared 3mm/50x50mm condition)
Output:
    results/12_roll_homogeneity.csv
"""
import csv

import numpy as np

from _log import log
from _paths import RESULTS_DIR
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CLUSTERING_FILE = RESULTS_DIR / "03_specimens_clustering.csv"
PERLAB_FILE = RESULTS_DIR / "10_e691_headline_50x50_3mm_per_lab.csv"
OUT_FILE = RESULTS_DIR / "12_roll_homogeneity.csv"

EXCLUDED_INSTITUTIONS = {"IVW"}
N_PERMUTATIONS = 100_000
RNG_SEED = 20260907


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
    p = (count_ge + 1) / (n_perm + 1)  # add-one continuity correction
    return observed, p


def permutation_test_within_strata(values, labels, strata, n_perm=N_PERMUTATIONS, rng=None):
    """As permutation_test, but the labels are permuted within each stratum
    (here: within material). Used for the pooled test; the unstratified p is
    reported alongside."""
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


def main():
    with open(CLUSTERING_FILE, "r", encoding="utf-8") as f:
        roll_lookup = {}
        for r in csv.DictReader(f):
            key = (r["institution"], r["material_grade"])
            if r.get("material_roll_id"):
                roll_lookup[key] = r["material_roll_id"]

    with open(PERLAB_FILE, "r", encoding="utf-8") as f:
        per_lab = [r for r in csv.DictReader(f) if r["institution"] not in EXCLUDED_INSTITUTIONS]

    for r in per_lab:
        r["material_roll_id"] = roll_lookup.get((r["institution"], r["material"]), "")
    missing = [r for r in per_lab if not r["material_roll_id"]]
    if missing:
        print(f"WARNING: {len(missing)} per-lab rows have no roll id: "
              f"{[(r['institution'], r['material']) for r in missing]}")

    rng = np.random.default_rng(RNG_SEED)
    out_rows = []
    pooled_values = []
    pooled_labels = []
    pooled_strata = []

    print("=" * 78)
    print("Roll-homogeneity check (permutation eta-squared, shared 3mm/50x50mm "
          "condition, IVW excluded, N=%d permutations/material)" % N_PERMUTATIONS)
    print("=" * 78)

    for material in sorted(set(r["material"] for r in per_lab)):
        rows = [r for r in per_lab if r["material"] == material]
        values = np.array([float(r["x_bar_i"]) for r in rows])
        labels = [r["material_roll_id"] for r in rows]
        roll_group_sizes = {lab: labels.count(lab) for lab in set(labels)}
        observed, p = permutation_test(values, labels, rng=rng)

        z = (values - values.mean()) / values.std(ddof=0) if values.std(ddof=0) > 0 else values * 0
        pooled_values.extend(z.tolist())
        pooled_labels.extend(labels)
        pooled_strata.extend([material] * len(labels))

        print(f"\n{material}: p={len(rows)} institutions, roll groups {roll_group_sizes}")
        print(f"  eta^2 (variance in institution means 'explained' by shared roll) = {observed:.4f}")
        print(f"  permutation p-value = {p:.4f}")

        out_rows.append({
            "material_grade": material,
            "n_institutions": len(rows),
            "n_roll_groups": len(roll_group_sizes),
            "roll_group_sizes": ";".join(f"{k}:{v}" for k, v in sorted(roll_group_sizes.items())),
            "eta_squared": observed,
            "permutation_p": p,
        })

    observed_pooled, p_pooled = permutation_test(pooled_values, pooled_labels, rng=rng)
    _, p_pooled_strat = permutation_test_within_strata(pooled_values, pooled_labels, pooled_strata, rng=rng)
    print(f"  permutation p-value, labels permuted within material = {p_pooled_strat:.4f}")
    print(f"\nPOOLED (institution means z-scored within material, n={len(pooled_values)} "
          f"institution x material cells across {len(set(r['material'] for r in per_lab))} materials):")
    print(f"  eta^2 = {observed_pooled:.4f}")
    print(f"  permutation p-value = {p_pooled:.4f}")

    out_rows.append({
        "material_grade": "POOLED",
        "n_institutions": len(pooled_values),
        "n_roll_groups": len(set(pooled_labels)),
        "roll_group_sizes": "",
        "eta_squared": observed_pooled,
        "permutation_p": p_pooled,
        "permutation_p_within_material": p_pooled_strat,
    })
    for r in out_rows[:-1]:
        r["permutation_p_within_material"] = r["permutation_p"]  # one material: identical null

    write_rows(out_rows, ["material_grade", "n_institutions", "n_roll_groups",
                           "roll_group_sizes", "eta_squared", "permutation_p",
                           "permutation_p_within_material"], OUT_FILE)
    print(f"\nWritten to: {OUT_FILE} (+ .xlsx twin)")

    log(
        "12-roll-homogeneity-check: permutation eta-squared test of whether "
        "institutions sharing a material roll agree more than institutions on "
        "different rolls, per "
        "material and pooled (z-scored within material). Pooled eta^2=%.4f, "
        "p=%.4f, n=%d institution x material cells. -> %s."
        % (observed_pooled, p_pooled, len(pooled_values), OUT_FILE.name)
    )


if __name__ == "__main__":
    main()
