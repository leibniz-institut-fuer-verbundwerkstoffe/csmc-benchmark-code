"""
09-virtual-experiments-closing-distance.py

Purpose
-------
Stage 9: for every specimen tested to a 3mm terminal closing distance,
computes the work integral of its sanitized curve (processed/curves/,
stage 2) from the curve start down to the 5mm and 7mm gap crossings
("virtual" work to 5mm / 7mm).

Each output row carries a `source_test_id`/`source_closing_distance_mm`
back-reference and a `recommended_use` tag: "augment" if the institution
has no real test at that depth and sample_size, "precondition-1 check
only" otherwise. Stage 10 adds virtual rows to a closing-distance stratum
only for the "augment" combinations.

Precondition-1 check: for the institutions in PRECOND1_SCOPES (real tests
at 3, 5 and 7mm for that sample_size), the mean virtual work per volume from
their own 3mm curves is compared with their mean real 5mm/7mm work per
volume, per institution x material x depth (signed %-difference; paired
Wilcoxon signed-rank test on the raw MJ/m3 cell means per sample size).

Method: same trapezoidal work integral as stage 5
(05-compute-work-integral.py), W = integral of F d(displacement),
displacement(i) = gap(0) - gap(i) with the curve's first (post-crop) point
as reference, truncated at the linearly interpolated 5mm/7mm gap crossing.
The gap decreases during closing.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/05_specimens_with_work.csv
    processed/curves/<INST>/*.csv
Output:
    results/09_virtual_experiments.csv         (one row per specimen x virtual depth)
    results/09_virtual_precondition1_check.csv   (real vs. virtual, per institution x material x depth)
    results/09_virtual_precondition1_summary.csv (precondition-1 test statistics per sample size)
"""
import csv

import numpy as np
from scipy import stats

from _log import log
from _paths import CURVES_DIR, RESULTS_DIR
from _tables import write_rows

CURVES_ROOT = CURVES_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
IN_FILE = RESULTS_DIR / "05_specimens_with_work.csv"
OUT_FILE = RESULTS_DIR / "09_virtual_experiments.csv"
PRECOND_FILE = RESULTS_DIR / "09_virtual_precondition1_check.csv"

VIRTUAL_TARGETS_MM = [7.0, 5.0]
SOURCE_CLOSING_DISTANCE_MM = 3.0

# Institutions and institution/specimen-size pairs left out of all
# statistics from this stage on (as in stage 10).
EXCLUDED_INSTITUTIONS = {"IVW"}
EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS = {("KUL", "100x100")}


def excluded(s):
    if s["institution"] in EXCLUDED_INSTITUTIONS:
        return True
    for inst, size in EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS:
        if s["institution"] == inst and s["sample_size"] == size:
            return True
    return False


def read_curve(path):
    gaps, forces = [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                g = float(row["gap_mm"])
                fo = float(row["force_N"])
            except (KeyError, ValueError):
                continue
            gaps.append(g)
            forces.append(fo)
    return gaps, forces


def truncate_at_gap(gaps, forces, target_gap):
    """Return (gaps, forces) truncated at the first crossing of target_gap,
    with the crossing point itself added via linear interpolation. None if
    the curve never reaches target_gap."""
    if not gaps or gaps[0] < target_gap:
        return None
    out_g, out_f = [gaps[0]], [forces[0]]
    for i in range(len(gaps) - 1):
        g0, g1 = gaps[i], gaps[i + 1]
        if g1 <= target_gap:
            if g1 == target_gap:
                out_g.append(g1)
                out_f.append(forces[i + 1])
            else:
                frac = (g0 - target_gap) / (g0 - g1) if g0 != g1 else 0.0
                f_interp = forces[i] + frac * (forces[i + 1] - forces[i])
                out_g.append(target_gap)
                out_f.append(f_interp)
            return out_g, out_f
        out_g.append(g1)
        out_f.append(forces[i + 1])
    return None


def integrate_work(gaps, forces):
    if len(gaps) < 2:
        return None
    gap0 = gaps[0]
    disp = [gap0 - g for g in gaps]
    work_total = 0.0
    for i in range(len(gaps) - 1):
        work_total += 0.5 * (forces[i] + forces[i + 1]) * (disp[i + 1] - disp[i])
    return work_total


def main():
    with open(IN_FILE, "r", encoding="utf-8") as f:
        specimens = list(csv.DictReader(f))
    specimens = [s for s in specimens if not excluded(s)]

    # Number of real specimens per (institution, sample_size, closing_distance);
    # sets the recommended_use tag of each virtual row.
    real_combo_n = {}
    for s in specimens:
        try:
            cd = float(s["tool_closing_distance_mm"])
        except (TypeError, ValueError):
            continue
        if s.get("work_per_volume_MJ_m3") in (None, "", "nan"):
            continue
        key = (s["institution"], s["sample_size"], cd)
        real_combo_n[key] = real_combo_n.get(key, 0) + 1

    source_specimens = [
        s for s in specimens
        if s.get("tool_closing_distance_mm") in ("3.0", "3")
        and s.get("work_per_volume_MJ_m3") not in (None, "", "nan")
    ]
    print(f"Source (3mm-terminal) specimens available for truncation: {len(source_specimens)}")

    out_rows = []
    n_ok = n_missing_curve = n_no_crossing = n_too_short = 0
    precond_rows = []  # (institution, material, sample_size, target_gap) -> real vs virtual-from-own-curve

    for spec in source_specimens:
        curve_path = CURVES_ROOT / spec["output_file"]
        if not curve_path.exists():
            n_missing_curve += 1
            continue
        gaps, forces = read_curve(curve_path)
        if len(gaps) < 2:
            n_too_short += 1
            continue
        try:
            volume_mm3 = float(spec.get("sample_volume_mm3") or "")
        except ValueError:
            volume_mm3 = None

        for target in VIRTUAL_TARGETS_MM:
            trunc = truncate_at_gap(gaps, forces, target)
            if trunc is None:
                n_no_crossing += 1
                continue
            g_t, f_t = trunc
            work_total = integrate_work(g_t, f_t)
            work_per_volume = (work_total / volume_mm3) if (work_total is not None and volume_mm3) else None

            real_key = (spec["institution"], spec["sample_size"], target)
            has_real = real_combo_n.get(real_key, 0) > 0

            out_rows.append({
                "institution": spec["institution"],
                "material_grade": spec["material_grade"],
                "test_id": spec["test_id"],
                "sample_size": spec["sample_size"],
                "virtual_target_gap_mm": target,
                "source_closing_distance_mm": SOURCE_CLOSING_DISTANCE_MM,
                "source_test_id": spec["test_id"],
                "virtual_work_total_mJ": work_total if work_total is not None else "",
                "virtual_work_per_volume_MJ_m3": work_per_volume if work_per_volume is not None else "",
                "institution_has_real_data_at_this_depth": has_real,
                "recommended_use": (
                    "augment (institution has no real dedicated test at this depth/sample_size)"
                    if not has_real else
                    "precondition-1 check only (institution already has real data here)"
                ),
            })
            n_ok += 1

    fieldnames = list(out_rows[0].keys()) if out_rows else []
    write_rows(out_rows, fieldnames, OUT_FILE)

    print(f"Wrote {len(out_rows)} virtual work values -> {OUT_FILE.name} "
          f"({n_missing_curve} missing curve, {n_too_short} too short, "
          f"{n_no_crossing} unexpected no-crossing)")

    # ---- Precondition 1: real 5mm/7mm work vs. virtual work from the same
    # institution's own 3mm curves, per material grade -------------------
    virtual_by_key = {}
    for row in out_rows:
        k = (row["institution"], row["material_grade"], row["sample_size"], row["virtual_target_gap_mm"])
        virtual_by_key.setdefault(k, []).append(row["virtual_work_per_volume_MJ_m3"])

    # Institutions included in the precondition-1 check, per sample size.
    PRECOND1_SCOPES = {
        "50x50": {"JKU", "RISE", "UOB", "ECN"},
        "100x100": {"KIT", "TUM", "UTW", "WMG", "ECN"},
    }
    real_by_key = {}
    for s in specimens:
        scope = PRECOND1_SCOPES.get(s["sample_size"])
        if scope is None or s["institution"] not in scope:
            continue
        try:
            cd = float(s["tool_closing_distance_mm"])
        except (TypeError, ValueError):
            continue
        if cd not in VIRTUAL_TARGETS_MM:
            continue
        if s.get("work_per_volume_MJ_m3") in (None, "", "nan"):
            continue
        k = (s["institution"], s["material_grade"], s["sample_size"], cd)
        real_by_key.setdefault(k, []).append(float(s["work_per_volume_MJ_m3"]))

    diffs_pct = []
    for k, real_vals in sorted(real_by_key.items()):
        virt_vals = [v for v in virtual_by_key.get(k, []) if v not in ("", None)]
        virt_vals = [float(v) for v in virt_vals]
        if not virt_vals:
            continue
        real_mean = float(np.mean(real_vals))
        virt_mean = float(np.mean(virt_vals))
        pct_diff = 100.0 * (virt_mean - real_mean) / real_mean if real_mean else None
        precond_rows.append({
            "institution": k[0], "material_grade": k[1], "sample_size": k[2],
            "target_gap_mm": k[3],
            "n_real": len(real_vals), "real_mean_MJ_m3": round(real_mean, 4),
            "n_virtual_from_own_3mm": len(virt_vals), "virtual_mean_MJ_m3": round(virt_mean, 4),
            "pct_diff_virtual_vs_real": round(pct_diff, 2) if pct_diff is not None else None,
        })
        if pct_diff is not None:
            diffs_pct.append(pct_diff)

    fieldnames = list(precond_rows[0].keys()) if precond_rows else []
    write_rows(precond_rows, fieldnames, PRECOND_FILE)

    print(f"\n=== Precondition 1 (deceleration-comparability), n={len(precond_rows)} institution x material x depth cells ===")
    for row in precond_rows:
        print(f"  {row['institution']:5s} {row['material_grade']:9s} {row['sample_size']:6s} "
              f"{row['target_gap_mm']:.0f}mm: real={row['real_mean_MJ_m3']:.2f} "
              f"(n={row['n_real']})  virtual={row['virtual_mean_MJ_m3']:.2f} "
              f"(n={row['n_virtual_from_own_3mm']})  diff={row['pct_diff_virtual_vs_real']:+.1f}%")

    if diffs_pct:
        scope_summaries = {}
        summary_rows = []  # written to 09_virtual_precondition1_summary.csv
        for scope_size in PRECOND1_SCOPES:
            scope_rows = [r for r in precond_rows if r["sample_size"] == scope_size
                          and r["pct_diff_virtual_vs_real"] is not None]
            if not scope_rows:
                continue
            arr = np.array([r["pct_diff_virtual_vs_real"] for r in scope_rows])
            med = float(np.median(arr))
            q1, q3 = np.percentile(arr, [25, 75])
            t_stat, p_val_ttest = stats.ttest_1samp(arr, 0.0)
            print(f"\n--- {scope_size}mm scope ({sorted(PRECOND1_SCOPES[scope_size])}) ---")
            print(f"Raw signed %-diff (virtual-real)/real, n={len(arr)}: "
                  f"mean={arr.mean():.1f}% (SD {arr.std(ddof=1):.1f}%); "
                  f"median={med:.1f}% (IQR {q1:.1f}% to {q3:.1f}%).")
            print(f"One-sample t-test on the mean %-diff: "
                  f"t={t_stat:.3f}, p={p_val_ttest:.4f}.")

            real_arr = np.array([r["real_mean_MJ_m3"] for r in scope_rows])
            virt_arr = np.array([r["virtual_mean_MJ_m3"] for r in scope_rows])
            w_stat, p_wilcoxon = stats.wilcoxon(real_arr, virt_arr)
            raw_diff = virt_arr - real_arr
            print(f"Paired Wilcoxon signed-rank test, real vs. virtual-from-own-3mm-curve "
                  f"(raw MJ/m3, n={len(real_arr)} cells): W={w_stat:.1f}, p={p_wilcoxon:.4f}")
            print(f"Raw paired difference (virtual-real): median={np.median(raw_diff):.4f} MJ/m3, "
                  f"mean={raw_diff.mean():.4f} MJ/m3 (SD {raw_diff.std(ddof=1):.4f})")

            summary_rows.append(dict(
                sample_size=scope_size, closing_distance_mm="5 and 7", n_cells=len(arr),
                institutions=",".join(sorted(PRECOND1_SCOPES[scope_size])),
                wilcoxon_W=float(w_stat), wilcoxon_p=float(p_wilcoxon),
                median_raw_diff_MJ_m3=float(np.median(raw_diff)),
                median_pct_diff=med, q1_pct_diff=float(q1), q3_pct_diff=float(q3), mean_pct_diff=float(arr.mean())))
            for depth in VIRTUAL_TARGETS_MM:
                sub = [r["pct_diff_virtual_vs_real"] for r in scope_rows if r["target_gap_mm"] == depth]
                sub_arr = np.array(sub)
                print(f"  {depth:.0f}mm only (n={len(sub_arr)}): median %-diff={np.median(sub_arr):.1f}%, "
                      f"IQR {np.percentile(sub_arr,25):.1f}% to {np.percentile(sub_arr,75):.1f}%")
                summary_rows.append(dict(
                    sample_size=scope_size, closing_distance_mm=f"{depth:.0f}", n_cells=len(sub_arr),
                    institutions=",".join(sorted(PRECOND1_SCOPES[scope_size])),
                    wilcoxon_W="", wilcoxon_p="", median_raw_diff_MJ_m3="",
                    median_pct_diff=float(np.median(sub_arr)), q1_pct_diff=float(np.percentile(sub_arr, 25)),
                    q3_pct_diff=float(np.percentile(sub_arr, 75)), mean_pct_diff=float(sub_arr.mean())))

            verdict = (
                "no systematic difference at alpha 0.05 (paired Wilcoxon p="
                f"{p_wilcoxon:.4f})"
                if p_wilcoxon >= 0.05 else
                "systematic difference at alpha 0.05 (paired Wilcoxon p="
                f"{p_wilcoxon:.4f})"
            )
            print(f"Verdict ({scope_size}mm): {verdict}")
            scope_summaries[scope_size] = dict(
                n=len(arr), w_stat=w_stat, p_wilcoxon=p_wilcoxon,
                median_raw_diff=float(np.median(raw_diff)), median_pct=med,
                mean_pct=float(arr.mean()), verdict=verdict,
            )

        write_rows(summary_rows, list(summary_rows[0].keys()), RESULTS_DIR / "09_virtual_precondition1_summary.csv")
        log(
            "09-virtual-experiments-closing-distance: extracted %d virtual work values "
            "(5mm/7mm crossings from 3mm-terminal curves). Precondition-1 check, by sample-size "
            "scope: "
            % len(out_rows)
            + "; ".join(
                f"{size}mm (n={s['n']} cells): paired Wilcoxon on raw MJ/m3 values "
                f"W={s['w_stat']:.1f}, p={s['p_wilcoxon']:.4f} (median raw diff {s['median_raw_diff']:.4f} MJ/m3); "
                f"median signed %-diff {s['median_pct']:.1f}% (mean {s['mean_pct']:.1f}"
                f"%) -- {s['verdict']}"
                for size, s in scope_summaries.items()
            )
            + "."
        )
    else:
        print("\nNo institution x material x depth cells had both real and virtual-from-own-curve "
              "data -- precondition 1 could not be checked empirically.")
        log(
            "09-virtual-experiments-closing-distance: extracted %d virtual work values; "
            "precondition-1 check had no comparable cells." % len(out_rows)
        )


if __name__ == "__main__":
    main()
