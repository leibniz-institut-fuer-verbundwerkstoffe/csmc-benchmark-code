"""
05-compute-work-integral.py

Purpose
-------
Stage 5 of the linear pipeline. Reads the sanitized
(tared + domain-cropped) curves from
processed/curves/<INST>/*.csv (columns
time_s, gap_mm, force_N -- already restricted to
[tool_closing_distance_mm, 11.0mm] and truncated at the within-window
force peak by stage 2) and numerically integrates each one to get total
work of compression, for every specimen in results/04_specimens_sequence.csv.

Method
------
Work of compression is W = integral of F d(displacement). The sanitized
curves record *gap* (residual mold opening, decreasing as the press
closes), not displacement directly, so displacement is reconstructed as

    displacement(i) = gap(0) - gap(i)

with the first point of the cropped curve as reference, and the work
integral is a trapezoidal sum:

    W += 0.5 * (F(i) + F(i+1)) * (displacement(i+1) - displacement(i))

Rows from the first gap <= 0 onward are dropped before integrating.

Units: force in N, displacement in mm -> raw W in N*mm = mJ. Dividing by
sample_volume_mm3 gives mJ/mm^3, dimensionally identical to MJ/m^3.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/04_specimens_sequence.csv
    processed/curves/<INST>/*.csv
Output:
    results/05_specimens_with_work.csv
"""
import csv

from _log import log
from _paths import CURVES_DIR, RESULTS_DIR
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CURVES_ROOT = CURVES_DIR
IN_FILE = RESULTS_DIR / "04_specimens_sequence.csv"
OUT_FILE = RESULTS_DIR / "05_specimens_with_work.csv"

WORK_INTEGRAL_SOURCE = "trapezoid_domain_cropped"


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


def trim_trailing_nonpositive_gap(gaps, forces):
    n = len(gaps)
    cutoff = n
    for i in range(n):
        if gaps[i] <= 0:
            cutoff = i
            break
    return gaps[:cutoff], forces[:cutoff]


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
        fieldnames = list(csv.DictReader(open(IN_FILE, encoding="utf-8")).fieldnames)
    print(f"Loaded {len(specimens)} specimens from {IN_FILE.name}")

    n_ok = n_too_short = n_missing_curve = n_missing_volume = 0

    for spec in specimens:
        curve_path = CURVES_ROOT / spec["output_file"]
        if not curve_path.exists():
            n_missing_curve += 1
            print(f"  MISSING curve file for {spec['institution']}/{spec['material_grade']}"
                  f"-{spec['test_id']}: {curve_path}")
            continue

        gaps, forces = read_curve(curve_path)
        gaps, forces = trim_trailing_nonpositive_gap(gaps, forces)
        if len(gaps) < 2:
            n_too_short += 1
            continue

        work_total = integrate_work(gaps, forces)

        volume_mm3 = None
        try:
            volume_mm3 = float(spec.get("sample_volume_mm3") or "")
        except ValueError:
            volume_mm3 = None
        if not volume_mm3:
            n_missing_volume += 1

        work_per_volume = (work_total / volume_mm3) if (work_total is not None and volume_mm3) else None

        spec["work_total_mJ"] = work_total if work_total is not None else ""
        spec["work_per_volume_MJ_m3"] = work_per_volume if work_per_volume is not None else ""
        spec["work_integral_source"] = WORK_INTEGRAL_SOURCE
        n_ok += 1

    write_rows(specimens, fieldnames, OUT_FILE)

    print("")
    print(f"Computed work integral for {n_ok} specimens")
    print(f"Missing sanitized curve file (unexpected): {n_missing_curve}")
    print(f"Curve too short after trim (<2 rows): {n_too_short}")
    print(f"Missing sample_volume_mm3 (work_per_volume blank): {n_missing_volume}")
    print(f"Total specimens: {len(specimens)}")
    print(f"Wrote {OUT_FILE}")

    print("\nSpot check (test_id=11, material=CF4012K, all institutions):")
    for spec in specimens:
        if spec["material_grade"] == "CF4012K" and spec["test_id"] == "11":
            wt = spec["work_total_mJ"]
            wv = spec["work_per_volume_MJ_m3"]
            wt_s = ("%.1f" % float(wt)) if wt not in ("", None) else "None"
            wv_s = ("%.2f" % float(wv)) if wv not in ("", None) else "None"
            print(f"  {spec['institution']:5s} work_total={wt_s} mJ  work/vol={wv_s} MJ/m3")

    log(
        "05-compute-work-integral: integrated %d sanitized (domain-cropped) "
        "curves (%d missing curve file, %d too short, %d missing volume) -> "
        "%s." % (n_ok, n_missing_curve, n_too_short, n_missing_volume, OUT_FILE.name)
    )


if __name__ == "__main__":
    main()
