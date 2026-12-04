"""
02-parse-tare-crop-curves.py

Purpose
-------
Stage 2 of the linear pipeline -- the sanitization stage.
For every raw curve file under raw/press_force/, this script:

  1. parses the institution's native raw export into a common schema
     (time_s, position_mm, force_N), unit/sign-normalized
     (_readers.PARSERS, see that module's docstring);
  2. converts position_mm to residual gap_mm, applying the
     per-institution constant offset for KUL/RISE/TUM/UOB
     (_readers.GAP_OFFSET_CONST); the other six institutions record gap
     directly;
  3. applies pre-contact baseline (taring) correction
     (_readers.apply_taring), for all institutions except WMG;
  4. crops the curve (_readers.crop_to_target_and_max_force): restrict
     to [tool_closing_distance_mm, 11.0mm] on gap, then truncate at the
     within-window force peak. tool_closing_distance_mm comes from this
     specimen's row in 01_test_plan_metadata.csv (stage 1's output);
     specimens with no test-plan match use 3.0mm (default as in
     smc_benchmark) and are flagged.

Files listed in an institution's error.log (see
_readers.read_excluded_files) and the tests in _readers.EXCLUDED_TESTS
are skipped.

Output (the sanitized data set):
    processed/curves/<INST>/<INST>-<material>-<test_id>.csv
    columns: time_s, gap_mm, force_N
    results/02_specimens_postprocessed.csv  (manifest, one row per specimen)

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Usage: set CSMC_DATA_DIR first (see above); then run with no arguments to (re)process all 10 institutions, or pass
institution codes as arguments to reprocess only those.
"""
import csv
import os
import sys

from _paths import CURVES_DIR, RAW_PRESS_DIR, RESULTS_DIR
from _readers import (
    PARSERS, DIRECT_GAP, GAP_OFFSET_CONST, NEEDS_TARING,
    read_excluded_files, read_excluded_tests, apply_taring, crop_to_target_and_max_force,
    FILENAME_RE, MAX_GAP_MM,
)
from _log import log
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_ROOT = RAW_PRESS_DIR
OUT_ROOT = CURVES_DIR
TESTPLAN_CSV = RESULTS_DIR / "01_test_plan_metadata.csv"
MANIFEST_PATH = RESULTS_DIR / "02_specimens_postprocessed.csv"

FALLBACK_TARGET_GAP_MM = 3.0  # default as in smc_benchmark
# A specimen is flagged as steep crop when fewer than STEEP_CROP_MIN_ROWS
# rows survive the crop, or when the cropped curve's minimum gap is more
# than STEEP_CROP_GAP_SHORTFALL_MM above its target gap.
STEEP_CROP_MIN_ROWS = 5
STEEP_CROP_GAP_SHORTFALL_MM = 0.5

MANIFEST_FIELDS = [
    "institution", "material_grade", "test_id", "source_file", "output_file",
    "direct_gap", "gap_offset_const_mm", "target_gap_mm", "target_gap_source",
    "baseline_correction_N", "baseline_applied",
    "n_rows_raw", "n_rows_after_gap_crop", "n_rows_after_force_crop",
    "gap_min_mm", "gap_max_mm", "force_min_N", "force_max_N",
    "steep_crop_flag", "warnings",
]


def load_target_gap_lookup():
    lookup = {}
    with open(TESTPLAN_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["institution"], row["material_grade"], row["test_id"])
            raw = row.get("tool_closing_distance_mm")
            try:
                lookup[key] = float(raw)
            except (TypeError, ValueError):
                pass  # left unmatched -> fallback applied at lookup time
    return lookup


def main():
    only = set(sys.argv[1:]) or None
    institutions = sorted(only) if only else sorted(PARSERS.keys())

    target_gap_lookup = load_target_gap_lookup()
    excluded_tests = read_excluded_tests()

    manifest = []
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = list(csv.DictReader(f))
    manifest = [m for m in manifest if m["institution"] not in institutions]

    total_ok = total_fail = total_excluded = total_steep = 0

    for institution in institutions:
        folder = RAW_ROOT / f"{institution}_Press_Force_Data"
        if not folder.is_dir():
            print(f"SKIP {institution}: folder not found ({folder})")
            continue
        out_dir = OUT_ROOT / institution
        out_dir.mkdir(parents=True, exist_ok=True)

        excluded = read_excluded_files(str(folder))
        files = sorted(os.listdir(folder))
        n_ok = n_fail = n_excluded = n_steep = 0

        for fname in files:
            if fname.lower() == "error.log":
                continue
            if fname.lower() in excluded:
                n_excluded += 1
                continue
            m = FILENAME_RE.match(fname)
            if not m:
                print(f"  {institution}/{fname}: filename doesn't match expected pattern, skipping")
                continue
            inst_prefix, material, test_id, ext = m.groups()
            if (institution, material, test_id) in excluded_tests:
                n_excluded += 1  # in _readers.EXCLUDED_TESTS
                continue
            path = folder / fname

            try:
                time_s, pos_mm, force_n_raw = PARSERS[institution](str(path))
            except Exception as e:
                print(f"  FAIL {institution}/{fname}: {e}")
                n_fail += 1
                continue
            if not pos_mm:
                print(f"  FAIL {institution}/{fname}: no data rows parsed")
                n_fail += 1
                continue

            C = GAP_OFFSET_CONST.get(institution)
            gap_mm = [C - p for p in pos_mm] if (C is not None) else pos_mm

            warnings = []
            if NEEDS_TARING[institution]:
                force_n, baseline = apply_taring(
                    force_n_raw, warnings, gap_mm=gap_mm, institution=institution
                )
                baseline_applied = True
            else:
                force_n, baseline, baseline_applied = force_n_raw, 0.0, False

            key = (institution, material, test_id)
            target_gap_mm = target_gap_lookup.get(key)
            if target_gap_mm is None:
                target_gap_mm = FALLBACK_TARGET_GAP_MM
                target_gap_source = "fallback_3mm_no_testplan_match"
                warnings.append(
                    "no tool_closing_distance_mm found in 01_test_plan_metadata.csv "
                    "for this specimen -- used fallback target_gap_mm=3.0"
                )
            else:
                target_gap_source = "test_plan"

            t_c, g_c, f_c, diag = crop_to_target_and_max_force(
                time_s, gap_mm, force_n, target_gap_mm, MAX_GAP_MM
            )

            steep = False
            if len(g_c) >= 1:
                gap_shortfall = min(g_c) - target_gap_mm
            else:
                gap_shortfall = None
            if diag["n_after_force_crop"] < STEEP_CROP_MIN_ROWS or (
                gap_shortfall is not None and gap_shortfall > STEEP_CROP_GAP_SHORTFALL_MM
            ):
                steep = True
                warnings.append(
                    "STEEP CROP: force peaked at gap=%.2fmm, %.2fmm short of "
                    "the %.2fmm nominal target (or too few rows survived) -- "
                    "this specimen's signal may lie mostly beyond its target "
                    "gap" % (
                        min(g_c) if g_c else float("nan"),
                        gap_shortfall if gap_shortfall is not None else float("nan"),
                        target_gap_mm,
                    )
                )

            if len(g_c) < 2:
                print(f"  FAIL {institution}/{fname}: <2 rows survive the domain crop "
                      f"(target_gap_mm={target_gap_mm}) -- cannot write a usable curve")
                n_fail += 1
                continue

            out_name = f"{institution}-{material}-{test_id}.csv"
            out_path = out_dir / out_name
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["time_s", "gap_mm", "force_N"])
                for t, g, fo in zip(t_c, g_c, f_c):
                    w.writerow([t, g, fo])

            manifest.append({
                "institution": institution,
                "material_grade": material,
                "test_id": test_id,
                "source_file": fname,
                "output_file": f"{institution}/{out_name}",
                "direct_gap": DIRECT_GAP[institution],
                "gap_offset_const_mm": C if C is not None else "",
                "target_gap_mm": target_gap_mm,
                "target_gap_source": target_gap_source,
                "baseline_correction_N": baseline,
                "baseline_applied": baseline_applied,
                "n_rows_raw": diag["n_before"],
                "n_rows_after_gap_crop": diag["n_after_gap_crop"],
                "n_rows_after_force_crop": diag["n_after_force_crop"],
                "gap_min_mm": min(g_c), "gap_max_mm": max(g_c),
                "force_min_N": min(f_c), "force_max_N": max(f_c),
                "steep_crop_flag": steep,
                "warnings": " | ".join(warnings),
            })
            n_ok += 1
            if steep:
                n_steep += 1

        print(f"{institution}: {n_ok} ok, {n_fail} failed, {n_excluded} excluded "
              f"(error.log), {n_steep} steep-crop-flagged")
        total_ok += n_ok
        total_fail += n_fail
        total_excluded += n_excluded
        total_steep += n_steep

    write_rows(manifest, MANIFEST_FIELDS, MANIFEST_PATH)

    print("")
    print(f"TOTAL this run: {total_ok} sanitized, {total_fail} failed, "
          f"{total_excluded} excluded, {total_steep} steep-crop-flagged")
    print(f"Manifest now has {len(manifest)} entries -> {MANIFEST_PATH} (+ .xlsx twin)")

    log(
        "02-parse-tare-crop-curves: wrote %d sanitized (tared+cropped) curves "
        "to processed/curves/ (%d steep-crop warnings, "
        "%d parse failures) -- manifest at %s."
        % (total_ok, total_steep, total_fail, MANIFEST_PATH.name)
    )


if __name__ == "__main__":
    main()
