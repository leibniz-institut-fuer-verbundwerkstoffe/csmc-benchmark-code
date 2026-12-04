"""
01-merge-test-plan-metadata.py

Purpose
-------
Stage 1 of the linear pipeline. Parses every institution's test-plan
Excel workbook (independent of the raw curve files) into one flat CSV,
one row per (institution, material_grade, test_id) test-plan entry.
Stage 2 reads each specimen's `tool_closing_distance_mm` from this
output as its crop target (see _readers.py).

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:  metadata/test_plans/*.xlsx
        (plan rows of the tests in _readers.EXCLUDED_TESTS are skipped)
Output: results/01_test_plan_metadata.csv
"""
import csv
import os

import openpyxl

from _log import log
from _paths import RESULTS_DIR, TESTPLAN_DIR
from _readers import read_excluded_tests
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "01_test_plan_metadata.csv"

DAY_SHEETS = ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5"]
FIRST_DATA_ROW = 20  # header block = rows 1-17, header/units = 18-19

COL_DATE = 1
COL_TESTNUM = 2
COL_UUID = 3
COL_MATERIAL = 4
COL_SIDE_LENGTH = 5
COL_LAYERS = 6
COL_TEMP_TOP = 7
COL_TEMP_BOTTOM = 8
COL_PRESS_VELOCITY = 9
COL_TOOL_CLOSING_DIST = 10
COL_WEIGHT = 11
COL_HEIGHT = 12
COL_DENSITY = 13
COL_COMMENTS = 14

FIELDNAMES = [
    "institution", "material_grade", "test_id", "sample_size",
    "test_number_raw", "date", "uuid", "side_length_mm", "layers",
    "tool_temp_top_C", "tool_temp_bottom_C", "press_velocity_mm_s",
    "tool_closing_distance_mm", "specimen_weight_g", "specimen_height_mm",
    "initial_density_kg_m3", "sample_volume_mm3", "comments",
    "test_plan_day",
]


def institution_from_filename(fname):
    return fname.replace("First_European_C-SMC_Benchmark_Testplan_", "").replace(".xlsx", "")


def parse_test_id(testnum_raw):
    """'CF4012K-3' -> '3'. Returns None if not parseable (e.g. 'CF5050K-F')."""
    if not isinstance(testnum_raw, str) or "-" not in testnum_raw:
        return None
    suffix = testnum_raw.rsplit("-", 1)[-1]
    if not suffix.isdigit():
        return None
    return str(int(suffix))


def to_float(x):
    """Coerce a test-plan cell (number, numeric string, decimal-comma
    string or 'NaN') to a float, or None if missing or not numeric."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        if isinstance(x, str) and x.count(",") == 1 and x.replace(",", "").replace("-", "").isdigit():
            try:
                v = float(x.replace(",", "."))
            except (TypeError, ValueError):
                return None
        else:
            return None
    if v != v:  # NaN check
        return None
    return v


def numeric_or_raw(x):
    """Return the numeric value of a test-plan cell (decimal commas such as
    '9,70' are accepted), or the raw cell content if it is not numeric."""
    v = to_float(x)
    return x if v is None else v


def compute_sample_volume_mm3(weight_g_raw, density_kg_m3_raw):
    weight_g = to_float(weight_g_raw)
    density_kg_m3 = to_float(density_kg_m3_raw)
    if weight_g is None or not density_kg_m3:
        return None
    return weight_g * 1e6 / density_kg_m3


def derive_sample_size(side_length_mm_raw):
    side = to_float(side_length_mm_raw)
    if side is None:
        return None
    side_int = int(round(side))
    return "%dx%d" % (side_int, side_int)


def main():
    metadata = {}
    warnings = []
    excluded_tests = read_excluded_tests()
    n_excluded = 0

    files = sorted(
        f for f in os.listdir(TESTPLAN_DIR)
        if f.endswith(".xlsx") and not f.startswith("~$")
    )
    print("Found test plan files:", files, "\n")

    for fname in files:
        institution = institution_from_filename(fname)
        wb = openpyxl.load_workbook(TESTPLAN_DIR / fname, data_only=True)

        for sheet in DAY_SHEETS:
            if sheet not in wb.sheetnames:
                warnings.append(f"{institution}: missing sheet '{sheet}'")
                continue
            ws = wb[sheet]

            for r in range(FIRST_DATA_ROW, ws.max_row + 1):
                testnum_raw = ws.cell(r, COL_TESTNUM).value
                material = ws.cell(r, COL_MATERIAL).value
                if not testnum_raw or not material:
                    continue

                test_id = parse_test_id(testnum_raw)
                if test_id is None:
                    warnings.append(
                        f"{institution}/{sheet} row {r}: could not parse test_id "
                        f"from test number {testnum_raw!r} -- skipped"
                    )
                    continue

                key = (institution, str(material), test_id)
                if key in excluded_tests:
                    n_excluded += 1
                    continue
                weight_g_raw = ws.cell(r, COL_WEIGHT).value
                density_raw = ws.cell(r, COL_DENSITY).value
                side_length_raw = ws.cell(r, COL_SIDE_LENGTH).value

                row = {
                    "institution": institution,
                    "material_grade": str(material),
                    "test_id": test_id,
                    "sample_size": derive_sample_size(side_length_raw),
                    "test_number_raw": testnum_raw,
                    "date": str(ws.cell(r, COL_DATE).value),
                    "uuid": ws.cell(r, COL_UUID).value,
                    "side_length_mm": side_length_raw,
                    "layers": ws.cell(r, COL_LAYERS).value,
                    "tool_temp_top_C": ws.cell(r, COL_TEMP_TOP).value,
                    "tool_temp_bottom_C": ws.cell(r, COL_TEMP_BOTTOM).value,
                    "press_velocity_mm_s": ws.cell(r, COL_PRESS_VELOCITY).value,
                    "tool_closing_distance_mm": ws.cell(r, COL_TOOL_CLOSING_DIST).value,
                    "specimen_weight_g": numeric_or_raw(weight_g_raw),
                    "specimen_height_mm": numeric_or_raw(ws.cell(r, COL_HEIGHT).value),
                    "initial_density_kg_m3": density_raw,
                    "sample_volume_mm3": compute_sample_volume_mm3(weight_g_raw, density_raw),
                    "comments": ws.cell(r, COL_COMMENTS).value,
                    "test_plan_day": sheet,
                }

                if key in metadata:
                    warnings.append(
                        f"DUPLICATE key {key}: row in '{sheet}' overwrites "
                        f"earlier row from '{metadata[key]['test_plan_day']}' "
                        f"-- keeping the later row"
                    )
                metadata[key] = row

    print(f"Extracted {len(metadata)} test-plan metadata rows "
          f"({n_excluded} plan rows skipped via EXCLUDED_TESTS).\n")
    if warnings:
        print(f"{len(warnings)} warning(s) during extraction:")
        for w in warnings:
            print("  -", w)
        print()

    write_rows([metadata[key] for key in sorted(metadata)], FIELDNAMES, OUT_FILE)

    print(f"Written {len(metadata)} rows to {OUT_FILE} (+ .xlsx twin)")
    log(
        "01-merge-test-plan-metadata: parsed %d test-plan rows from %d "
        "institution workbooks to %s (%d warnings, see console output; "
        "%d plan rows skipped via EXCLUDED_TESTS)."
        % (len(metadata), len(files), OUT_FILE.name, len(warnings), n_excluded)
    )


if __name__ == "__main__":
    main()
