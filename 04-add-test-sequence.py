"""
04-add-test-sequence.py

Purpose
-------
Stage 4 (final metadata-merge stage) of the linear pipeline. Assigns
a per-institution chronological test-sequence number to every
specimen, completing the consolidated specimen table ahead of stage 5
(work integral).

The numbering walks every institution's test-plan workbook in order
(Day 1 -> Day 5, top to bottom) and numbers every row with a test
number + material, including rows with a non-numeric test_id suffix
(e.g. UOB's "CF5050K-F"), which take a sequence number but match no
specimen record.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/03_specimens_clustering.csv
    metadata/test_plans/*.xlsx
Output:
    results/04_specimens_sequence.csv   (final consolidated specimen table --
    one row per sanitized, mechanically-tested specimen; work_total_mJ /
    work_per_volume_MJ_m3 columns added blank, filled in by
    05-compute-work-integral.py)
"""
import csv
import os

import openpyxl

from _log import log
from _paths import RESULTS_DIR, TESTPLAN_DIR
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
IN_FILE = RESULTS_DIR / "03_specimens_clustering.csv"
OUT_FILE = RESULTS_DIR / "04_specimens_sequence.csv"

DAY_SHEETS = ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5"]
FIRST_DATA_ROW = 20
COL_TESTNUM = 2
COL_MATERIAL = 4


def institution_from_filename(fname):
    return fname.replace("First_European_C-SMC_Benchmark_Testplan_", "").replace(".xlsx", "")


def parse_test_id(testnum_raw):
    if not isinstance(testnum_raw, str) or "-" not in testnum_raw:
        return None
    suffix = testnum_raw.rsplit("-", 1)[-1]
    if not suffix.isdigit():
        return None
    return str(int(suffix))


def build_sequence():
    sequence_lookup = {}
    totals = {}
    warnings = []

    files = sorted(
        f for f in os.listdir(TESTPLAN_DIR)
        if f.endswith(".xlsx") and not f.startswith("~$")
    )

    for fname in files:
        institution = institution_from_filename(fname)
        wb = openpyxl.load_workbook(TESTPLAN_DIR / fname, data_only=True)

        counter = 0
        for sheet in DAY_SHEETS:
            if sheet not in wb.sheetnames:
                continue
            ws = wb[sheet]
            for r in range(FIRST_DATA_ROW, ws.max_row + 1):
                testnum_raw = ws.cell(r, COL_TESTNUM).value
                material = ws.cell(r, COL_MATERIAL).value
                if not testnum_raw or not material:
                    continue
                counter += 1

                test_id = parse_test_id(testnum_raw)
                if test_id is None:
                    continue  # consumes a sequence slot but unmatchable

                key = (institution, str(material), test_id)
                if key in sequence_lookup:
                    warnings.append(
                        f"DUPLICATE key {key}: sequence number updated to "
                        f"{counter} (later occurrence, '{sheet}')"
                    )
                sequence_lookup[key] = counter
        totals[institution] = counter

    return sequence_lookup, totals, warnings


def main():
    sequence_lookup, totals, warnings = build_sequence()
    print("Institution totals (specimens in sequence):")
    for inst, total in sorted(totals.items()):
        print(f"   {inst}: {total}")
    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for w in warnings:
            print("  -", w)

    with open(IN_FILE, "r", encoding="utf-8") as f:
        specimens = list(csv.DictReader(f))
        fieldnames = list(csv.DictReader(open(IN_FILE, encoding="utf-8")).fieldnames)
    print(f"\nLoaded {len(specimens)} specimens from {IN_FILE.name}")

    unmatched = []
    for s in specimens:
        key = (s["institution"], s["material_grade"], s["test_id"])
        seq = sequence_lookup.get(key)
        if seq is None:
            unmatched.append(key)
            s["institution_sequence_number"] = ""
            s["institution_total_specimens"] = ""
        else:
            s["institution_sequence_number"] = seq
            s["institution_total_specimens"] = totals[s["institution"]]
        # Placeholders filled in by 05-compute-work-integral.py.
        s["work_total_mJ"] = ""
        s["work_per_volume_MJ_m3"] = ""
        s["work_integral_source"] = ""

    print(f"Finalized specimens: {len(specimens)}")
    print(f"Unmatched (no sequence number): {len(unmatched)}")
    if unmatched:
        for k in unmatched[:20]:
            print("   no sequence number for:", k)

    out_fieldnames = fieldnames + [
        "institution_sequence_number", "institution_total_specimens",
        "work_total_mJ", "work_per_volume_MJ_m3", "work_integral_source",
    ]
    write_rows(specimens, out_fieldnames, OUT_FILE)
    print(f"\nWritten to: {OUT_FILE} (+ .xlsx twin)")

    log(
        "04-add-test-sequence: assigned institution-chronological sequence "
        "numbers to %d specimens (%d unmatched) -> %s."
        % (len(specimens), len(unmatched), OUT_FILE.name)
    )


if __name__ == "__main__":
    main()
