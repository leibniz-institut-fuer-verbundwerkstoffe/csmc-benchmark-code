"""
03-merge-clustering-metadata.py

Purpose
-------
Stage 3 of the linear pipeline. Builds the flat, per-specimen
consolidated table: starts from stage 2's sanitized-curve
manifest (results/02_specimens_postprocessed.csv -- one row per specimen that
was parsed, tared and cropped), left-joins
each specimen's own test-plan metadata (stage 1, results/01_test_plan_metadata.csv,
matched on institution/material_grade/test_id), and attaches
institution-level "testing procedure" / "testing machine" attributes as
flat columns (same value repeated for every specimen from a given
institution).

The institution-level attributes come from the institutions'
questionnaire and are hard-coded in this script.

Output: one row per specimen, one column per attribute.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/01_test_plan_metadata.csv
    results/02_specimens_postprocessed.csv
Output:
    results/03_specimens_clustering.csv
"""
import csv

from _log import log
from _paths import RESULTS_DIR
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TESTPLAN_FILE = RESULTS_DIR / "01_test_plan_metadata.csv"
POSTPROC_FILE = RESULTS_DIR / "02_specimens_postprocessed.csv"
OUT_FILE = RESULTS_DIR / "03_specimens_clustering.csv"

# ---------------------------------------------------------------------
# Institution-level attributes (see docstring). None = not reported.
# ---------------------------------------------------------------------
INSTITUTION_METADATA = {
    "TUM": {
        "specimen_preheating_time_s": None, "tool_surface_film": "Kapton film",
        "release_agent": "Loctite (unspecified)",
        "machine_type": "Static test frame", "heating_method": "Environment chamber",
        "load_cell_capacity_kN": "Variable (0.5-250)",
        "displacement_measurement": "Video extensometer (70-80 mm range)",
        "press_load_capacity_kN": 250, "platen_shape": "Square",
        "platen_size_mm": 250, "effective_length_mm": 250,
    },
    "ECN": {
        "specimen_preheating_time_s": None, "tool_surface_film": "Polyamide release film",
        "release_agent": "Loctite Frekote 700NC",
        "machine_type": "Static test frame", "heating_method": "Heated platens",
        "load_cell_capacity_kN": 100, "displacement_measurement": "Crosshead displacement",
        "press_load_capacity_kN": 100, "platen_shape": "Square",
        "platen_size_mm": 220, "effective_length_mm": 220,
    },
    "IVW": {
        "specimen_preheating_time_s": 10, "tool_surface_film": "Kapton film",
        "release_agent": "Loctite Frekote 770NC",
        "machine_type": "Hydraulic press", "heating_method": "Heated platens",
        "load_cell_capacity_kN": 8000,
        "displacement_measurement": (
            "LVDT (dual, press-compliance calibrated) + stopper blocks at 7/5/3 mm"
        ),
        "press_load_capacity_kN": 6500,
        "platen_shape": "Square", "platen_size_mm": 355, "effective_length_mm": 355,
    },
    "JKU": {
        "specimen_preheating_time_s": 10, "tool_surface_film": "Kapton film",
        "release_agent": "Semiperm Monofilm",
        "machine_type": "Hydraulic test frame (MTS 852 Damper Test System)",
        "heating_method": "Heated platens", "load_cell_capacity_kN": 50,
        "displacement_measurement": "LVDT (machine piston, compliance checked via DIC)",
        "press_load_capacity_kN": 50, "platen_shape": "Circular",
        "platen_size_mm": 200, "effective_length_mm": 141.4213562,
    },
    "KIT": {
        "specimen_preheating_time_s": "20-25", "tool_surface_film": "Kapton film",
        "release_agent": "Loctite Frekote 770NC",
        "machine_type": "Static test frame", "heating_method": "Heated platens",
        "load_cell_capacity_kN": 500, "displacement_measurement": "Crosshead displacement",
        "press_load_capacity_kN": 500, "platen_shape": "Square",
        "platen_size_mm": 300, "effective_length_mm": 300,
    },
    "WMG": {
        "specimen_preheating_time_s": "20-30", "tool_surface_film": "Kapton film",
        "release_agent": "Marbocote 227CE",
        "machine_type": "Hydraulic test frame", "heating_method": "Heated platens",
        "load_cell_capacity_kN": 250, "displacement_measurement": "Crosshead displacement (LVDT)",
        "press_load_capacity_kN": 250, "platen_shape": "Square",
        "platen_size_mm": 350, "effective_length_mm": 350,
    },
    "RISE": {
        "specimen_preheating_time_s": None, "tool_surface_film": "PTFE (Teflon) film",
        "release_agent": "Perfect Slip",
        "machine_type": None,
        "heating_method": "Heated platens", "load_cell_capacity_kN": 100,
        "displacement_measurement": "Crosshead displacement",
        "press_load_capacity_kN": 100, "platen_shape": "Circular",
        "platen_size_mm": 100, "effective_length_mm": 70.71067812,
    },
    "UOB": {
        "specimen_preheating_time_s": 10, "tool_surface_film": "Kapton film",
        "release_agent": "Loctite Frekote 700NC",
        "machine_type": "Hydraulic test frame", "heating_method": "Heated platens",
        "load_cell_capacity_kN": 250, "displacement_measurement": "Crosshead displacement",
        "press_load_capacity_kN": 25,
        "platen_shape": "Circular", "platen_size_mm": 160, "effective_length_mm": 113.137085,
    },
    "UTW": {
        "specimen_preheating_time_s": "10-15", "tool_surface_film": "Kapton film",
        "release_agent": "Marbocote 227CE",
        "machine_type": "Static test frame", "heating_method": "Heated platens",
        "load_cell_capacity_kN": 100, "displacement_measurement": "Crosshead displacement",
        "press_load_capacity_kN": 100, "platen_shape": "Circular",
        "platen_size_mm": 246, "effective_length_mm": 173.9482682,
    },
    "KUL": {
        "specimen_preheating_time_s": "20-30", "tool_surface_film": "Kapton film",
        "release_agent": "Chemlease PMR 90",
        "machine_type": "Static test frame", "heating_method": "Environment chamber",
        "load_cell_capacity_kN": 250, "displacement_measurement": "Crosshead displacement",
        "press_load_capacity_kN": 250, "platen_shape": "Circular",
        "platen_size_mm": 280, "effective_length_mm": 197.9898987,
    },
}

CLUSTER_FIELDS = [
    "machine_type", "heating_method", "tool_surface_film", "release_agent",
    "displacement_measurement", "load_cell_capacity_kN", "press_load_capacity_kN",
    "platen_shape", "platen_size_mm", "effective_length_mm", "specimen_preheating_time_s",
]

# ---------------------------------------------------------------------
# Roll/batch tracking from the institutions' questionnaire, hard-coded
# like INSTITUTION_METADATA, keyed by (institution, material_grade).
# Used by 12-roll-homogeneity-check.py and 15-roll-height-check.py.
# ---------------------------------------------------------------------
ROLL_ID_LOOKUP = {
    # Row 17, Material 1 (CF50-50K)
    ("TUM", "CF5050K"): "M1-R1", ("ECN", "CF5050K"): "M1-R2", ("IVW", "CF5050K"): "M1-R4",
    ("JKU", "CF5050K"): "M1-R2", ("KIT", "CF5050K"): "M1-R1", ("WMG", "CF5050K"): "M1-R3",
    ("RISE", "CF5050K"): "M1-R3", ("UOB", "CF5050K"): "M1-R3", ("UTW", "CF5050K"): "M1-R1",
    ("KUL", "CF5050K"): "M1-R2",
    # Row 18, Material 2 (CF50-12K)
    ("TUM", "CF5012K"): "M2-R1", ("ECN", "CF5012K"): "M2-R2", ("IVW", "CF5012K"): "M2-R3",
    ("JKU", "CF5012K"): "M2-R2", ("KIT", "CF5012K"): "M2-R1", ("WMG", "CF5012K"): "M2-R4",
    ("RISE", "CF5012K"): "M2-R4", ("UOB", "CF5012K"): "M2-R4", ("UTW", "CF5012K"): "M2-R1",
    ("KUL", "CF5012K"): "M2-R2",
    # Row 19, Material 3 (CF50-3K)
    ("TUM", "CF503K"): "M3-R2", ("ECN", "CF503K"): "M3-R3", ("IVW", "CF503K"): "M3-R1",
    ("JKU", "CF503K"): "M3-R3", ("KIT", "CF503K"): "M3-R2", ("WMG", "CF503K"): "M3-R4",
    ("RISE", "CF503K"): "M3-R4", ("UOB", "CF503K"): "M3-R4", ("UTW", "CF503K"): "M3-R2",
    ("KUL", "CF503K"): "M3-R3",
    # Row 20, Material 4 (CF40-12K)
    ("TUM", "CF4012K"): "M4-R1", ("ECN", "CF4012K"): "M4-R3", ("IVW", "CF4012K"): "M4-R4",
    ("JKU", "CF4012K"): "M4-R3", ("KIT", "CF4012K"): "M4-R4", ("WMG", "CF4012K"): "M4-R2",
    ("RISE", "CF4012K"): "M4-R1", ("UOB", "CF4012K"): "M4-R1", ("UTW", "CF4012K"): "M4-R2",
    ("KUL", "CF4012K"): "M4-R3",
    # Row 21, Material 5 (CF6012K)
    ("TUM", "CF6012K"): "M5-R1", ("ECN", "CF6012K"): "M5-R1", ("IVW", "CF6012K"): "M5-R4",
    ("JKU", "CF6012K"): "M5-R3", ("KIT", "CF6012K"): "M5-R3", ("WMG", "CF6012K"): "M5-R2",
    ("RISE", "CF6012K"): "M5-R2", ("UOB", "CF6012K"): "M5-R1", ("UTW", "CF6012K"): "M5-R2",
    ("KUL", "CF6012K"): "M5-R3",
}

TESTPLAN_FIELDS = [
    "test_number_raw", "date", "uuid", "side_length_mm", "layers",
    "tool_temp_top_C", "tool_temp_bottom_C", "press_velocity_mm_s",
    "tool_closing_distance_mm", "specimen_weight_g", "specimen_height_mm",
    "initial_density_kg_m3", "sample_volume_mm3", "comments", "test_plan_day",
]

POSTPROC_PASSTHROUGH_FIELDS = [
    "output_file", "direct_gap", "gap_offset_const_mm", "target_gap_mm",
    "target_gap_source", "baseline_correction_N", "baseline_applied",
    "n_rows_raw", "n_rows_after_gap_crop", "n_rows_after_force_crop",
    "gap_min_mm", "gap_max_mm", "force_min_N", "force_max_N",
    "steep_crop_flag", "warnings",
]


def main():
    with open(TESTPLAN_FILE, "r", encoding="utf-8") as f:
        testplan_lookup = {
            (r["institution"], r["material_grade"], r["test_id"]): r
            for r in csv.DictReader(f)
        }
    with open(POSTPROC_FILE, "r", encoding="utf-8") as f:
        specimens = list(csv.DictReader(f))
    print(f"Loaded {len(specimens)} sanitized specimens from {POSTPROC_FILE.name}")

    missing_inst_metadata = {s["institution"] for s in specimens} - set(INSTITUTION_METADATA)
    if missing_inst_metadata:
        print(f"WARNING: no clustering metadata curated for: {sorted(missing_inst_metadata)}")

    unmatched = []
    out_rows = []
    for s in specimens:
        key = (s["institution"], s["material_grade"], s["test_id"])
        tpm = testplan_lookup.get(key)
        if tpm is None:
            unmatched.append(key)

        row = {
            "institution": s["institution"],
            "material_grade": s["material_grade"],
            "test_id": s["test_id"],
            "sample_size": tpm.get("sample_size") if tpm else "",
        }
        for field in TESTPLAN_FIELDS:
            row[field] = tpm.get(field, "") if tpm else ""
        for field in POSTPROC_PASSTHROUGH_FIELDS:
            row[field] = s.get(field, "")
        cluster = INSTITUTION_METADATA.get(s["institution"], {})
        for field in CLUSTER_FIELDS:
            row[field] = cluster.get(field, "")
        row["material_roll_id"] = ROLL_ID_LOOKUP.get((s["institution"], s["material_grade"]), "")
        out_rows.append(row)

    n_missing_roll = sum(1 for r in out_rows if not r["material_roll_id"])
    if n_missing_roll:
        print(f"WARNING: {n_missing_roll} specimens have no material_roll_id "
              f"(institution/material_grade not in ROLL_ID_LOOKUP)")

    fieldnames = (
        ["institution", "material_grade", "test_id", "sample_size"]
        + TESTPLAN_FIELDS + POSTPROC_PASSTHROUGH_FIELDS + CLUSTER_FIELDS
        + ["material_roll_id"]
    )
    write_rows(out_rows, fieldnames, OUT_FILE)

    print(f"Specimens: {len(out_rows)}")
    print(f"Unmatched (no test-plan row): {len(unmatched)}")
    if unmatched:
        for k in unmatched[:20]:
            print("   no metadata for:", k)
        if len(unmatched) > 20:
            print(f"   ... and {len(unmatched) - 20} more")
    print(f"Written to: {OUT_FILE}")

    log(
        "03-merge-clustering-metadata: joined test-plan metadata + institution "
        "attributes onto %d sanitized specimens (%d unmatched to a test-plan "
        "row) -> %s." % (len(out_rows), len(unmatched), OUT_FILE.name)
    )


if __name__ == "__main__":
    main()
