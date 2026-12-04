"""
07-compute-aging-estimates.py

Purpose
-------
Stage 7 of the linear pipeline. Computes per-specimen naive
elapsed days and Arrhenius-weighted equivalent aging days from the
dispatch/storage climate logs (stage 6), for every specimen in
results/05_specimens_with_work.csv.

Uses the columns institution, date, test_plan_day, material_grade and
test_id of the specimen table. Aging is integrated over the fixed-sensor
log from its first sample to the specimen's test time.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/05_specimens_with_work.csv
    processed/climate/<INST>_<fixed|free>.csv  (stage 6 output)
Output:
    results/07_specimens_aging.csv   (one row per specimen, keyed by
    institution/material_grade/test_id)
    results/07_specimens_aging_ea_sweep.csv   (same keys; equivalent aging
    days on a dense activation-energy grid, EA_SWEEP_KJ below -- input of
    the Ea robustness check in stage 11)

Ea robustness sweep
-------------------
For the Ea sensitivity check in stage 11, the equivalent aging days are
also computed for every Ea in EA_SWEEP_KJ (0..200 kJ/mol, 5 kJ/mol
steps; Ea = 0 reproduces plain elapsed days). The sweep uses the identical
integration rule as integrate_window() (left Riemann sum over logger samples
from the first logger sample to the specimen's test time, or to the last
logger sample for partially covered institutions), evaluated through a
cumulative sum per logger series, and is cross-checked against the Ea65
column of the main table before anything is written.
"""
import csv
import re
from bisect import bisect_right
from datetime import datetime, timedelta

import numpy as np

from _log import log
from _paths import CLIMATE_DIR, RESULTS_DIR
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SPECIMENS_PATH = RESULTS_DIR / "05_specimens_with_work.csv"
OUT_PATH = RESULTS_DIR / "07_specimens_aging.csv"
SWEEP_OUT_PATH = RESULTS_DIR / "07_specimens_aging_ea_sweep.csv"

R_GAS = 8.314
T_REF_K = 296.15
EA_VALUES_J = {"Ea50": 50000.0, "Ea65": 65000.0, "Ea80": 80000.0}
# Ea robustness sweep (kJ/mol): 0 (= elapsed days) to 200 in 5 kJ/mol steps.
EA_SWEEP_KJ = list(range(0, 205, 5))
SWEEP_REFERENCE_KJ = 65  # Ea used in the article; cross-check column

# Test dates for "Day 1".."Day 5", used when the test-plan date field
# cannot be parsed (time set to 12:00).
DAY_LABEL_FALLBACK_DATES = {
    "KIT": ["2024-11-05", "2024-11-07", "2024-11-08", "2024-11-11", "2024-11-12"],
    "UTW": ["2024-11-11", "2024-11-12", "2024-11-13", "2024-11-14", "2024-11-18"],
}
FREE_SENSOR_UNUSABLE = {"UTW"}

OUT_FIELDS = [
    "institution", "material_grade", "test_id", "test_plan_day",
    "test_datetime_resolved", "date_source", "sensor_used",
    "dispatch_reference_start", "naive_elapsed_days",
    "arrhenius_equivalent_days_Ea50", "arrhenius_equivalent_days_Ea65",
    "arrhenius_equivalent_days_Ea80", "mean_rh_pct_over_window",
    "n_climate_samples_in_window", "unmeasured_gap_days",
]


def _try_parse_date_raw(date_raw):
    """Attempt direct parsing of the test-plan date field. Returns
    (datetime, source) or (None, None) if it doesn't match any known
    real-datetime format."""
    if not date_raw:
        return None, None
    raw = date_raw.strip()

    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})$", raw)
    if m:
        y, mo, d, h, mi, s = map(int, m.groups())
        source = "iso_datetime" if (h, mi, s) != (0, 0, 0) else "iso_date_only"
        return datetime(y, mo, d, h, mi, s), source

    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})\.(\d{1,2})\.(\d{1,2})$", raw)
    if m:
        d, mo, y, h, mi = map(int, m.groups())
        try:
            return datetime(y, mo, d, h, mi), "dot_datetime"
        except ValueError:
            return None, None

    # "dd.mm.yyyy HH:MM:SS" (KIT); the dot-only "dot_datetime" format
    # above is UTW's.
    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4}) (\d{1,2}):(\d{1,2}):(\d{1,2})$", raw)
    if m:
        d, mo, y, h, mi, s = map(int, m.groups())
        try:
            return datetime(y, mo, d, h, mi, s), "dot_date_colon_time"
        except ValueError:
            return None, None

    m = re.match(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})\.(\d{1,2})\.(\d{1,2})$", raw)
    if m:
        y, mo, d, h, mi = map(int, m.groups())
        try:
            return datetime(y, mo, d, h, mi), "iso_dot_datetime"
        except ValueError:
            return None, None

    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$", raw)
    if m:
        d, mo, y = map(int, m.groups())
        try:
            return datetime(y, mo, d, 12, 0), "date_only_noon_assumed"
        except ValueError:
            return None, None

    return None, None


def parse_test_datetime(inst, date_raw, day_label):
    """Parse the test-plan date field; if that fails, use
    DAY_LABEL_FALLBACK_DATES for the specimen's test-plan day where
    available. Returns (datetime or None, date_source)."""
    dt, source = _try_parse_date_raw(date_raw)
    if dt is not None:
        return dt, source

    if inst in DAY_LABEL_FALLBACK_DATES:
        dates = DAY_LABEL_FALLBACK_DATES[inst]
        if day_label and day_label.startswith("Day "):
            try:
                idx = int(day_label.split()[1]) - 1
                dt = datetime.strptime(dates[idx], "%Y-%m-%d") + timedelta(hours=12)
                return dt, "day_label_fallback"
            except (ValueError, IndexError):
                pass
        return None, "missing"

    if not date_raw:
        return None, "missing"
    return None, "unparseable"


def load_climate_series(inst, sensor):
    path = CLIMATE_DIR / f"{inst}_{sensor}.csv"
    if not path.exists():
        return None
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            t_str, temp_str, rh_str = line.strip().split(",")
            rows.append((datetime.fromisoformat(t_str), float(temp_str), float(rh_str)))
    return rows


def integrate_window(series, t_start, t_end, ea_values_j):
    if series is None or not series:
        return None
    if t_start < series[0][0] or t_end > series[-1][0]:
        return None
    in_window = [r for r in series if t_start <= r[0] <= t_end]
    if len(in_window) < 2:
        return None

    naive_days = (t_end - t_start).total_seconds() / 86400.0
    eq_days = {label: 0.0 for label in ea_values_j}
    rh_vals = []
    for i in range(len(in_window) - 1):
        t_i, temp_i, rh_i = in_window[i]
        t_ip1, _, _ = in_window[i + 1]
        dt_days = (t_ip1 - t_i).total_seconds() / 86400.0
        T_i_K = temp_i + 273.15
        rh_vals.append(rh_i)
        for label, ea in ea_values_j.items():
            rate = pow(2.718281828459045, -ea / R_GAS * (1.0 / T_i_K - 1.0 / T_REF_K))
            eq_days[label] += dt_days * rate
    rh_vals.append(in_window[-1][2])
    mean_rh = sum(rh_vals) / len(rh_vals)
    return naive_days, eq_days, mean_rh, len(in_window)


def sweep_col(ea_kj):
    return "eq_days_Ea%03d" % ea_kj


class SweepIntegrator:
    """Cumulative Arrhenius-weighted days of one logger series for every Ea
    in EA_SWEEP_KJ, so any window [first sample, t_end] is one lookup.
    cum[k, j] = sum_{i<k} dt_i * rate_i(Ea_j), i.e. exactly the sum that
    integrate_window() builds when the last in-window sample has index k."""

    def __init__(self, series, ea_grid_kj):
        self.times = [r[0] for r in series]
        t_days = np.array([(t - self.times[0]).total_seconds() / 86400.0 for t in self.times])
        dt_days = np.diff(t_days)
        temp_k = np.array([r[1] for r in series][:-1]) + 273.15
        ea_j = np.array(ea_grid_kj, dtype=float)[None, :] * 1000.0
        rate = np.exp(-ea_j / R_GAS * (1.0 / temp_k[:, None] - 1.0 / T_REF_K))
        self.cum = np.vstack([np.zeros((1, len(ea_grid_kj))), np.cumsum(dt_days[:, None] * rate, axis=0)])

    def equivalent_days(self, t_end):
        k = bisect_right(self.times, t_end) - 1
        return self.cum[k]


def main():
    with open(SPECIMENS_PATH, "r", encoding="utf-8") as f:
        specimens = list(csv.DictReader(f))
    print(f"Loaded {len(specimens)} specimens from {SPECIMENS_PATH.name}")

    institutions = sorted({s["institution"] for s in specimens})
    series_cache = {}
    dispatch_start = {}
    for inst in institutions:
        # Aging is computed from the fixed sensor only; the free series is
        # loaded but not used.
        for sensor in ("free", "fixed"):
            series_cache[(inst, sensor)] = load_climate_series(inst, sensor)
        fixed_series = series_cache[(inst, "fixed")]
        dispatch_start[inst] = ("fixed", fixed_series[0][0]) if fixed_series else (None, None)

    results = []
    sweep_results = []
    sweep_integrators = {}
    for inst in institutions:
        fixed_series = series_cache[(inst, "fixed")]
        if fixed_series:
            sweep_integrators[inst] = SweepIntegrator(fixed_series, EA_SWEEP_KJ)
    counts = {"ok": 0, "date_missing": 0, "climate_no_coverage": 0, "sensor_fallback": 0,
              "day_label_fallback": 0, "partial_logger_ended_early": 0}

    for spec in specimens:
        inst = spec["institution"]
        test_dt, date_source = parse_test_datetime(inst, spec.get("date"), spec.get("test_plan_day"))

        record = {
            "institution": inst, "material_grade": spec["material_grade"], "test_id": spec["test_id"],
            "test_plan_day": spec.get("test_plan_day"),
            "test_datetime_resolved": test_dt.isoformat() if test_dt else "",
            "date_source": date_source, "sensor_used": "", "dispatch_reference_start": "",
            "naive_elapsed_days": "", "arrhenius_equivalent_days_Ea50": "",
            "arrhenius_equivalent_days_Ea65": "", "arrhenius_equivalent_days_Ea80": "",
            "mean_rh_pct_over_window": "", "n_climate_samples_in_window": "",
            "unmeasured_gap_days": "",
        }

        if test_dt is None:
            counts["date_missing"] += 1
            results.append(record)
            continue
        if date_source == "day_label_fallback":
            counts["day_label_fallback"] += 1

        candidates = []
        for sensor in ("fixed",):
            series = series_cache[(inst, sensor)]
            if not series:
                continue
            t0_candidate = series[0][0]
            out = integrate_window(series, t0_candidate, test_dt, EA_VALUES_J)
            if out is not None:
                candidates.append((t0_candidate, sensor, out))

        outcome = None
        sensor_used = None
        t0 = None
        if candidates:
            candidates.sort(key=lambda c: c[0])
            t0, sensor_used, outcome = candidates[0]
            if sensor_used != dispatch_start.get(inst, (None, None))[0]:
                counts["sensor_fallback"] += 1
        else:
            preferred_sensor, t0 = dispatch_start.get(inst, (None, None))
            sensor_used = preferred_sensor

        unmeasured_gap_days = None
        is_partial = False
        window_end = test_dt
        if outcome is None:
            partial_candidates = []
            for sensor in ("fixed",):
                series = series_cache[(inst, sensor)]
                if not series:
                    continue
                t0_candidate = series[0][0]
                last_t = series[-1][0]
                if t0_candidate < last_t < test_dt:
                    partial_outcome = integrate_window(series, t0_candidate, last_t, EA_VALUES_J)
                    if partial_outcome is not None:
                        partial_candidates.append((t0_candidate, sensor, last_t, partial_outcome))
            if partial_candidates:
                partial_candidates.sort(key=lambda c: c[0])
                t0, sensor_used, last_t, outcome = partial_candidates[0]
                sensor_used = sensor_used + "_partial_logger_ended_early"
                unmeasured_gap_days = (test_dt - last_t).total_seconds() / 86400.0
                is_partial = True
                window_end = last_t

        if outcome is None:
            counts["climate_no_coverage"] += 1
            record["sensor_used"] = (sensor_used or "none") + "_no_coverage"
            record["dispatch_reference_start"] = t0.isoformat() if t0 else ""
            results.append(record)
            continue

        naive_days, eq_days, mean_rh, n_samples = outcome
        record["sensor_used"] = sensor_used
        record["dispatch_reference_start"] = t0.isoformat()
        record["naive_elapsed_days"] = round(naive_days, 2)
        record["arrhenius_equivalent_days_Ea50"] = round(eq_days["Ea50"], 2)
        record["arrhenius_equivalent_days_Ea65"] = round(eq_days["Ea65"], 2)
        record["arrhenius_equivalent_days_Ea80"] = round(eq_days["Ea80"], 2)
        record["mean_rh_pct_over_window"] = round(mean_rh, 1)
        record["n_climate_samples_in_window"] = n_samples
        record["unmeasured_gap_days"] = round(unmeasured_gap_days, 2) if unmeasured_gap_days else ""
        counts["ok"] += 1
        sweep_days = sweep_integrators[inst].equivalent_days(window_end)
        sweep_rec = {"institution": inst, "material_grade": spec["material_grade"],
                     "test_id": spec["test_id"], "partial_logger_ended_early": int(is_partial)}
        for ea_kj, d in zip(EA_SWEEP_KJ, sweep_days):
            sweep_rec[sweep_col(ea_kj)] = round(float(d), 4)
        # cross-check: the sweep must reproduce the main table's Ea65 value
        ref = sweep_rec[sweep_col(SWEEP_REFERENCE_KJ)]
        assert abs(ref - eq_days["Ea65"]) < 0.01, (inst, spec["test_id"], ref, eq_days["Ea65"])
        sweep_results.append(sweep_rec)
        if is_partial:
            counts["partial_logger_ended_early"] += 1
        results.append(record)

    write_rows(results, OUT_FIELDS, OUT_PATH)
    write_rows(sweep_results,
               ["institution", "material_grade", "test_id", "partial_logger_ended_early"]
               + [sweep_col(e) for e in EA_SWEEP_KJ], SWEEP_OUT_PATH)
    print(f"Wrote {SWEEP_OUT_PATH} ({len(sweep_results)} specimens x {len(EA_SWEEP_KJ)} Ea values; "
          f"Ea65 cross-check against main table passed)")

    print(f"Total specimens: {len(results)}")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"Wrote {OUT_PATH}")

    log(
        "07-compute-aging-estimates: computed Arrhenius-weighted aging index "
        "for %d/%d specimens (%d date_missing, %d climate_no_coverage) -> %s."
        % (counts["ok"], len(results), counts["date_missing"], counts["climate_no_coverage"], OUT_PATH.name)
    )


if __name__ == "__main__":
    main()
