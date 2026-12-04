"""
06-parse-climate-logger-data.py

Purpose
-------
Stage 6 of the linear pipeline. Parses the raw
dispatch/storage temperature-humidity logger CSVs
(raw/climate_logger/) into a common schema. Purely
institution-level raw sensor data, no dependency on specimen scope.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:  raw/climate_logger/<INST>-Temp_Humidity_<Fixed|Free>_Sensor.csv
Output: processed/climate/<INST>_<fixed|free>.csv   (parsed, sorted, deduplicated)
        results/06_climate_summary.csv
"""
import csv
from datetime import datetime

from _log import log
from _paths import CLIMATE_DIR, RAW_CLIMATE_DIR, RESULTS_DIR
from _tables import write_rows

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_ROOT = RAW_CLIMATE_DIR
OUT_DIR = CLIMATE_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_FILE = RESULTS_DIR / "06_climate_summary.csv"

INSTITUTIONS = ["ECN", "IVW", "JKU", "KIT", "KUL", "RISE", "TUM", "UOB", "UTW", "WMG"]
SENSORS = ["Fixed", "Free"]

# Mean temperature (C) and relative humidity (%) per institution as
# self-reported in the institutions' questionnaire, for comparison with the
# logger data.
QUESTIONNAIRE_AVERAGES = {
    "TUM":  {"fixed_T": 18.3,  "free_T": 18.9,  "fixed_RH": 56.0, "free_RH": 33.0},
    "ECN":  {"fixed_T": 16.5,  "free_T": 17.7,  "fixed_RH": 56.0, "free_RH": 81.0},
    "IVW":  {"fixed_T": 15.25, "free_T": 15.00, "fixed_RH": 64.0, "free_RH": 70.0},
    "JKU":  {"fixed_T": 21.16, "free_T": 21.05, "fixed_RH": 34.19, "free_RH": 37.27},
    "KIT":  {"fixed_T": 17.7,  "free_T": 18.6,  "fixed_RH": 47.0, "free_RH": 69.0},
    "WMG":  {"fixed_T": 15.6,  "free_T": 18.4,  "fixed_RH": 53.0, "free_RH": 63.0},
    "RISE": {"fixed_T": 19.0,  "free_T": 18.3,  "fixed_RH": 33.0, "free_RH": 42.0},
    "UOB":  {"fixed_T": 14.5,  "free_T": 17.8,  "fixed_RH": 76.0, "free_RH": 49.0},
    "UTW":  {"fixed_T": 16.9,  "free_T": None,  "fixed_RH": 70.0, "free_RH": None},
    "KUL":  {"fixed_T": 17.2,  "free_T": 16.9,  "fixed_RH": 51.0, "free_RH": 54.0},
}

SUMMARY_FIELDS = [
    "institution", "sensor", "n_rows", "start", "end", "span_days",
    "mean_temp_C", "min_temp_C", "max_temp_C", "mean_rh_pct", "min_rh_pct", "max_rh_pct",
    "questionnaire_mean_temp_C", "questionnaire_mean_rh_pct",
    "temp_delta_vs_questionnaire", "rh_delta_vs_questionnaire",
]


def parse_file(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for line in reader:
            if len(line) < 3:
                continue
            t_str, temp_str, rh_str = line[0], line[1], line[2]
            try:
                t = datetime.strptime(t_str.strip(), "%Y-%m-%d %H:%M:%S")
                temp = float(temp_str)
                rh = float(rh_str)
            except ValueError:
                continue
            rows.append((t, temp, rh))
    rows.sort(key=lambda r: r[0])
    seen = set()
    deduped = []
    for r in rows:
        if r[0] in seen:
            continue
        seen.add(r[0])
        deduped.append(r)
    return deduped


def main():
    summary_rows = []
    for inst in INSTITUTIONS:
        for sensor in SENSORS:
            fname = f"{inst}-Temp_Humidity_{sensor}_Sensor.csv"
            path = RAW_ROOT / fname
            if not path.exists():
                print(f"MISSING: {fname}")
                continue
            rows = parse_file(path)
            if not rows:
                print(f"EMPTY/UNPARSEABLE: {fname}")
                continue

            out_path = OUT_DIR / f"{inst}_{sensor.lower()}.csv"
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["time", "temperature_C", "humidity_pct"])
                for t, temp, rh in rows:
                    w.writerow([t.isoformat(), temp, rh])

            temps = [r[1] for r in rows]
            rhs = [r[2] for r in rows]
            n = len(rows)
            mean_t = sum(temps) / n
            mean_rh = sum(rhs) / n
            span_days = (rows[-1][0] - rows[0][0]).total_seconds() / 86400.0

            q = QUESTIONNAIRE_AVERAGES.get(inst, {})
            q_t = q.get(f"{sensor.lower()}_T")
            q_rh = q.get(f"{sensor.lower()}_RH")

            summary_rows.append({
                "institution": inst, "sensor": sensor.lower(), "n_rows": n,
                "start": rows[0][0].isoformat(), "end": rows[-1][0].isoformat(),
                "span_days": round(span_days, 2),
                "mean_temp_C": round(mean_t, 2), "min_temp_C": round(min(temps), 2),
                "max_temp_C": round(max(temps), 2), "mean_rh_pct": round(mean_rh, 2),
                "min_rh_pct": round(min(rhs), 2), "max_rh_pct": round(max(rhs), 2),
                "questionnaire_mean_temp_C": q_t, "questionnaire_mean_rh_pct": q_rh,
                "temp_delta_vs_questionnaire": round(mean_t - q_t, 2) if q_t is not None else "",
                "rh_delta_vs_questionnaire": round(mean_rh - q_rh, 2) if q_rh is not None else "",
            })
            flag = ""
            if q_t is not None and abs(mean_t - q_t) > 1.0:
                flag += " [TEMP MISMATCH >1C vs questionnaire]"
            if q_rh is not None and abs(mean_rh - q_rh) > 5.0:
                flag += " [RH MISMATCH >5pp vs questionnaire]"
            print(f"{inst:5s} {sensor:5s}: n={n:6d} span={span_days:6.1f}d "
                  f"meanT={mean_t:5.2f}C (quest. {q_t}) meanRH={mean_rh:5.1f}% "
                  f"(quest. {q_rh}){flag}")

    write_rows(summary_rows, SUMMARY_FIELDS, SUMMARY_FILE)
    print(f"\nWrote {SUMMARY_FILE} (+ .xlsx twin)")

    log(
        "06-parse-climate-logger-data: parsed %d institution/sensor climate logs "
        "-> processed/climate/*.csv, summary at %s." % (len(summary_rows), SUMMARY_FILE.name)
    )


if __name__ == "__main__":
    main()
