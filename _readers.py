"""
_readers.py -- shared, plain-python data-handling helper for the pipeline.

What's here:

  - Per-institution raw-curve parsers (parse_ivw, parse_jku, ... parse_ecn):
    read one institution's native-format raw export and return
    (time_s, position_mm, force_N) with units and sign already
    normalized (N, compressive-positive). Reimplemented (stdlib only)
    from the read module of smc_benchmark.

  - DIRECT_GAP / GAP_OFFSET_CONST: which institutions record residual
    mould gap directly vs. need a per-institution constant offset
    (gap = C - position_mm) to convert a raw displacement channel to
    gap. Each constant is the mean of two checkpoint values.

  - apply_taring(): pre-contact force baseline correction (median of the
    first ~1% of samples), applied to every institution except WMG.

  - crop_to_target_and_max_force(): crop as in
    smc_benchmark.manipulate.crop_to_range(..., crop_force=True):
    restrict the curve to [target_gap_mm, max_gap_mm] on gap, then
    truncate at the index of maximum force within that window.
    Reimplemented with plain lists instead of pandas.

Institutions covered: ECN, IVW, JKU, KIT, KUL, RISE, TUM, UOB, UTW, WMG.
"""

import os
import re

# ---------------------------------------------------------------------
# Which institutions record residual gap directly vs. need the constant
# per-institution offset gap = C - position_mm (see module docstring).
# ---------------------------------------------------------------------
DIRECT_GAP = {
    "IVW": True, "JKU": True, "KIT": True, "UTW": True, "WMG": True, "ECN": True,
    "KUL": False, "RISE": False, "TUM": False, "UOB": False,
}

GAP_OFFSET_CONST = {
    "KUL": (11.051 + 10.999) / 2.0,
    "UOB": (10.999 + 10.934) / 2.0,
    "TUM": (24.068 + 24.524) / 2.0,
    "RISE": (38.267 + 40.223) / 2.0,
}

NEEDS_TARING = {
    "IVW": True, "JKU": True, "KIT": True, "KUL": True, "RISE": True,
    "TUM": True, "UOB": True, "UTW": True, "ECN": True, "WMG": False,
}

# Crop parameters as in smc_benchmark: fixed upper gap bound; the lower
# bound is per specimen (tool_closing_distance_mm from the test plan).
MAX_GAP_MM = 11.0
BASELINE_LARGE_WARN_N = 500.0
BASELINE_FRACTION = 0.01
BASELINE_MIN_SAMPLES = 10

# Institutions tared on a gap window instead of the first ~1% of samples:
# the baseline is the mean raw force while gap_mm lies in this pre-contact
# band (lo, hi) in mm.
GAP_TARING_WINDOW_MM = {"ECN": (10.0, 11.0)}


def read_text(path):
    with open(path, "r", encoding="latin-1") as f:
        return f.read().replace("\r", "")


# ---------------------------------------------------------------------
# Per-institution raw parsers. Each returns (time_s, position_mm, force_N)
# as plain lists, units/sign already normalized. position_mm IS the
# residual gap for institutions where DIRECT_GAP[institution] is True;
# otherwise it is a raw displacement channel requiring GAP_OFFSET_CONST.
# ---------------------------------------------------------------------
def parse_ivw(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    for l in lines[4:]:
        if not l.strip():
            continue
        parts = l.split(";")
        if len(parts) < 3:
            continue
        try:
            t, g, f = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        time_s.append(t)
        pos_mm.append(g)
        force_n.append(f * 1000.0)
    return time_s, pos_mm, force_n


def parse_jku(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    for l in lines[5:]:
        if not l.strip():
            continue
        parts = [p for p in l.split("\t") if p != ""]
        if len(parts) < 5:
            continue
        try:
            vals = [float(p) for p in parts[:5]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(vals[2])
        force_n.append(vals[4])
    return time_s, pos_mm, force_n


def parse_kit(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    for l in lines[5:]:
        if not l.strip():
            continue
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 5:
            continue
        try:
            vals = [float(p) for p in parts[:5]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(vals[4])
        force_n.append(vals[2])
    return time_s, pos_mm, force_n


def parse_kul(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    for l in lines[5:]:
        if not l.strip():
            continue
        parts = [p.strip('"').replace(",", ".") for p in l.split(";")]
        if len(parts) < 3:
            continue
        try:
            vals = [float(p) for p in parts[:3]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(vals[1])
        force_n.append(vals[2] * 1000.0)
    return time_s, pos_mm, force_n


def parse_rise(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, load_kn = [], [], []
    for l in lines[1:]:
        if not l.strip():
            continue
        parts = [p.strip().strip('"﻿') for p in l.split(";") if p.strip() != ""]
        if len(parts) < 8:
            continue
        try:
            vals = [float(p.replace(",", ".")) for p in parts[:8]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(vals[6])
        load_kn.append(vals[7])
    if not pos_mm:
        return [], [], []
    pos0 = pos_mm[0]
    disp_mm = [pos0 - p for p in pos_mm]
    force_n = [-v * 1000.0 for v in load_kn]
    return time_s, disp_mm, force_n


def parse_tum(path):
    text = read_text(path)
    lines = text.split("\n")
    weg_mm, force_n, time_s = [], [], []
    for i, l in enumerate(lines[1:]):
        if not l.strip():
            continue
        parts = [p.replace(",", ".") for p in l.split(";")]
        if len(parts) < 3:
            continue
        try:
            vals = [float(p) for p in parts[:3]]
        except ValueError:
            continue
        force_n.append(vals[0])
        weg_mm.append(vals[2])
        time_s.append(float(i))  # sample counter: the export has no time column
    return time_s, weg_mm, force_n


def parse_uob(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, load_kn = [], [], []
    for l in lines[1:]:
        if not l.strip():
            continue
        parts = l.split(",")
        if len(parts) < 8:
            continue
        try:
            vals = [float(p) for p in parts[:8]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(vals[6])
        load_kn.append(vals[7])
    if not pos_mm:
        return [], [], []
    pos0 = pos_mm[0]
    disp_mm = [pos0 - p for p in pos_mm]
    force_n = [-v * 1000.0 for v in load_kn]
    return time_s, disp_mm, force_n


def parse_utw(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    for l in lines[6:]:
        if not l.strip():
            continue
        parts = [p.strip('"') for p in l.split(",")]
        if len(parts) < 3:
            continue
        try:
            vals = [float(p) for p in parts[:3]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(-vals[1])
        force_n.append(vals[2])
    return time_s, pos_mm, force_n


def parse_wmg(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    for l in lines[1:]:
        if not l.strip():
            continue
        parts = l.split(",")
        if len(parts) < 12:
            continue
        try:
            vals = [float(p) for p in parts[:12]]
        except ValueError:
            continue
        time_s.append(vals[0])
        pos_mm.append(vals[1])
        force_n.append(vals[11] * 1000.0)
    return time_s, pos_mm, force_n


def parse_ecn(path):
    text = read_text(path)
    lines = text.split("\n")
    time_s, pos_mm, force_n = [], [], []
    # Columns: Time;Force;Stroke;Clearance;Temperature (units s;N;mm;mm;C).
    # position_mm = Clearance (residual mould gap, decreasing as the
    # press closes).
    for l in lines[3:]:
        if not l.strip():
            continue
        parts = l.split(";")
        if len(parts) < 4:
            continue
        try:
            t, fo, g = float(parts[0]), float(parts[1]), float(parts[3])
        except ValueError:
            continue
        time_s.append(t)
        pos_mm.append(g)
        force_n.append(fo)
    return time_s, pos_mm, force_n


PARSERS = {
    "IVW": parse_ivw, "JKU": parse_jku, "KIT": parse_kit, "KUL": parse_kul,
    "RISE": parse_rise, "TUM": parse_tum, "UOB": parse_uob, "UTW": parse_utw,
    "WMG": parse_wmg, "ECN": parse_ecn,
}

FILENAME_RE = re.compile(r"^([A-Z]+)-(.+)-(\d+)\.(csv|CSV|txt|TXT)$")
_VALID_TAG_RE = re.compile(r"\(valid\)\s*$", re.IGNORECASE)


# Tests skipped by stages 1 and 2: (institution, test number as in the
# test plan). Selection as described in the article.
EXCLUDED_TESTS = (
    [("RISE", f"{m}-{n}") for m in ("CF4012K", "CF503K", "CF5012K", "CF5050K", "CF6012K")
     for n in (4, 8, 12, 16, 20, 24)]
    + [("TUM", "CF503K-7"), ("TUM", "CF503K-20"), ("TUM", "CF5050K-7"), ("TUM", "CF5012K-10")]
)


def read_excluded_tests():
    """Return EXCLUDED_TESTS as a set of (institution, material_grade,
    test_id) keys, with test_id as the plain string used everywhere else
    in the pipeline ('4', '12', ...)."""
    keys = set()
    for institution, test_number in EXCLUDED_TESTS:
        material, _, tid = test_number.rpartition("-")
        keys.add((institution, material, str(int(tid))))
    return keys


def read_excluded_files(folder):
    """Return the lower-case file names listed in this folder's error.log,
    except lines tagged '(valid)'. Empty set if there is no error.log."""
    excluded = set()
    log_path = os.path.join(folder, "error.log")
    if not os.path.exists(log_path):
        return excluded
    with open(log_path, "r", encoding="latin-1") as f:
        for line in f:
            if ":" not in line:
                continue
            fname, message = line.split(":", 1)
            fname = fname.strip().lower()
            if not fname:
                continue
            if _VALID_TAG_RE.search(message.strip()):
                continue
            excluded.add(fname)
    return excluded


def apply_taring(force_n, warnings_out=None, gap_mm=None, institution=None):
    """Pre-contact baseline correction. Returns (corrected_force_n, baseline_N).

    Default method: subtract the median of the first 1% of samples
    (at least BASELINE_MIN_SAMPLES) from every force sample. A baseline
    above BASELINE_LARGE_WARN_N is recorded as a warning and still applied.

    For institutions in GAP_TARING_WINDOW_MM, the baseline is the mean raw
    force while gap_mm lies in that institution's gap band. This needs
    gap_mm (same length as force_n) and institution; without them, or if
    no sample falls in the band, the default method is used.
    """
    if institution in GAP_TARING_WINDOW_MM and gap_mm is not None:
        lo, hi = GAP_TARING_WINDOW_MM[institution]
        window = [f for f, g in zip(force_n, gap_mm) if lo <= g <= hi]
        if window:
            baseline = sum(window) / len(window)
            if warnings_out is not None and abs(baseline) > BASELINE_LARGE_WARN_N:
                warnings_out.append(
                    "baseline %.1fN (gap-window [%.1f,%.1f]mm method) exceeds %.0fN "
                    "-- unusually large, but applied"
                    % (baseline, lo, hi, BASELINE_LARGE_WARN_N)
                )
            return [v - baseline for v in force_n], baseline
        if warnings_out is not None:
            warnings_out.append(
                "gap-window taring requested (institution=%s) but no raw samples "
                "fell in [%.1f,%.1f]mm -- fell back to the row-count-fraction method"
                % (institution, lo, hi)
            )

    n = max(BASELINE_MIN_SAMPLES, int(len(force_n) * BASELINE_FRACTION))
    n = min(n, len(force_n))
    window = sorted(force_n[:n])
    mid = len(window) // 2
    baseline = window[mid] if len(window) % 2 else (window[mid - 1] + window[mid]) / 2.0
    if warnings_out is not None and abs(baseline) > BASELINE_LARGE_WARN_N:
        warnings_out.append(
            "baseline %.1fN exceeds %.0fN -- unusually large, but applied" % (baseline, BASELINE_LARGE_WARN_N)
        )
    return [v - baseline for v in force_n], baseline


def crop_to_target_and_max_force(time_s, gap_mm, force_n, target_gap_mm, max_gap_mm=MAX_GAP_MM):
    """Crop as in smc_benchmark.manipulate.crop_to_range(data,
    target_gap_mm, max_gap_mm, column=GAP, crop_force=True):

      1. restrict to rows with gap_mm in [target_gap_mm, max_gap_mm];
      2. within that window, truncate at the position of maximum force
         (drop everything after the force peak).

    Returns (time_s, gap_mm, force_n, diagnostics); diagnostics holds the
    row counts n_before / n_after_gap_crop / n_after_force_crop.
    """
    n_before = len(gap_mm)
    idx = [i for i, g in enumerate(gap_mm) if target_gap_mm <= g <= max_gap_mm]
    if not idx:
        return [], [], [], {
            "n_before": n_before, "n_after_gap_crop": 0, "n_after_force_crop": 0,
        }
    t2 = [time_s[i] for i in idx]
    g2 = [gap_mm[i] for i in idx]
    f2 = [force_n[i] for i in idx]
    n_after_gap_crop = len(idx)

    max_i = max(range(len(f2)), key=lambda k: f2[k])
    t3, g3, f3 = t2[: max_i + 1], g2[: max_i + 1], f2[: max_i + 1]

    diagnostics = {
        "n_before": n_before,
        "n_after_gap_crop": n_after_gap_crop,
        "n_after_force_crop": len(f3),
    }
    return t3, g3, f3, diagnostics
