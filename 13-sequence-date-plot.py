"""
13-sequence-date-plot.py

Purpose
-------
Plots work per volume against calendar test date. The sequence-drift
analysis of stage 10 uses the institution-relative "sequence fraction"
(0 = an institution's first specimen, 1 = its last) instead.

Method
------
Work per volume is z-scored within the (institution, material_grade,
sample_size, closing_distance_mm) groups of the sequence-drift model
(GROUP_COLS in 10-work-per-volume-analysis.py), i.e. the model's input
variable value_z. EXCLUDED_INSTITUTIONS and
EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS are left out.

Values are averaged per institution, material grade and calendar day.
One panel per material grade (5 panels), z-scored work per volume on the
y-axis, calendar date on the x-axis, one line per institution connecting
its daily points in date order. Daily points before _EARLY_OUTLIER_CUTOFF
are left out of the plot and kept in the CSV.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Input:
    results/05_specimens_with_work.csv
Output:
    figures/sequence_vs_date.png
    results/13_sequence_daily_pooled.csv
"""
import csv
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _log import log
from _paths import PLOT_DIR, RESULTS_DIR
from _tables import write_table
import _plotstyle as ps

# Figure included at 0.75\textwidth; font sizes from the shared
# apparent-size formula for this width and page fraction.
_FIG_WIDTH_IN, _INCLUDE_FRAC = 10, 0.75
_LABEL_FS, _TICK_FS = ps.font_sizes(_FIG_WIDTH_IN, _INCLUDE_FRAC)
plt.rcParams.update({
    "font.size": _LABEL_FS,
    "axes.labelsize": _LABEL_FS,
    "legend.fontsize": _TICK_FS,
    "xtick.labelsize": _TICK_FS,
    "ytick.labelsize": _TICK_FS,
})

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = RESULTS_DIR / "05_specimens_with_work.csv"
OUT_CSV = RESULTS_DIR / "13_sequence_daily_pooled.csv"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Institutions and institution/specimen-size pairs left out.
EXCLUDED_INSTITUTIONS = {"IVW"}
EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS = {("KUL", "100x100")}


def _excluded_pair_mask(institution, sample_size):
    mask = pd.Series(False, index=institution.index)
    for inst, size in EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS:
        mask = mask | ((institution == inst) & (sample_size == size))
    return mask
GROUP_COLS = ["institution", "material_grade", "sample_size", "closing_distance_mm"]
MATERIALS = ["CF4012K", "CF5012K", "CF503K", "CF5050K", "CF6012K"]
INSTITUTIONS = ["ECN", "JKU", "KIT", "KUL", "RISE", "TUM", "UOB", "UTW", "WMG"]
INST_COLOR = dict(zip(INSTITUTIONS, plt.cm.tab10.colors[:len(INSTITUTIONS)]))


import re as _re

def parse_date(s):
    # Raw date formats: ECN "YYYY.MM.DD.HH.MM", IVW/JKU/RISE
    # "YYYY-MM-DD HH:MM:SS", KIT "DD.MM.YYYY HH:MM:SS",
    # KUL/TUM/UOB/UTW/WMG "DD.MM.YYYY.HH.MM"; distinguished by the
    # position of the 4-digit year. Returns None if unparseable.
    s = str(s).strip()
    m = _re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return datetime(y, mo, d).date()
    m = _re.match(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return datetime(y, mo, d).date()
    m = _re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})", s)
    if m:
        d, mo, y = map(int, m.groups())
        return datetime(y, mo, d).date()
    return None


def zscore_within_group(df, cols, value_col):
    out = df.copy()
    out["_z"] = np.nan
    for _, g in out.groupby(cols):
        idx = g.index
        vals = g[value_col].astype(float)
        std = vals.std(ddof=1)
        if std and std > 0:
            out.loc[idx, "_z"] = (vals - vals.mean()) / std
        else:
            out.loc[idx, "_z"] = 0.0
    return out["_z"]


def main():
    raw = pd.read_csv(DATA_FILE, dtype={"test_id": str})
    raw = raw[~raw["institution"].isin(EXCLUDED_INSTITUTIONS)]
    raw = raw[~_excluded_pair_mask(raw["institution"], raw["sample_size"])]
    raw = raw[raw["work_per_volume_MJ_m3"].notna() & (raw["work_per_volume_MJ_m3"] != "")]

    df = pd.DataFrame({
        "institution": raw["institution"],
        "material_grade": raw["material_grade"],
        "sample_size": raw["sample_size"],
        "closing_distance_mm": pd.to_numeric(raw["tool_closing_distance_mm"], errors="coerce"),
        "value": pd.to_numeric(raw["work_per_volume_MJ_m3"], errors="coerce"),
        "date_raw": raw["date"],
    })
    df = df.dropna(subset=["value"])
    df["date"] = df["date_raw"].apply(parse_date)
    n_missing_date = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    print(f"Loaded {len(df)} non-IVW specimens with a valid work_per_volume and parseable date "
          f"({n_missing_date} dropped for unparseable date)")

    df["value_z"] = zscore_within_group(df, GROUP_COLS, "value")

    # Pool (mean) per institution x material x day
    pooled = (
        df.groupby(["institution", "material_grade", "date"], as_index=False)
        .agg(value_z_mean=("value_z", "mean"), n=("value_z", "size"))
        .sort_values(["material_grade", "institution", "date"])
    )
    write_table(pooled, OUT_CSV)
    print(f"Wrote {len(pooled)} institution x material x day pooled points -> {OUT_CSV.name} (+ .xlsx twin)")

    # Daily points before this date are left out of the plot (kept in the CSV).
    _EARLY_OUTLIER_CUTOFF = pd.Timestamp("2024-11-01")
    pooled_for_plot = pooled[pd.to_datetime(pooled["date"]) >= _EARLY_OUTLIER_CUTOFF]
    n_excluded = len(pooled) - len(pooled_for_plot)
    if n_excluded:
        print(f"Leaving out {n_excluded} daily point(s) before "
              f"{_EARLY_OUTLIER_CUTOFF.date()} from the plot (kept in the CSV): "
              f"{pooled.loc[pd.to_datetime(pooled['date']) < _EARLY_OUTLIER_CUTOFF, ['institution', 'material_grade', 'date']].to_dict('records')}")

    fig, axes = plt.subplots(5, 1, figsize=(_FIG_WIDTH_IN, 18), sharex=True, sharey=True)
    for ax, material in zip(axes, MATERIALS):
        sub = pooled_for_plot[pooled_for_plot["material_grade"] == material]
        for inst in INSTITUTIONS:
            g = sub[sub["institution"] == inst].sort_values("date")
            if g.empty:
                continue
            ax.plot(g["date"], g["value_z_mean"], marker="o", markersize=4,
                    linewidth=1.5, color=INST_COLOR[inst], label=inst)
        ax.axhline(0, color="gray", linewidth=1.5, linestyle="--")
        # material label as the label of a right-hand ordinate axis
        ax_r = ax.twinx()
        ax_r.set_yticks([])
        ax_r.set_ylabel(f"{material}", rotation=270, labelpad=_LABEL_FS * 1.1,
                        fontsize=_LABEL_FS, color="black", va="center")
        ax.set_ylabel("work per volume\n(z-scored within cell)")
        ax.tick_params(axis="x", rotation=30)
    fig.subplots_adjust(hspace=0.35)
    from matplotlib.lines import Line2D
    present_insts = [i for i in INSTITUTIONS if (pooled_for_plot["institution"] == i).any()]
    handles = [Line2D([0], [0], color=INST_COLOR[i], marker="o", markersize=4, linewidth=1.2, label=i)
               for i in present_insts]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.80, 0.97), fontsize=_TICK_FS, ncol=1)
    axes[-1].set_xlabel("test date")
    fig.tight_layout(rect=[0, 0, 0.78, 0.97])
    out_path = PLOT_DIR / "sequence_vs_date.png"
    # bbox_inches="tight" keeps the legend outside the axes within the saved image.
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")

    log(
        "13-sequence-date-plot: plotted daily-pooled, within-group z-scored "
        "work-per-volume against calendar test date, one panel per material, "
        "%d institution x material x day points (IVW excluded) -> %s."
        % (len(pooled), out_path.name)
    )


if __name__ == "__main__":
    main()
