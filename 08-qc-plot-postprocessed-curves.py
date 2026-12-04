"""
08-qc-plot-postprocessed-curves.py

Purpose
-------
Stage 8 of the linear pipeline. Visual QC step: plots every
sanitized (tared + cropped) curve from processed/curves, i.e. the
curves that feed the work integral.

Locations: CSMC_DATA_DIR (required, no default) is the dataset root and holds the
inputs metadata/ and raw/; derived files (processed/, results/, figures/) are
read from and written to CSMC_OUT_DIR (defaults to CSMC_DATA_DIR). All paths
below are relative to these folders; see _paths.py.

Output (figures/qc/):
    harmonized_curves_by_institution.png   -- one panel per institution,
        every sanitized specimen overlaid, colored by material
    harmonized_curves_IVW_zoomed.png       -- IVW only, own y-scale
    baseline_correction_by_institution.png -- boxplot of the taring
        correction actually applied, by institution
    crop_shortfall_by_institution.png      -- how close each specimen's
        force peak got to its own nominal target gap
"""
import csv
from collections import defaultdict
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from _log import log
from _paths import CURVES_DIR, QC_PLOT_DIR, RESULTS_DIR
import _plotstyle as ps

CURVES_ROOT = CURVES_DIR
MANIFEST_PATH = RESULTS_DIR / "02_specimens_postprocessed.csv"
OUT_DIR = QC_PLOT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

INSTITUTIONS = ["ECN", "IVW", "JKU", "KIT", "KUL", "RISE", "TUM", "UOB", "UTW", "WMG"]
MATERIALS = ["CF4012K", "CF5012K", "CF503K", "CF5050K", "CF6012K"]
MAT_COLOR = dict(zip(MATERIALS, plt.cm.tab10.colors[:5]))


def read_curve(path):
    gaps, forces = [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                gaps.append(float(row["gap_mm"]))
                forces.append(float(row["force_N"]))
            except (KeyError, ValueError):
                continue
    return gaps, forces


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    by_inst = defaultdict(list)
    for e in manifest:
        by_inst[e["institution"]].append(e)

    # ---- Figure 1: sanitized curves, one panel per institution ----
    fig_width_in = 20  # figsize=(20, 32) below
    include_width_frac = 0.50  # Fig. 1 of the article is set at 0.50 \textwidth
    title_fs, tick_fs = ps.font_sizes(fig_width_in, include_width_frac)
    title_fs, tick_fs = 0.8 * title_fs, 0.8 * tick_fs  # 20 % smaller than the shared-style target
    suptitle_fs = title_fs
    legend_fs = title_fs
    axis_label_fs = title_fs

    non_ivw_forces = [
        f
        for inst in INSTITUTIONS if inst != "IVW"
        for e in by_inst.get(inst, [])
        for f in read_curve(CURVES_ROOT / e["output_file"])[1]
    ]
    y_min, y_max = min(non_ivw_forces), max(non_ivw_forces)

    fig, axes = plt.subplots(5, 2, figsize=(20, 32), sharex=False, sharey=True)
    axes = axes.T.flatten()  # transpose: fill down column 1, then column 2
    for i, (ax, inst) in enumerate(zip(axes, INSTITUTIONS)):
        entries = by_inst.get(inst, [])
        for e in entries:
            gaps, forces = read_curve(CURVES_ROOT / e["output_file"])
            if len(gaps) < 2:
                continue
            color = MAT_COLOR.get(e["material_grade"], "gray")
            ax.plot(gaps, list(np.array(forces)/1000.0), color=color, alpha=0.15, linewidth=2)
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.6)
        ax.invert_xaxis()
        # insert institution label
        ax.text(
            0.05, 0.85,
            f"{inst}  ({len(entries)} tests)",
            transform=ax.transAxes,
            fontsize=title_fs,
            color="black",
            verticalalignment="bottom",
            horizontalalignment="left"
        )
        # axes are filled column-major, 5 rows per column: only the bottom
        # row of each column gets x tick labels.
        row_in_col = i % 5
        if row_in_col != 4:
            ax.tick_params(labelbottom=False)
        ax.tick_params(labelsize=tick_fs)
        # fixed tick spacing: 2 mm on x, 25 kN on y
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.set_ylim(y_min/1000.0, y_max/1000.0)
    for ax in axes[:5]:
        ax.set_ylabel("Force (kN)", fontsize=axis_label_fs)
    handles = [plt.Line2D([0], [0], color=MAT_COLOR[m], lw=2, label=m) for m in MATERIALS]
    # material key in two columns inside axes[5] (RISE, top panel of the
    # right-hand column)
    axes[5].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.80), ncol=2,
                   fontsize=legend_fs * 0.8, frameon=False, handlelength=1.2,
                   labelspacing=0.3, columnspacing=0.8, borderaxespad=0.0)
    # one shared x label centred under both columns
    fig.tight_layout(w_pad=3.0, rect=[0, 0.025, 1, 1])
    fig.supxlabel("Residual gap (mm)", fontsize=axis_label_fs, y=0.004)
    out1 = OUT_DIR / "harmonized_curves_by_institution.png"
    fig.savefig(out1, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: IVW only, own y-scale ----
    fig2, ax2 = plt.subplots(figsize=(9, 7))
    for e in by_inst.get("IVW", []):
        gaps, forces = read_curve(CURVES_ROOT / e["output_file"])
        if len(gaps) < 2:
            continue
        color = MAT_COLOR.get(e["material_grade"], "gray")
        ax2.plot(gaps, forces, color=color, alpha=0.2, linewidth=0.7)
    ax2.axhline(0, color="black", linewidth=0.8, alpha=0.7)
    ax2.invert_xaxis()
    ax2.set_xlabel("Residual gap (mm)")
    ax2.set_ylabel("Force (N)")
    ax2.set_title(
        f"IVW only, own y-scale -- {len(by_inst.get('IVW', []))} sanitized curves",
        fontsize=12,
    )
    ax2.legend(handles=handles, fontsize=9, loc="upper right")
    fig2.tight_layout()
    out2 = OUT_DIR / "harmonized_curves_IVW_zoomed.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    plt.close(fig2)

    # ---- Figure 3: baseline correction magnitude by institution ----
    fig3, ax3 = plt.subplots(figsize=(11, 6))
    data, labels = [], []
    for inst in INSTITUTIONS:
        vals = [float(e["baseline_correction_N"]) for e in by_inst.get(inst, [])
                if e.get("baseline_applied") == "True" and e.get("baseline_correction_N")]
        if vals:
            data.append(vals)
            labels.append(f"{inst}\n(n={len(vals)})")
    bp = ax3.boxplot(data, tick_labels=labels, showfliers=True, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfe3f7")
    ax3.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax3.axhline(500, color="red", linewidth=0.8, linestyle="--", alpha=0.6, label="500N reference")
    ax3.axhline(-500, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
    ax3.set_ylabel("Applied pre-contact baseline correction (N)")
    ax3.set_title("Pre-contact baseline correction actually applied, by institution", fontsize=13)
    ax3.legend(fontsize=9)
    fig3.tight_layout()
    out3 = OUT_DIR / "baseline_correction_by_institution.png"
    fig3.savefig(out3, dpi=140, bbox_inches="tight")
    plt.close(fig3)

    # ---- Figure 4: crop shortfall (gap_min_mm - target_gap_mm) by institution ----
    fig4, ax4 = plt.subplots(figsize=(11, 6))
    data4, labels4 = [], []
    for inst in INSTITUTIONS:
        vals = [float(e["gap_min_mm"]) - float(e["target_gap_mm"]) for e in by_inst.get(inst, [])]
        if vals:
            data4.append(vals)
            labels4.append(f"{inst}\n(n={len(vals)})")
    bp4 = ax4.boxplot(data4, tick_labels=labels4, showfliers=True, patch_artist=True)
    for patch in bp4["boxes"]:
        patch.set_facecolor("#d8f0d0")
    ax4.axhline(0, color="black", linewidth=0.8, alpha=0.6, label="force peaked exactly at nominal target")
    ax4.set_ylabel("gap_min_mm (after crop) - target_gap_mm  (mm)")
    ax4.set_title(
        "Crop shortfall: how far above nominal target the force peak occurred, by "
        "institution",
        fontsize=12,
    )
    ax4.legend(fontsize=9)
    fig4.tight_layout()
    out4 = OUT_DIR / "crop_shortfall_by_institution.png"
    fig4.savefig(out4, dpi=140, bbox_inches="tight")
    plt.close(fig4)

    n_total = sum(len(v) for v in by_inst.values())
    n_steep = sum(1 for e in manifest if e.get("steep_crop_flag") == "True")
    print(f"Wrote {out1}\nWrote {out2}\nWrote {out3}\nWrote {out4}")
    print(f"{n_total} specimens plotted, {n_steep} steep-crop-flagged")

    log(
        "08-qc-plot-postprocessed-curves: plotted all %d sanitized curves to "
        "figures/qc/%s (and 3 companion QC figures) for visual inspection."
        % (n_total, out1.name)
    )


if __name__ == "__main__":
    main()
