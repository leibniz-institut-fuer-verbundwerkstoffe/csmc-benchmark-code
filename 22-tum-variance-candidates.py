"""
22-tum-variance-candidates.py

Purpose
-------
Descriptive quantities on TUM's within-laboratory scatter: specimen height scatter, and TUM's mean Mandel k
with subsets of its tests left out. The selection of all other stages is unchanged.

A  Height scatter per institution: median over its cells (institution x material x specimen size x closing
   distance) of the within-cell CV of initial specimen height.
B  Same-roll height comparison: for every material roll and specimen size that TUM and at least one other
   institution tested with >= 3 specimens each, TUM's height SD and mean against those of the other institutions
   on the identical roll.
C  TUM's mean Mandel k (stage 10 definition, mean_mandel_per_institution) with all specimens, without the tests
   whose test-plan comment contains a VIDEO_KEYS keyword (video extensometer), without those whose comment
   contains a PROCESS_KEYS keyword (specimen preparation or test execution), and without both. The matched
   tests are listed.

The 790 statistical specimens are used (IVW and KUL's 100 x 100 mm data excluded).

Input:
    results/05_specimens_with_work.csv, 10-work-per-volume-analysis.py (function mean_mandel_per_institution)
Output:
    results/22_height_scatter_by_institution.csv
    results/22_tum_same_roll_height.csv
    results/22_tum_mean_k_without_noted_tests.csv
    results/22_tum_noted_tests.csv
"""
import contextlib
import importlib.util
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from _log import log
from _tables import write_table

try:
    from _paths import RESULTS_DIR
except ImportError:  # fallback: results/ next to this script
    RESULTS_DIR = Path(__file__).resolve().parent / "results"

warnings.filterwarnings("ignore")

CELL = ["institution", "material_grade", "sample_size", "tool_closing_distance_mm"]
# keywords in TUM's test-plan comments (lower case)
VIDEO_KEYS = ["video", "signal lost", "search area", "mark"]
PROCESS_KEYS = ["interrupt", "fehlt", "turned", "only moved", "fluttering", "blocked"]


def stage10():
    """Import stage 10 (file name starts with a digit) for its E691 definitions of Mandel h and k."""
    spec = importlib.util.spec_from_file_location("stage10", Path(__file__).resolve().parent / "10-work-per-volume-analysis.py")
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def load():
    s = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv", dtype={"test_id": str})
    s = s[(s.institution != "IVW") & s.work_per_volume_MJ_m3.notna()
          & ~((s.institution == "KUL") & (s.sample_size == "100x100"))].copy()
    return s


def part_height_scatter(s):
    h = s[s.specimen_height_mm.notna()]
    g = h.groupby(CELL).specimen_height_mm
    cv = (100 * g.std(ddof=1) / g.mean()).rename("cv").reset_index().dropna()
    T = cv.groupby("institution").cv.agg(n_cells="size", median_height_cv_pct="median").reset_index()
    write_table(T, RESULTS_DIR / "22_height_scatter_by_institution.csv")
    return T


def part_same_roll(s):
    h = s[s.specimen_height_mm.notna()]
    g = h.groupby(["material_grade", "material_roll_id", "sample_size", "institution"]).specimen_height_mm.agg(
        n="size", mean="mean", sd="std").reset_index()
    g = g[g.n >= 3]
    rows = []
    for (mat, roll, size), grp in g.groupby(["material_grade", "material_roll_id", "sample_size"]):
        t, o = grp[grp.institution == "TUM"], grp[grp.institution != "TUM"]
        if len(t) and len(o):
            rows.append(dict(material_grade=mat, material_roll_id=roll, sample_size=size,
                             tum_n=int(t.n.iloc[0]), tum_mean_mm=t["mean"].iloc[0], tum_sd_mm=t.sd.iloc[0],
                             others=",".join(o.institution), others_mean_mm=o["mean"].mean(), others_sd_mm=o.sd.mean(),
                             sd_ratio=t.sd.iloc[0] / o.sd.mean(), mean_difference_mm=t["mean"].iloc[0] - o["mean"].mean()))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "22_tum_same_roll_height.csv")
    return T


def part_mean_k(s, s10):
    d = s.rename(columns={"tool_closing_distance_mm": "closing_distance_mm"}).copy()
    d["value"] = d.work_per_volume_MJ_m3.astype(float)
    c = d.comments.fillna("").str.lower()
    tum = d.institution == "TUM"
    video = tum & c.apply(lambda x: any(k in x for k in VIDEO_KEYS))
    process = tum & ~video & c.apply(lambda x: any(k in x for k in PROCESS_KEYS))
    noted = d[video | process].assign(note_type=np.where(video[video | process], "video extensometer", "preparation/execution"))
    write_table(noted[["institution", "material_grade", "sample_size", "closing_distance_mm", "test_id", "note_type", "comments"]],
                RESULTS_DIR / "22_tum_noted_tests.csv")
    rows = []
    for label, keep in [("all specimens", ~(tum & False)), ("without video-extensometer notes", ~video),
                        ("without preparation/execution notes", ~process), ("without both", ~(video | process))]:
        m = s10.mean_mandel_per_institution(d[keep])
        rows.append(dict(variant=label, n_tum_tests=int((tum & keep).sum()), tum_mean_k=m.loc["TUM", "mean_mandel_k"],
                         tum_mean_h=m.loc["TUM", "mean_mandel_h"], largest_other_mean_k=m.drop("TUM").mean_mandel_k.max()))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "22_tum_mean_k_without_noted_tests.csv")
    return T, int(video.sum()), int(process.sum()), int(tum.sum())


def main():
    s = load()
    A = part_height_scatter(s)
    B = part_same_roll(s)
    C, n_video, n_process, n_tum = part_mean_k(s, stage10())
    a = A.set_index("institution").median_height_cv_pct
    cvar = C.set_index("variant")
    b503 = B[(B.material_grade == "CF503K") & (B.sample_size == "100x100")]
    log("22-tum-variance-candidates: median within-cell height CV TUM %.1f%% (others %.1f-%.1f%%); same roll: TUM height SD larger in %d of %d "
        "comparisons, median ratio %.2f, CF503K 100x100 TUM %+.2f mm thicker; TUM mean k %.2f, without %d video-extensometer and %d "
        "preparation/execution notes (of %d tests) %.2f. -> 22_*.csv."
        % (a["TUM"], a.drop("TUM").min(), a.drop("TUM").max(), int((B.sd_ratio > 1).sum()), len(B), B.sd_ratio.median(),
           b503.mean_difference_mm.iloc[0], cvar.loc["all specimens", "tum_mean_k"], n_video, n_process, n_tum,
           cvar.loc["without both", "tum_mean_k"]))


if __name__ == "__main__":
    main()
