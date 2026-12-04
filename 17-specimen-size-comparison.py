"""
17-specimen-size-comparison.py

Purpose
-------
Compare the two specimen sizes (50 x 50 and 100 x 100 mm^2) at 3 mm closing
distance on the same laboratories.

Common selection (as in the article): IVW and KUL's 100 x 100 mm^2 data are
left out; valid work per volume only; closing distance 3 mm. The matched
laboratories are those that tested every material at both sizes: KIT, TUM, UTW,
WMG. KUL's 100 x 100 mm^2 cells enter only the sensitivity analysis.

Parts
-----
A  Matched-laboratory ASTM E691. The E691 core is the one of
   stage 10; the all-laboratory version is computed first and checked against
   stage 10's tables (the stage stops if they differ).
B  Within-laboratory CV ratio. Cell = laboratory x material with valid data at
   both sizes; effect y = ln(CV_100 / CV_50). Var(y) = sum over sizes of
   1/(2(n-1)) + CV^2/n (delta method); inverse-variance (fixed-effect)
   weights; the unweighted geometric mean is reported alongside; Cochran's Q
   tests whether the cells scatter more than sampling noise. The 95% interval
   is a percentile interval of a laboratory bootstrap (laboratories resampled with their
   cells, 20,000 draws, seed 0). Per-laboratory ratios, weight shares and
   leave-one-laboratory-out ratios are tabulated. Sensitivity: KUL's five
   100 x 100 mm^2 cells added.
C  Ratio of cell means (100 x 100 over 50 x 50), same cells and bootstrap.
D  Specimen-height adjustment. Within-cell relative deviations of work per
   volume are regressed on relative height deviations (pooled slope per size,
   cells with >= 3 specimens); the CV ratio is recomputed from the residuals
   (one degree of freedom lost per cell) and compared with the unadjusted ratio
   on the same specimens (cells with >= 3 specimens with recorded height at
   both sizes; 10,000 bootstrap draws, seed 0).
E  Force level and load-cell utilization (mean peak force relative to the
   load-cell capacity) per laboratory; only cells with a recorded capacity
   value enter (this drops TUM).
G  Laboratory bootstrap of the E691 statistics: laboratories are resampled with
   replacement, jointly across the five materials (a laboratory's cells move together), and the mean over
   materials of the between-laboratory share and of CV_R, CV_rep and CV_L is recomputed (5,000 draws, seed 0);
   percentile intervals. Panels: all laboratories at each size, and the matched laboratories, for which the
   change from 50 x 50 to 100 x 100 mm^2 is bootstrapped with the same resampled laboratories at both sizes.
F  Force-offset (tare) uncertainty: the within-cell SD of the baseline
   correction removed before each test, times the stroke used in the work
   integral, relative to the mean total work, as a share of the observed
   within-cell variance.

Input:
    results/05_specimens_with_work.csv,
    results/10_e691_headline_50x50_3mm.csv, results/10_e691_secondary_100x100_3mm.csv (check only)
Output:
    results/17_size_matched_e691.csv           (A: E691 per material and size; 'all' and 'matched' panels)
    results/17_size_matched_e691_summary.csv   (A: mean over the five materials)
    results/17_size_paired_cell_cv.csv         (B, C: cell table)
    results/17_size_within_lab_cv_ratio.csv    (B: pooled CV ratio, interval, Q; matched and with KUL)
    results/17_size_per_laboratory.csv         (B: per-laboratory ratio, weight share, leave-one-out)
    results/17_size_mean_ratio.csv             (C: ratio of cell means)
    results/17_size_height_adjustment.csv      (D)
    results/17_size_force_utilization.csv      (E)
    results/17_size_tare_offset_cells.csv      (F)
    results/17_size_e691_bootstrap.csv         (G)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _log import log
from _tables import write_table

try:
    from _paths import RESULTS_DIR
except ImportError:  # fallback: results/ next to this script
    RESULTS_DIR = Path(__file__).resolve().parent / "results"

MATCHED = ["KIT", "TUM", "UTW", "WMG"]
N_BOOT, N_BOOT_HEIGHT, N_BOOT_E691, SEED = 20_000, 10_000, 5_000, 0
ALPHA = 0.005  # E691 critical values, as in stage 10


# ---------------------------------------------------------------- data
def load():
    raw = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv", dtype={"test_id": str})
    raw = raw[raw.institution != "IVW"].copy()
    for src, dst in [("work_per_volume_MJ_m3", "W"), ("tool_closing_distance_mm", "cd"),
                     ("specimen_height_mm", "h"), ("force_max_N", "F"), ("load_cell_capacity_kN", "cap"),
                     ("baseline_correction_N", "off"), ("work_total_mJ", "Wtot")]:
        raw[dst] = pd.to_numeric(raw[src], errors="coerce")
    raw["travel"] = pd.to_numeric(raw.gap_max_mm, errors="coerce") - pd.to_numeric(raw.gap_min_mm, errors="coerce")
    d3 = raw[(raw.cd == 3) & raw.W.notna()]
    kul100 = (d3.institution == "KUL") & (d3.sample_size == "100x100")
    return d3[~kul100].copy(), d3  # (standard selection, incl. KUL 100x100)


# ---------------------------------------------------------------- A: E691
def h_crit(p):
    t = stats.t.ppf(1 - ALPHA / 2, p - 2)
    return (p - 1) * t / np.sqrt(p * (t**2 + p - 2))


def k_crit(N, p, n_i):
    p_i = (N - p) / (n_i - 1)
    F = stats.f.ppf(1 - ALPHA, n_i - 1, N - p - n_i + 1)
    return np.sqrt(p_i / (1 + (p_i - 1) / F))


def e691(sub):
    g = {i: v["W"].values for i, v in sub.groupby("institution")}
    p = len(g); n = {i: len(v) for i, v in g.items()}; N = sum(n.values())
    xb = {i: v.mean() for i, v in g.items()}
    s = {i: (v.std(ddof=1) if len(v) > 1 else 0.0) for i, v in g.items()}
    gm = sum(n[i] * xb[i] for i in g) / N
    d = {i: xb[i] - gm for i in g}
    sr = np.sqrt(sum((n[i] - 1) * s[i] ** 2 for i in g) / sum(n[i] - 1 for i in g))
    sx = np.sqrt(sum(d[i] ** 2 for i in g) / (p - 1))
    nstar = (N - sum(n[i] ** 2 for i in g) / N) / (p - 1)
    sL2 = max(0.0, sx**2 - sr**2 / nstar)
    sR = np.sqrt(sL2 + sr**2)
    hc = h_crit(p)
    return dict(p=p, N=N, laboratories=",".join(sorted(g)), mean=gm, s_r=sr, s_L=np.sqrt(sL2), s_R=sR,
                pct_between=100 * sL2 / sR**2, cv_r=100 * sr / gm, cv_L=100 * np.sqrt(sL2) / gm, cv_R=100 * sR / gm,
                h_flags=",".join(i for i in g if abs(d[i] / sx) > hc),
                k_flags=",".join(i for i in g if s[i] / sr > k_crit(N, p, n[i])))


def part_e691(d3):
    mats = sorted(d3.material_grade.unique())
    rows = []
    for panel in ("all", "matched"):
        for size in ("50x50", "100x100"):
            for m in mats:
                sub = d3[d3.material_grade == m]
                if panel == "matched":
                    both = set(sub[sub.sample_size == "50x50"].institution) & set(sub[sub.sample_size == "100x100"].institution)
                    sub = sub[sub.institution.isin(both)]
                r = e691(sub[sub.sample_size == size][["institution", "W"]])
                rows.append(dict(panel=panel, sample_size=size, material=m, **r))
    R = pd.DataFrame(rows)
    # check: the all-laboratory version must reproduce the tables of stage 10
    for size, f in (("50x50", "10_e691_headline_50x50_3mm.csv"), ("100x100", "10_e691_secondary_100x100_3mm.csv")):
        t = pd.read_csv(RESULTS_DIR / f).set_index("material")
        a = R[(R.panel == "all") & (R.sample_size == size)].set_index("material")
        for col, ref in (("N", "N"), ("p", "p"), ("s_r", "s_r"), ("s_L", "s_L"), ("s_R", "s_R"), ("pct_between", "pct_between")):
            if not np.allclose(a[col].astype(float), t.loc[a.index, ref].astype(float), atol=0.051 if col == "pct_between" else 6e-4):
                sys.exit(f"stage 17: E691 re-implementation does not reproduce {f} ({col})")
    S = (R.groupby(["panel", "sample_size"])[["pct_between", "cv_r", "cv_L", "cv_R"]].mean().reset_index())
    S.insert(2, "n_materials", R.groupby(["panel", "sample_size"]).size().values)
    write_table(R, RESULTS_DIR / "17_size_matched_e691.csv")
    write_table(S, RESULTS_DIR / "17_size_matched_e691_summary.csv")
    return R, S


# ---------------------------------------------------------------- B, C: cell table, ratios
def cell_table(d3all):
    d = d3all  # includes KUL 100x100 (flagged)
    st = (d.groupby(["institution", "material_grade", "sample_size"]).W
            .agg(n="count", mean="mean", sd="std").reset_index())
    st["cv"] = 100 * st.sd / st["mean"]
    a, b = st[st.sample_size == "50x50"], st[st.sample_size == "100x100"]
    c = a.merge(b, on=["institution", "material_grade"], suffixes=("50", "100"))
    c["y"] = np.log(c.cv100 / c.cv50)
    v = lambda n, cv: 1 / (2 * (n - 1)) + (cv / 100) ** 2 / n
    c["var"] = v(c.n50, c.cv50) + v(c.n100, c.cv100)
    c["mean_ratio"] = c.mean100 / c.mean50
    c["kul_sensitivity_only"] = c.institution == "KUL"
    return c.rename(columns={"material_grade": "material"}).drop(columns=["sample_size50", "sample_size100", "sd50", "sd100"])


def lab_sums(C, col_w, col_y):
    labs = list(C.institution.unique())
    g = C.assign(wy=C[col_w] * C[col_y]).groupby("institution", sort=False)
    return labs, g[col_w].sum().loc[labs].values, g.wy.sum().loc[labs].values, g[col_y].sum().loc[labs].values, g[col_y].size().loc[labs].values


def boot(C, kind, rng, B):
    """Laboratory bootstrap (laboratories drawn with replacement, all their cells kept); percentile interval of
    exp(estimate). kind: 'weighted' (inverse-variance) or 'unweighted' (mean of y)."""
    C = C.assign(w=1 / C["var"])
    labs, W, WY, Y, K = lab_sums(C, "w", "y")
    out = np.empty(B)
    for b in range(B):
        i = rng.choice(len(labs), len(labs))
        out[b] = WY[i].sum() / W[i].sum() if kind == "weighted" else Y[i].sum() / K[i].sum()
    return np.exp(np.percentile(out, [2.5, 97.5]))


def est(D):
    w = 1 / D["var"]
    return float((w * D.y).sum() / w.sum())


def summarize(C, label, rng):
    labs = C.institution.unique()
    w = 1 / C["var"]
    m = est(C)
    ci_u, ci_w = boot(C, "unweighted", rng, N_BOOT), boot(C, "weighted", rng, N_BOOT)
    # DerSimonian-Laird random-effects estimate: between-cell variance tau^2 from Cochran's Q,
    # weights 1 / (var + tau^2); equals the fixed-effect (inverse-variance) estimate when Q <= df.
    q = float((w * (C.y - m) ** 2).sum()); k = len(C)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w_re = 1 / (C["var"] + tau2)
    m_re = float((w_re * C.y).sum() / w_re.sum())
    row = {"set": label, "n_laboratories": len(labs), "n_cells": len(C),
           "ratio_unweighted": float(np.exp(C.y.mean())), "ratio_unweighted_ci_lo": ci_u[0], "ratio_unweighted_ci_hi": ci_u[1],
           "ratio_weighted": float(np.exp(m)), "ratio_weighted_ci_lo": ci_w[0], "ratio_weighted_ci_hi": ci_w[1],
           "ratio_random_effects_DL": float(np.exp(m_re)), "tau2_DL": tau2,
           "cochran_q": q, "q_df": k - 1, "n_bootstrap": N_BOOT,
           "cells_cv_lower_at_100": int((C.y < 0).sum())}
    per = [{"set": label, "laboratory": l, "n_cells": int((C.institution == l).sum()),
            "weight_share_pct": float(100 * w[C.institution == l].sum() / w.sum()),
            "ratio_weighted": float(np.exp(est(C[C.institution == l]))),
            "ratio_weighted_without_laboratory": float(np.exp(est(C[C.institution != l])))} for l in labs]
    return row, per


def part_ratios(cells):
    matched = cells[cells.institution.isin(MATCHED)]
    with_kul = cells[cells.institution.isin(MATCHED + ["KUL"])]
    rng = np.random.default_rng(SEED)
    r1, p1 = summarize(matched, "matched laboratories (KIT, TUM, UTW, WMG)", rng)
    r2, p2 = summarize(with_kul, "matched laboratories plus KUL (sensitivity)", rng)
    write_table(pd.DataFrame([r1, r2]), RESULTS_DIR / "17_size_within_lab_cv_ratio.csv")
    write_table(pd.DataFrame(p1 + p2), RESULTS_DIR / "17_size_per_laboratory.csv")
    # C: ratio of cell means, matched laboratories only, fresh generator (same seed) as the CV bootstrap
    c = matched.assign(lr=np.log(matched.mean_ratio))
    labs = list(c.institution.unique()); g = c.groupby("institution", sort=False).lr
    S, K = g.sum().loc[labs].values, g.size().loc[labs].values
    rng = np.random.default_rng(SEED)
    bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.choice(len(labs), len(labs)); bs[b] = S[i].sum() / K[i].sum()
    lo, hi = np.exp(np.percentile(bs, [2.5, 97.5]))
    rows = [{"scope": "all matched cells", "n_cells": len(c), "geometric_mean_ratio": float(np.exp(c.lr.mean())),
             "ci_lo": lo, "ci_hi": hi, "cells_ratio_above_1": int((c.mean_ratio > 1).sum()), "n_bootstrap": N_BOOT}]
    rows += [{"scope": l, "n_cells": int(len(x)), "geometric_mean_ratio": float(np.exp(x.lr.mean())),
              "ci_lo": np.nan, "ci_hi": np.nan, "cells_ratio_above_1": int((x.mean_ratio > 1).sum()), "n_bootstrap": 0}
             for l, x in c.groupby("institution")]
    write_table(pd.DataFrame(rows), RESULTS_DIR / "17_size_mean_ratio.csv")
    return r1, r2, rows[0]


# ---------------------------------------------------------------- D: height adjustment
def part_height(d3):
    d = d3[d3.institution.isin(MATCHED)].dropna(subset=["h"])
    keys = ["institution", "material_grade"]
    parts, rows = [], []
    for size, g in d.groupby("sample_size"):
        g = g.copy()
        g["Wc"] = g.W / g.groupby(keys).W.transform("mean") - 1
        g["hc"] = g.h / g.groupby(keys).h.transform("mean") - 1
        ok = g.groupby(keys).W.transform("count") >= 3
        b = np.polyfit(g[ok].hc, g[ok].Wc, 1)[0]
        g["resid"] = g.Wc - b * g.hc
        rows.append(dict(quantity=f"pooled elasticity d(rel. W)/d(rel. h), {size}", value=b, n=int(ok.sum())))
        parts.append(g)
    R = pd.concat(parts)
    cells = []
    for (i, m), g in R.groupby(keys):
        a, b_ = g[g.sample_size == "50x50"], g[g.sample_size == "100x100"]
        if len(a) >= 3 and len(b_) >= 3:
            cells.append((i, m, len(a), len(b_), 100 * a.W.std(ddof=1) / a.W.mean(), 100 * b_.W.std(ddof=1) / b_.W.mean(),
                          100 * a.resid.std(ddof=1), 100 * b_.resid.std(ddof=1)))
    C = pd.DataFrame(cells, columns=["inst", "mat", "n50", "n100", "cv50", "cv100", "rcv50", "rcv100"])

    def wratio(c50, c100, loss):
        y = np.log(c100 / c50)
        v = lambda n, cv: 1 / (2 * (n - 1 - loss)) + (cv / 100) ** 2 / n
        w = 1 / (v(C.n50, c50) + v(C.n100, c100))
        labs = list(C.inst.unique())
        idx = [np.where(C.inst == l)[0] for l in labs]
        wy, ww = w.values * y.values, w.values
        S, W = np.array([wy[i].sum() for i in idx]), np.array([ww[i].sum() for i in idx])
        rng = np.random.default_rng(SEED)
        bs = np.empty(N_BOOT_HEIGHT)
        for b in range(N_BOOT_HEIGHT):
            k = rng.choice(len(labs), len(labs)); bs[b] = S[k].sum() / W[k].sum()
        return float(np.exp((w * y).sum() / w.sum())), *np.exp(np.percentile(bs, [2.5, 97.5]))
    r0, r1 = wratio(C.cv50, C.cv100, 0), wratio(C.rcv50, C.rcv100, 1)
    for name, r in (("CV ratio 100/50, unadjusted, same specimens", r0), ("CV ratio 100/50, height-adjusted", r1)):
        rows.append(dict(quantity=name, value=r[0], ci_lo=r[1], ci_hi=r[2], n=len(C)))
    write_table(pd.DataFrame(rows), RESULTS_DIR / "17_size_height_adjustment.csv")
    return r0, r1, len(C)


# ---------------------------------------------------------------- E: force level and utilization
def part_force(d3):
    d = d3[d3.institution.isin(MATCHED)]
    g = d.groupby(["institution", "material_grade", "sample_size"]).agg(
        n=("W", "count"), mean=("W", "mean"), sd=("W", "std"), Fmax=("F", "mean"), cap=("cap", "first")).reset_index()
    g["cv"] = 100 * g.sd / g["mean"]
    g = g[g.n >= 3]
    g["util"] = g.Fmax / (g.cap * 1000)
    g = g[g.cap.notna()]  # cells with a recorded capacity value (drops TUM)
    both = g.groupby(["institution", "material_grade"]).sample_size.nunique()
    g = g.set_index(["institution", "material_grade"]).loc[both[both == 2].index].reset_index()
    rows = []
    for l, x in g.groupby("institution"):
        a, b = x[x.sample_size == "50x50"], x[x.sample_size == "100x100"]
        c50, c100 = np.exp(np.log(a.cv).mean()), np.exp(np.log(b.cv).mean())
        rows.append(dict(laboratory=l, n_cells=len(a), load_cell_capacity_kN=a.cap.iloc[0],
                         mean_peak_force_kN_50x50=a.Fmax.mean() / 1e3, mean_peak_force_kN_100x100=b.Fmax.mean() / 1e3,
                         utilization_pct_50x50=100 * a.util.mean(), utilization_pct_100x100=100 * b.util.mean(),
                         geometric_mean_cv_50x50=c50, geometric_mean_cv_100x100=c100, cv_ratio=c100 / c50))
    a, b = g[g.sample_size == "50x50"], g[g.sample_size == "100x100"]
    rows.append(dict(laboratory="all three", n_cells=len(a), load_cell_capacity_kN=np.nan,
                     mean_peak_force_kN_50x50=a.Fmax.mean() / 1e3, mean_peak_force_kN_100x100=b.Fmax.mean() / 1e3,
                     utilization_pct_50x50=100 * a.util.mean(), utilization_pct_100x100=100 * b.util.mean(),
                     geometric_mean_cv_50x50=np.nan, geometric_mean_cv_100x100=np.nan, cv_ratio=np.nan))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "17_size_force_utilization.csv")
    return T


# ---------------------------------------------------------------- F: force-offset (tare) uncertainty
def part_tare(d3):
    d = d3[d3.institution.isin(MATCHED)].dropna(subset=["off"])
    rows = []
    for (i, m, s), g in d.groupby(["institution", "material_grade", "sample_size"]):
        if len(g) < 3:
            continue
        cv = 100 * g.W.std(ddof=1) / g.W.mean()
        cv_off = 100 * g.off.std(ddof=1) * g.travel.mean() / g.Wtot.mean()
        rows.append(dict(institution=i, material=m, sample_size=s, n=len(g), cv=cv, sd_offset_N=g.off.std(ddof=1),
                         cv_offset=cv_off, share_of_variance_pct=100 * (cv_off / cv) ** 2,
                         cv_without_offset=np.sqrt(max(cv**2 - cv_off**2, 0.0))))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "17_size_tare_offset_cells.csv")
    return T


# ---------------------------------------------------------------- G: laboratory bootstrap of E691 statistics
def part_e691_bootstrap(d3, R):
    cache = {k: g.W.values for k, g in d3.groupby(["institution", "material_grade", "sample_size"])}
    mats = sorted(d3.material_grade.unique())

    def one(groups):  # E691 core on arrays: (pct_between, CV_R, CV_r, CV_L)
        n = np.array([len(v) for v in groups]); p = len(groups); N = n.sum()
        xb = np.array([v.mean() for v in groups]); sd = np.array([v.std(ddof=1) for v in groups])
        gm = (n * xb).sum() / N; d = xb - gm
        sr = np.sqrt(((n - 1) * sd**2).sum() / (n - 1).sum()); sx = np.sqrt((d**2).sum() / (p - 1))
        sL2 = max(0.0, sx**2 - sr**2 / ((N - (n**2).sum() / N) / (p - 1))); sR = np.sqrt(sL2 + sr**2)
        return 100 * sL2 / sR**2, 100 * sR / gm, 100 * sr / gm, 100 * np.sqrt(sL2) / gm

    def stat(labs, size):
        o = [one(g) for g in ([cache[(l, m, size)] for l in labs if (l, m, size) in cache and len(cache[(l, m, size)]) >= 2]
                              for m in mats) if len(g) >= 3]
        return np.mean(o, axis=0)

    names = ["between_lab_share_pct", "cv_R_pct", "cv_rep_pct", "cv_L_pct"]
    labs_of = lambda size: sorted({i for (i, m, z) in cache if z == size})
    rng = np.random.default_rng(SEED)
    rows = []
    for label, labs, size, panel in (("all laboratories, 50x50", labs_of("50x50"), "50x50", "all"),
                                     ("all laboratories, 100x100 (KUL excluded)", labs_of("100x100"), "100x100", "all"),
                                     ("matched laboratories, 50x50", MATCHED, "50x50", "matched"),
                                     ("matched laboratories, 100x100", MATCHED, "100x100", "matched")):
        pt = stat(labs, size)
        ref = R[(R.panel == panel) & (R.sample_size == size)][["pct_between", "cv_R", "cv_r", "cv_L"]].mean().values
        assert np.allclose(pt, ref, atol=1e-6), "bootstrap point estimate differs from the E691 table"
        bs = np.array([stat(list(rng.choice(labs, len(labs))), size) for _ in range(N_BOOT_E691)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        for k, nm in enumerate(names):
            rows.append(dict(panel=label, quantity=nm, n_laboratories=len(labs), estimate=pt[k], ci_lo=lo[k], ci_hi=hi[k], n_bootstrap=N_BOOT_E691))
    dR, dr = [], []
    p50, p100 = stat(MATCHED, "50x50"), stat(MATCHED, "100x100")
    for _ in range(N_BOOT_E691):
        L = list(rng.choice(MATCHED, len(MATCHED)))
        a, b = stat(L, "50x50"), stat(L, "100x100")
        dR.append(b[1] - a[1]); dr.append(b[2] - a[2])
    for nm, pt, v in (("cv_R_pct", p100[1] - p50[1], dR), ("cv_rep_pct", p100[2] - p50[2], dr)):
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append(dict(panel="matched laboratories, change 100x100 minus 50x50", quantity=nm, n_laboratories=len(MATCHED),
                         estimate=pt, ci_lo=lo, ci_hi=hi, n_bootstrap=N_BOOT_E691))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "17_size_e691_bootstrap.csv")
    return T


def main():
    d3, d3all = load()
    R, S = part_e691(d3)
    E = part_e691_bootstrap(d3, R)
    cells = cell_table(d3all)
    write_table(cells, RESULTS_DIR / "17_size_paired_cell_cv.csv")
    r1, r2, mr = part_ratios(cells)
    h0, h1, nh = part_height(d3)
    F = part_force(d3)
    T = part_tare(d3)

    m = S[S.panel == "matched"].set_index("sample_size")
    print(S.round(1).to_string(index=False))
    print(E.round(1).to_string(index=False))
    for r in (r1, r2):
        print(f"{r['set']}: {r['n_cells']} cells, unweighted {r['ratio_unweighted']:.2f} "
              f"[{r['ratio_unweighted_ci_lo']:.2f}, {r['ratio_unweighted_ci_hi']:.2f}], weighted "
              f"{r['ratio_weighted']:.2f} [{r['ratio_weighted_ci_lo']:.2f}, {r['ratio_weighted_ci_hi']:.2f}], "
              f"Q={r['cochran_q']:.1f} on {r['q_df']} df")
    print(f"cell means 100/50: {mr['geometric_mean_ratio']:.2f} [{mr['ci_lo']:.2f}, {mr['ci_hi']:.2f}], "
          f">1 in {mr['cells_ratio_above_1']} of {mr['n_cells']}")
    print(f"height: unadjusted {h0[0]:.2f} [{h0[1]:.2f}, {h0[2]:.2f}], adjusted {h1[0]:.2f} [{h1[1]:.2f}, {h1[2]:.2f}], {nh} cells")
    print(F.round(2).to_string(index=False))
    print(T.groupby(["institution", "sample_size"])[["cv", "cv_offset", "share_of_variance_pct"]].mean().round(1).to_string())
    log("17-specimen-size-comparison: matched laboratories (KIT, TUM, UTW, WMG), 3 mm. E691 CV_R %.1f%% (50x50) vs %.1f%% (100x100), "
        "CV_rep %.1f vs %.1f%%; within-laboratory CV ratio 100/50 %.2f (laboratory-bootstrap 95%% interval %.2f-%.2f; unweighted %.2f), "
        "height-adjusted %.2f; cell-mean ratio %.2f; with KUL added %.2f. -> 17_*.csv."
        % (m.loc["50x50", "cv_R"], m.loc["100x100", "cv_R"], m.loc["50x50", "cv_r"], m.loc["100x100", "cv_r"],
           r1["ratio_weighted"], r1["ratio_weighted_ci_lo"], r1["ratio_weighted_ci_hi"], r1["ratio_unweighted"],
           h1[0], mr["geometric_mean_ratio"], r2["ratio_weighted"]))


if __name__ == "__main__":
    main()
