"""
18-specimen-height-mass-variability.py

Purpose
-------
Variability of specimen initial height and mass, and its association with
work per volume.

A  Crossed random-effects variance components (institution, roll) of initial
   height, mass and density after removing material (fixed effect), headline
   condition 50 x 50 mm^2 / 3 mm, IVW excluded (the specimen set of stage 15).
   REML, statsmodels MixedLM with variance components.
B  Within-cell coefficient of variation of height and mass: per institution
   (pooled within-cell SD relative to the institution's mean; cell =
   institution x material x size x closing distance) and the median over all
   cells. All specimens with a valid work per volume (IVW and KUL's 100 x 100
   mm^2 specimens included).
C  Association of mean height and mean work per volume (both z-scored within
   material): Pearson over institution x material cells and Spearman over
   institution means (50 x 50 mm^2, 3 mm, IVW excluded).

D  Height-adjusted ASTM E691: work per volume is adjusted to the material's mean initial height,
   ln W_adj = ln W - b (ln h - mean ln h of the material), with b the pooled within-cell (institution x
   material) slope of ln W on ln h per specimen size; E691 statistics (same core and selection as stage 10:
   3 mm, IVW excluded, KUL's 100 x 100 mm^2 excluded) are recomputed on the adjusted values, mean over the
   five materials. Panels: all laboratories at each size, and the matched laboratories.

Input:
    results/03_specimens_clustering.csv, results/05_specimens_with_work.csv
Output:
    results/18_height_mass_density_variance_components.csv
    results/18_height_mass_within_cell_cv.csv
    results/18_height_wpv_association.csv
    results/18_height_adjusted_e691.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from _log import log
from _tables import write_table

try:
    from _paths import RESULTS_DIR
except ImportError:  # fallback: results/ next to this script
    RESULTS_DIR = Path(__file__).resolve().parent / "results"

warnings.filterwarnings("ignore")


def part_components():
    a = pd.read_csv(RESULTS_DIR / "03_specimens_clustering.csv", dtype={"test_id": str})
    for k in ("specimen_height_mm", "specimen_weight_g", "initial_density_kg_m3"):
        a[k] = pd.to_numeric(a[k], errors="coerce")
    a = a[(a.institution != "IVW") & (a.sample_size == "50x50")
          & (pd.to_numeric(a.tool_closing_distance_mm, errors="coerce") == 3)]
    a = a.dropna(subset=["specimen_height_mm", "material_roll_id"]).copy()
    a["one"] = 1
    rows = []
    for var, name in (("specimen_height_mm", "height"), ("specimen_weight_g", "mass"), ("initial_density_kg_m3", "density")):
        s = a.dropna(subset=[var])
        m = sm.MixedLM.from_formula(f"{var} ~ C(material_grade)", groups="one", re_formula="0", data=s,
                                    vc_formula={"inst": "0+C(institution)", "roll": "0+C(material_roll_id)"}).fit(reml=True, method="lbfgs")
        vi, vr = m.vcomp
        ve = m.scale
        t = vi + vr + ve
        rows.append(dict(variable=name, n_specimens=len(s), n_institutions=s.institution.nunique(), n_rolls=s.material_roll_id.nunique(),
                         institution_pct=100 * vi / t, roll_pct=100 * vr / t, residual_pct=100 * ve / t))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "18_height_mass_density_variance_components.csv")
    return T


def part_cv():
    d = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv")
    d = d[d.work_per_volume_MJ_m3.notna() & d.specimen_height_mm.notna()].copy()
    d["cell"] = d.institution + "|" + d.material_grade + "|" + d.sample_size + "|" + d.tool_closing_distance_mm.astype(str)
    rows = []
    for inst, x in d.groupby("institution"):
        k = x.cell.nunique()
        dof = len(x) - k
        sh = np.sqrt(((x.specimen_height_mm - x.groupby("cell").specimen_height_mm.transform("mean")) ** 2).sum() / dof)
        sw = np.sqrt(((x.specimen_weight_g - x.groupby("cell").specimen_weight_g.transform("mean")) ** 2).sum() / dof)
        rows.append(dict(scope=inst, n_specimens=len(x), n_cells=k,
                         height_cv_pct=100 * sh / x.specimen_height_mm.mean(), mass_cv_pct=100 * sw / x.specimen_weight_g.mean()))
    c = d.groupby("cell").agg(h=("specimen_height_mm", lambda v: 100 * v.std() / v.mean()),
                              w=("specimen_weight_g", lambda v: 100 * v.std() / v.mean()))
    rows.append(dict(scope="median over all cells", n_specimens=len(d), n_cells=len(c),
                     height_cv_pct=c.h.median(), mass_cv_pct=c.w.median()))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "18_height_mass_within_cell_cv.csv")
    return T


def part_association():
    d = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv")
    d = d[d.work_per_volume_MJ_m3.notna() & d.specimen_height_mm.notna()]
    s = d[(d.sample_size == "50x50") & (d.tool_closing_distance_mm == 3) & (d.institution != "IVW")]
    c = s.groupby(["institution", "material_grade"]).agg(h=("specimen_height_mm", "mean"), w=("work_per_volume_MJ_m3", "mean"),
                                                         roll=("material_roll_id", "first")).reset_index()
    for v in "hw":
        c[v + "z"] = c.groupby("material_grade")[v].transform(lambda x: (x - x.mean()) / x.std())
    r, p = stats.pearsonr(c.hz, c.wz)
    i = c.groupby("institution")[["hz", "wz"]].mean()
    rho, p2 = stats.spearmanr(i.hz, i.wz)
    # within roll groups: cell z-scores with the mean of their material x roll group removed
    for v in ("hz", "wz"):
        c[v + "_within_roll"] = c[v] - c.groupby(["material_grade", "roll"])[v].transform("mean")
    r3, p3 = stats.pearsonr(c.hz_within_roll, c.wz_within_roll)
    T = pd.DataFrame([dict(level="institution x material cells", statistic="Pearson r", n=len(c), value=r, p_value=p),
                      dict(level="institution means", statistic="Spearman rho", n=len(i), value=rho, p_value=p2),
                      dict(level="institution x material cells, roll-group means removed", statistic="Pearson r", n=len(c), value=r3, p_value=p3)])
    write_table(T, RESULTS_DIR / "18_height_wpv_association.csv")
    return T


def e691_stats(groups):
    """ASTM E691 core on arrays (as stage 10 / 17): between-laboratory share, CV_R, CV_L, CV_r (all in %)."""
    n = np.array([len(v) for v in groups]); p = len(groups); N = n.sum()
    xb = np.array([v.mean() for v in groups]); sd = np.array([v.std(ddof=1) for v in groups])
    gm = (n * xb).sum() / N; d = xb - gm
    sr = np.sqrt(((n - 1) * sd**2).sum() / (n - 1).sum()); sx = np.sqrt((d**2).sum() / (p - 1))
    sL2 = max(0.0, sx**2 - sr**2 / ((N - (n**2).sum() / N) / (p - 1))); sR = np.sqrt(sL2 + sr**2)
    return np.array([100 * sL2 / sR**2, 100 * sR / gm, 100 * np.sqrt(sL2) / gm, 100 * sr / gm])


def part_height_adjusted_e691():
    d = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv")
    d = d[(d.institution != "IVW") & (pd.to_numeric(d.tool_closing_distance_mm, errors="coerce") == 3)].copy()
    d["W"] = pd.to_numeric(d.work_per_volume_MJ_m3, errors="coerce"); d["h"] = pd.to_numeric(d.specimen_height_mm, errors="coerce")
    d = d.dropna(subset=["W", "h"])
    d = d[~((d.institution == "KUL") & (d.sample_size == "100x100"))]
    d["lw"], d["lh"] = np.log(d.W), np.log(d.h)
    matched = ["KIT", "TUM", "UTW", "WMG"]
    rows = []
    for panel, labs in (("all laboratories", None), ("matched laboratories", matched)):
        for size in ("50x50", "100x100"):
            x = d[d.sample_size == size]
            if labs:
                x = x[x.institution.isin(labs)]
            keys = ["institution", "material_grade"]
            u = x.lh - x.groupby(keys).lh.transform("mean"); v = x.lw - x.groupby(keys).lw.transform("mean")
            b = float((u * v).sum() / (u * u).sum())
            x = x.assign(Wadj=np.exp(x.lw - b * (x.lh - x.groupby("material_grade").lh.transform("mean"))))
            res = {}
            for col, tag in (("W", "unadjusted"), ("Wadj", "height_adjusted")):
                st = np.mean([e691_stats([g[col].values for _, g in m.groupby("institution")])
                              for _, m in x.groupby("material_grade")], axis=0)
                res.update({f"between_lab_share_pct_{tag}": st[0], f"cv_R_pct_{tag}": st[1], f"cv_L_pct_{tag}": st[2], f"cv_rep_pct_{tag}": st[3]})
            rows.append(dict(panel=panel, sample_size=size, n_specimens=len(x), within_cell_elasticity=b, **res))
    T = pd.DataFrame(rows)
    write_table(T, RESULTS_DIR / "18_height_adjusted_e691.csv")
    return T


def main():
    A, B, C, D = part_components(), part_cv(), part_association(), part_height_adjusted_e691()
    print(A.round(1).to_string(index=False)); print(B.round(1).to_string(index=False)); print(C.round(3).to_string(index=False)); print(D.round(1).T.to_string(header=False))
    h = A.set_index("variable").loc["height"]
    log("18-specimen-height-mass-variability: height variance (50x50, 3 mm, IVW excluded, %d specimens): roll %.0f%%, institution %.0f%%, residual %.0f%%; "
        "median within-cell CV of height %.1f%%, mass %.1f%%; institution-mean Spearman rho(height, work per volume) = %.2f. -> 18_*.csv."
        % (h.n_specimens, h.roll_pct, h.institution_pct, h.residual_pct, B.iloc[-1].height_cv_pct, B.iloc[-1].mass_cv_pct, C.iloc[1].value))


if __name__ == "__main__":
    main()
