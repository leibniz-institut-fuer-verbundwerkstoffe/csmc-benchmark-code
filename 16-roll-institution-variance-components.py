"""
16-roll-institution-variance-components.py

Purpose
-------
Splits the between-laboratory variance of work per volume into an
institution component and a material-roll component.

Method
------
1. Crossed random-effects model on the specimens of the primary condition
   (50 x 50 mm^2, 3 mm closing distance, IVW excluded, every specimen with a
   valid work per volume), fitted by REML:

       y_ijk = mu_material + u_institution(i) + v_roll(j) + e_ijk

   with independent random intercepts for institution and for roll (roll
   identifiers are unique across materials, so a roll belongs to one grade
   and is shared by two to four institutions) and specimen-to-specimen
   residual e (the repeatability variance s_r^2 of ASTM E691). Shares are
   reported as variance / (institution + roll + residual), i.e. as shares
   of the total (reproducibility) variance; institution + roll together
   correspond to s_L^2 / s_R^2 of ASTM E691.
   Two scales: (a) natural log of work per volume with material as fixed
   effect (shares are relative, CV-like); (b) work per volume z-scored
   within material (equal weight of the five grades, as in stage 12).
2. Uncertainty: parametric bootstrap (percentile interval, B draws from
   the fitted model, refit each time) for every share.
3. Test of the roll component given the institution: likelihood-ratio test
   of the full model against the institution-only model (ML), with the null
   distribution obtained by parametric bootstrap from the institution-only
   model.
4. Bias check of the stage-12 statistic: pooled eta-squared of the institution
   cell means, its bias-corrected version epsilon-squared (adjusted for the
   number of roll groups), and the mean of eta-squared under permutation of
   the roll labels (its null expectation).

5. Robustness checks of the roll share: leave-one-institution-out and
   leave-one-roll-out refits, the same model on the 41 institution x material
   cell means, adjusted R^2 of institution and roll as fixed factors (alone
   and together), and a recovery simulation that draws data with a known
   roll share (0, 10, 35, 40 and 65%) and records the estimated roll share.

Input:
    results/05_specimens_with_work.csv
    results/03_specimens_clustering.csv        (roll id per institution x material)
    results/10_e691_headline_50x50_3mm_per_lab.csv   (per-lab means, as in stage 12)
Output:
    results/16_roll_institution_variance_components.csv
    results/16_roll_eta_bias_check.csv
    results/16_roll_model_checks.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from _log import log
from _tables import write_table

try:
    from _paths import RESULTS_DIR
except ImportError:  # fallback: results/ next to this script
    RESULTS_DIR = Path(__file__).resolve().parent / "results"

EXCLUDED_INSTITUTIONS = {"IVW"}
N_BOOT = 1000
N_PERM = 100_000
RNG_SEED = 20260909
class CrossedModel:
    """Linear model y = X b + Z u + e with independent random intercepts for one or two crossed
    grouping factors (variances su2, sv2) and residual variance se2, fitted by profile REML or ML.
    The residual variance is concentrated out; the two variance ratios are optimised from several
    starting values. Likelihood evaluations use Woodbury identities on the group-indicator matrix."""

    def __init__(self, X, groups):
        self.X = np.asarray(X, float)
        self.n, self.p = self.X.shape
        cols, sizes = [], []
        for g in groups:
            codes = np.unique(np.asarray(g), return_inverse=True)[1]
            Z = np.zeros((self.n, codes.max() + 1))
            Z[np.arange(self.n), codes] = 1.0
            cols.append(Z)
            sizes.append(Z.shape[1])
        self.sizes = sizes
        self.Z = np.hstack(cols)
        self.k = len(groups)
        self.G = self.Z.T @ self.Z
        self.ZX = self.Z.T @ self.X
        self.XX = self.X.T @ self.X

    def _lam_diag(self, lam):
        return np.concatenate([np.full(s, l) for s, l in zip(self.sizes, lam)])

    def _stats(self, y, lam, st):
        Lam = self._lam_diag(lam)
        q = len(Lam)
        B = np.linalg.solve(np.eye(q) + Lam[:, None] * self.G, np.diag(Lam))
        ZX = self.ZX
        A = self.XX - ZX.T @ B @ ZX
        xy = st["Xy"] - ZX.T @ B @ st["Zy"]
        yy = st["yy"] - st["Zy"] @ B @ st["Zy"]
        beta = np.linalg.solve(A, xy)
        rss = float(yy - xy @ beta)
        logdetW = np.linalg.slogdet(np.eye(q) + Lam[:, None] * self.G)[1]
        logdetA = np.linalg.slogdet(A)[1]
        return logdetW, logdetA, rss, beta

    def _yst(self, y):
        return {"Xy": self.X.T @ y, "Zy": self.Z.T @ y, "yy": float(y @ y)}

    def _nll(self, loglam, st, y, reml):
        ldW, ldA, rss, _ = self._stats(y, np.exp(loglam), st)
        dof = self.n - self.p if reml else self.n
        return 0.5 * (dof * np.log(rss / dof) + ldW + (ldA if reml else 0.0) + dof)

    def fit(self, y, reml=True, starts=None):
        y = np.asarray(y, float)
        st = self._yst(y)
        k = self.k
        starts = starts or [[0.0] * k, [-3.0] * k, [2.0] * k] + [[-8.0 if j == i else 0.0 for j in range(k)] for i in range(k)]
        best = None
        for s0 in starts:
            r = minimize(self._nll, np.array(s0, float), args=(st, y, reml), method="L-BFGS-B",
                         bounds=[(-14, 6)] * k)
            if best is None or r.fun < best.fun - 1e-10:
                best = r
        lam = np.exp(best.x)
        _, _, rss, beta = self._stats(y, lam, st)
        se2 = rss / (self.n - self.p if reml else self.n)
        comp = {name: float(l * se2) for name, l in zip(self.names, lam)}
        comp["resid"] = float(se2)
        return comp, beta, float(-best.fun)

    names = ("inst", "roll")


def shares(comp):
    tot = sum(comp.values())
    return {k: v / tot for k, v in comp.items()}


def design(data, y):
    """Fixed-effect design: material means for the log response, a single mean for the z-scored one."""
    if y == "logw":
        return pd.get_dummies(data.material_grade).astype(float).to_numpy()
    return np.ones((len(data), 1))


def simulate(data, y, comp, beta, rng, with_roll):
    """New response drawn from the fitted model (fixed part, random effects, residual)."""
    out = design(data, y) @ beta
    u = {k: rng.normal(0, np.sqrt(comp["inst"])) for k in data.institution.unique()}
    out = out + data.institution.map(u).to_numpy()
    if with_roll:
        v = {k: rng.normal(0, np.sqrt(comp["roll"])) for k in data.material_roll_id.unique()}
        out = out + data.material_roll_id.map(v).to_numpy()
    return out + rng.normal(0, np.sqrt(comp["resid"]), len(data))


def eta_eps(values, labels):
    values = np.asarray(values, float)
    labels = np.asarray(labels)
    n = len(values)
    groups = np.unique(labels)
    k = len(groups)
    ss_tot = float(((values - values.mean()) ** 2).sum())
    ss_w = float(sum(((values[labels == g] - values[labels == g].mean()) ** 2).sum() for g in groups))
    ss_b = ss_tot - ss_w
    eta = ss_b / ss_tot
    eps = (ss_b - (k - 1) * ss_w / (n - k)) / ss_tot
    return eta, eps, n, k


RESPONSES = {"logw": "log work per volume, material fixed effect",
             "z": "work per volume z-scored within material"}
VC_FILE = "16_roll_institution_variance_components.csv"
BIAS_FILE = "16_roll_eta_bias_check.csv"
CHECKS_FILE = "16_roll_model_checks.csv"


def load_specimens():
    spec = pd.read_csv(RESULTS_DIR / "05_specimens_with_work.csv")
    s = spec[(spec.sample_size == "50x50") & (spec.tool_closing_distance_mm == 3)
             & (~spec.institution.isin(EXCLUDED_INSTITUTIONS))
             & spec.work_per_volume_MJ_m3.notna() & spec.material_roll_id.notna()].copy()
    s["logw"] = np.log(s.work_per_volume_MJ_m3)
    s["z"] = s.groupby("material_grade").work_per_volume_MJ_m3.transform(
        lambda x: (x - x.mean()) / x.std(ddof=1))
    return s


def variance_components(s, y, seed):
    X = design(s, y)
    inst, roll = s.institution.to_numpy(), s.material_roll_id.to_numpy()
    full, red = CrossedModel(X, [inst, roll]), CrossedModel(X, [inst])
    yv = s[y].to_numpy()
    rng = np.random.default_rng(seed)

    comp, beta, _ = full.fit(yv)                      # REML
    sh = shares(comp)
    boots = []
    for _ in range(N_BOOT):                            # parametric bootstrap of the shares
        sim = simulate(s, y, comp, beta, rng, with_roll=True)
        boots.append(shares(full.fit(sim)[0]))
    boots = pd.DataFrame(boots)
    boots["between"] = boots.inst + boots.roll
    ci = boots.quantile([0.025, 0.975])

    _, _, ll_full = full.fit(yv, reml=False)           # ML likelihood-ratio test, roll given institution
    comp_red, beta_red, ll_red = red.fit(yv, reml=False)
    lrt = max(0.0, 2 * (ll_full - ll_red))
    count = 0
    for _ in range(N_BOOT):
        sim = simulate(s, y, comp_red, beta_red, rng, with_roll=False)
        count += max(0.0, 2 * (full.fit(sim, reml=False)[2] - red.fit(sim, reml=False)[2])) >= lrt - 1e-9
    p_roll = (count + 1) / (N_BOOT + 1)

    comp_roll_only, _, _ = CrossedModel(X, [roll]).fit(yv)   # roll-only model
    roll_only = comp_roll_only["inst"] / sum(comp_roll_only.values())
    return {
        "response": RESPONSES[y], "n_specimens": len(s),
        "n_institutions": int(s.institution.nunique()), "n_rolls": int(s.material_roll_id.nunique()),
        "var_institution": comp["inst"], "var_roll": comp["roll"], "var_residual": comp["resid"],
        "share_institution": sh["inst"], "share_institution_ci_lo": ci.inst[0.025], "share_institution_ci_hi": ci.inst[0.975],
        "share_roll": sh["roll"], "share_roll_ci_lo": ci.roll[0.025], "share_roll_ci_hi": ci.roll[0.975],
        "share_residual": sh["resid"], "share_residual_ci_lo": ci.resid[0.025], "share_residual_ci_hi": ci.resid[0.975],
        "share_between": sh["inst"] + sh["roll"], "share_between_ci_lo": ci.between[0.025], "share_between_ci_hi": ci.between[0.975],
        "lrt_roll_given_institution": lrt, "p_roll_bootstrap": p_roll,
        "share_roll_if_institution_dropped": roll_only, "n_bootstrap": N_BOOT,
    }


def bias_check():
    clus = pd.read_csv(RESULTS_DIR / "03_specimens_clustering.csv")
    roll_lookup = (clus.dropna(subset=["material_roll_id"])
                   .drop_duplicates(["institution", "material_grade"])
                   .set_index(["institution", "material_grade"]).material_roll_id.to_dict())
    pl = pd.read_csv(RESULTS_DIR / "10_e691_headline_50x50_3mm_per_lab.csv")
    pl = pl[~pl.institution.isin(EXCLUDED_INSTITUTIONS)].copy()
    pl["roll"] = [roll_lookup.get((i, m)) for i, m in zip(pl.institution, pl.material)]
    pl = pl.dropna(subset=["roll"])
    pl["xz"] = pl.groupby("material").x_bar_i.transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    eta, eps, n, k = eta_eps(pl.xz, pl.roll)
    rng = np.random.default_rng(RNG_SEED + 1)
    labels, xz = pl.roll.to_numpy(), pl.xz.to_numpy()
    perm = np.array([eta_eps(xz, rng.permutation(labels))[0] for _ in range(N_PERM)])
    return {"n_cells": n, "n_roll_groups": k, "eta_squared": eta, "epsilon_squared": eps,
            "eta_squared_null_mean": perm.mean(), "eta_squared_null_p95": np.percentile(perm, 95),
            "n_permutations": N_PERM}


def model_checks(s):
    rows = []

    def add(response, check, quantity, value):
        rows.append({"response": RESPONSES[response], "check": check, "quantity": quantity, "value": value})

    def roll_share(df, y):
        c = CrossedModel(design(df, y), [df.institution.to_numpy(), df.material_roll_id.to_numpy()]).fit(df[y].to_numpy())[0]
        t = sum(c.values())
        return c["inst"] / t, c["roll"] / t

    for y in RESPONSES:
        lo = [roll_share(s[s.institution != i], y)[1] for i in sorted(s.institution.unique())]
        add(y, "leave one institution out", "roll share, minimum over 9 refits", min(lo))
        add(y, "leave one institution out", "roll share, maximum over 9 refits", max(lo))
        lr = [roll_share(s[s.material_roll_id != r], y)[1] for r in sorted(s.material_roll_id.unique())]
        add(y, "leave one roll out", "roll share, minimum over 16 refits", min(lr))
        add(y, "leave one roll out", "roll share, maximum over 16 refits", max(lr))
        cells = (s.groupby(["institution", "material_grade", "material_roll_id"])
                  .agg(logw=("logw", "mean"), z=("z", "mean")).reset_index())
        si, sr = roll_share(cells, y)
        add(y, "cell means (41 cells)", "institution share", si)
        add(y, "cell means (41 cells)", "roll share", sr)
        # adjusted R^2 of fixed factors: how much each explains, alone and together
        Xm = design(s, y)
        yv = s[y].to_numpy()

        def adj_r2(extra):
            Xf = np.hstack([Xm] + extra)
            beta, *_ = np.linalg.lstsq(Xf, yv, rcond=None)
            rss = float(((yv - Xf @ beta) ** 2).sum())
            rank = np.linalg.matrix_rank(Xf)
            tss = float(((yv - yv.mean()) ** 2).sum())
            return 1 - (rss / (len(yv) - rank)) / (tss / (len(yv) - 1))

        dum_i = pd.get_dummies(s.institution, drop_first=True).astype(float).to_numpy()
        dum_r = pd.get_dummies(s.material_roll_id, drop_first=True).astype(float).to_numpy()
        add(y, "adjusted R^2 (fixed factors)", "material only" if y == "logw" else "intercept only", adj_r2([]))
        add(y, "adjusted R^2 (fixed factors)", "+ institution", adj_r2([dum_i]))
        add(y, "adjusted R^2 (fixed factors)", "+ roll", adj_r2([dum_r]))
        add(y, "adjusted R^2 (fixed factors)", "+ institution + roll", adj_r2([dum_i, dum_r]))

    # recovery simulation (standardized response; truth = shares of total variance)
    rng = np.random.default_rng(RNG_SEED + 2)
    X1 = np.ones((len(s), 1))
    inst, roll = s.institution.to_numpy(), s.material_roll_id.to_numpy()
    model = CrossedModel(X1, [inst, roll])
    for t_inst, t_roll in ((0.55, 0.10), (0.30, 0.35), (0.25, 0.40), (0.00, 0.65), (0.65, 0.00)):
        res = 1 - t_inst - t_roll
        est = []
        for _ in range(300):
            u = {k: rng.normal(0, np.sqrt(t_inst)) for k in np.unique(inst)}
            v = {k: rng.normal(0, np.sqrt(t_roll)) for k in np.unique(roll)}
            y = (pd.Series(inst).map(u).to_numpy() + pd.Series(roll).map(v).to_numpy()
                 + rng.normal(0, np.sqrt(res), len(s)))
            c = model.fit(y)[0]
            est.append(c["roll"] / sum(c.values()))
        label = f"recovery simulation, true roll share {t_roll:.2f} (institution {t_inst:.2f})"
        add("z", label, "mean estimated roll share", float(np.mean(est)))
        add("z", label, "5th percentile of estimated roll share", float(np.percentile(est, 5)))
        add("z", label, "95th percentile of estimated roll share", float(np.percentile(est, 95)))
    return rows


def merge_write(new_rows, key, columns, path):
    """Write rows to a CSV, keeping rows of other keys from an earlier partial run."""
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    keep = old[~old[key].isin([r[key] for r in new_rows])] if len(old) else old
    out = pd.concat([keep, pd.DataFrame(new_rows)], ignore_index=True)
    order = {v: i for i, v in enumerate(RESPONSES.values())}
    if key == "response":
        out = out.sort_values("response", key=lambda c: c.map(order)).reset_index(drop=True)
    write_table(out, path)
    return out


def main(argv):
    """`python 16-...py` runs everything; `python 16-...py logw z bias checks` runs the named parts only."""
    parts = argv or ["logw", "z", "bias", "checks"]
    s = load_specimens()
    print(f"{len(s)} specimens, {s.institution.nunique()} institutions, {s.material_roll_id.nunique()} rolls")
    for y in ("logw", "z"):
        if y in parts:
            r = variance_components(s, y, RNG_SEED + (0 if y == "logw" else 7))
            merge_write([r], "response", list(r), RESULTS_DIR / VC_FILE)
            print(f"{r['response']}: institution {r['share_institution']:.3f} "
                  f"[{r['share_institution_ci_lo']:.3f}, {r['share_institution_ci_hi']:.3f}], "
                  f"roll {r['share_roll']:.3f} [{r['share_roll_ci_lo']:.3f}, {r['share_roll_ci_hi']:.3f}], "
                  f"residual {r['share_residual']:.3f}, between {r['share_between']:.3f} "
                  f"[{r['share_between_ci_lo']:.3f}, {r['share_between_ci_hi']:.3f}], "
                  f"LRT {r['lrt_roll_given_institution']:.3f} p={r['p_roll_bootstrap']:.3f}, "
                  f"roll alone {r['share_roll_if_institution_dropped']:.3f}", flush=True)
    if "bias" in parts:
        b = bias_check()
        write_table(pd.DataFrame([b]), RESULTS_DIR / BIAS_FILE)
        print(f"stage-12 statistic: eta2={b['eta_squared']:.3f}, eps2={b['epsilon_squared']:.3f}, "
              f"null mean {b['eta_squared_null_mean']:.3f}, null 95th pct {b['eta_squared_null_p95']:.3f}", flush=True)
    if "checks" in parts:
        rows = model_checks(s)
        write_table(pd.DataFrame(rows), RESULTS_DIR / CHECKS_FILE)
        sim = [r for r in rows if r["check"].startswith("recovery") and r["quantity"].startswith("mean")]
        print("recovery simulation:", "; ".join(f"{r['check'].split(',')[1].strip()} -> {r['value']:.2f}" for r in sim), flush=True)
    vc = pd.read_csv(RESULTS_DIR / VC_FILE)
    if len(vc) == len(RESPONSES) and (RESULTS_DIR / BIAS_FILE).exists():
        r, b = vc.iloc[0], pd.read_csv(RESULTS_DIR / BIAS_FILE).iloc[0]
        log("16-roll-institution-variance-components: crossed institution/roll random-effects model of "
            "work per volume (50x50 mm, 3 mm, IVW excluded, %d specimens, REML, %d parametric bootstrap draws). "
            "Log scale: institution %.1f%%, roll %.1f%% (95%% interval %.1f-%.1f%%), residual %.1f%% of the "
            "total variance; roll vs institution-only LRT bootstrap p=%.3f. Stage-12 eta^2=%.3f, eps^2=%.3f. "
            "-> 16_*.csv."
            % (r.n_specimens, N_BOOT, 100 * r.share_institution, 100 * r.share_roll, 100 * r.share_roll_ci_lo,
               100 * r.share_roll_ci_hi, 100 * r.share_residual, r.p_roll_bootstrap, b.eta_squared, b.epsilon_squared))


if __name__ == "__main__":
    main(sys.argv[1:])
