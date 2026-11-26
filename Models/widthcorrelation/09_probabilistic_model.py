"""
Step 5f: joint hierarchical Bayesian model for width and fluctuation.

Replaces the point-estimate OLS width correlation (05b/05e) with a
probabilistic model that (a) gives posterior uncertainty on the power-law
exponents, and (b) propagates that plus fluctuation-driven aleatoric noise
into calibrated predictive intervals for W(z) at conditions with NO
footage at all.

Frozen form (no feature search -- z/d, Ja_PZ, Oh only, We/Rp dropped as
inert per 05e):

    ln(W/d)   = ln(C_w) + a_w*ln(z/d) + b_w*ln(Ja_PZ) + c_w*ln(Oh) + u_exp
    ln(fluct) = ln(C_f) + a_f*ln(z/d) + b_f*ln(Ja_PZ) + c_f*ln(Oh) + v_exp
    sigma_w   = sqrt(fluct_pred^2 + sigma_misfit^2)

u_exp, v_exp are independent per-experiment random intercepts. fluct_pred
is the lognormal-mean prediction from the SAME posterior draw's
fluctuation component (never the row's raw observed fluct, even in
training) -- this is what makes it one joint model: every MCMC draw's
fluctuation parameters set that draw's width noise scale, so fluctuation
uncertainty propagates into the width interval automatically.

Validation: leave-one-experiment-out (refit per held-out experiment, all
of that experiment's rows removed from training). Reported PER EXPERIMENT,
not pooled across rows -- the ~109 rows within one held-out experiment
share a single random-effect draw and are strongly correlated, so pooling
them overstates precision (the same pseudoreplication problem this model
was built to fix in the first place). See:
  - reliability curve: nominal vs. mean +/- SE (across experiments) empirical
    coverage of the FULL predictive interval at 50/80/90/95%, plus a
    per-experiment coverage boxplot
  - PIT histogram and CRPS (log-space and mm), computed empirically from
    the raw posterior predictive draws, not a Gaussian approximation
  - noise-magnitude calibration: predicted sigma_w vs. realized residual
    SD, binned -- the direct test of the model's one novel mechanism (that
    the fluctuation submodel predicts the right noise MAGNITUDE, not just
    that the aggregate interval happens to average out)
  - standardized-residual QQ plot (debugging tool)
The epistemic-only interval (coefficients + between-experiment tau,
excluding fluctuation-driven noise) is reported alongside for comparison,
to show why it under-covers actual measurements.

The full-data fit reports effective sample size and divergence count as
its MCMC credibility check. R-hat (needs >=2 chains) was attempted but
both 4-chain (vectorized) and 2-chain (sequential) diagnostic fits OOM'd
on the 16GB development machine, already under memory pressure from other
running applications -- not a bug in the model. Default is 1 chain; pass --num-chains 2+
on a machine with more headroom to get R-hat too. LOEO folds always stay
single-chain regardless (refitting 43 folds x N chains isn't worth it for
a validation loop that only needs point predictions, not per-fold
convergence proof).

Usage:
    python 09_probabilistic_model.py                  # full fit + LOEO
    python 09_probabilistic_model.py --quick           # smoke test
    python 09_probabilistic_model.py --no-loeo         # skip LOEO (fast)
    python 09_probabilistic_model.py --eval-only        # rebuild plots/metrics
                                                        # from existing LOEO csv

Outputs: output/step9_posterior_summary.txt (coefficients + MCMC
diagnostics), step9_coeffs.csv, output/step9_loeo_predictions.csv,
step9_reliability.pdf, step9_parity.pdf, step9_zprofiles.pdf,
step9_coverage_boxplot.pdf, step9_pit_histogram.pdf,
step9_sigma_calibration.pdf, step9_forest.pdf, step9_correlation.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sstats
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from plot_style import set_style, tex_safe, save_figure
set_style()

import numpyro
numpyro.enable_x64()
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary as numpyro_summary

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
Z_MIN_MM = 0.5
Z_MAX_MM = 15.0   # analysis window; must match 04_statistics.py's Z_MAX_MM. Applied
                  # here as well as upstream so that re-running this script on an
                  # older 25 mm step4_width_stats.csv still honours the window --
                  # override with --z_max to reproduce the earlier 25 mm fits.
NOMINAL = (50, 80, 90, 95)
QGRID = list(range(5, 100, 5))  # persisted quantile grid, for future interval work
SCALAR_PARAMS = ["lnC_w", "a_w", "b_w", "c_w", "tau_w", "sigma_misfit",
                  "lnC_f", "a_f", "b_f", "c_f", "tau_f", "sigma_f"]


# ---------------------------------------------------------------- data ----

def load_data(z_max=Z_MAX_MM):
    stats = pd.read_csv(os.path.join(OUT, "step4_width_stats.csv"))
    nd = pd.read_csv(os.path.join(OUT, "step5a_nondim.csv"))
    df = stats.merge(nd, on=["batch", "exp"])
    n_before = len(df)
    df = df[(df.z_mm >= Z_MIN_MM) & (df.z_mm <= z_max)
            & df.W_mean.notna() & df.fluct.notna()
            & (df.fluct > 0)].copy()
    dropped = n_before - len(df)
    if dropped:
        print(f"window z in [{Z_MIN_MM}, {z_max}] mm: kept {len(df)} rows, "
              f"dropped {dropped} ({100 * dropped / n_before:.0f}%)")
    df["exp_id"] = df.batch.astype(str) + "_" + df.exp.astype(str)
    df["ln_zd"] = np.log(df.z_mm / df.d_mm)
    df["ln_ja"] = np.log(df.Ja_PZ)
    df["ln_oh"] = np.log(df.Oh)
    df["y_w"] = np.log(df.W_mean / df.d_mm)
    df["y_f"] = np.log(df.fluct)

    # Center the log-features: uncentered, the intercept and slopes are
    # strongly correlated in the posterior (a narrow-range log-feature's
    # slope and the intercept trade off almost freely), which produces the
    # ridge/funnel geometry NUTS struggles with. Centering removes that
    # correlation without changing the exponents (slopes are invariant to
    # centering); only the intercept's meaning shifts, so it's un-centered
    # again for reporting -- see `true_intercept()`.
    offsets = dict(zd=df.ln_zd.mean(), ja=df.ln_ja.mean(), oh=df.ln_oh.mean())
    df["ln_zd"] -= offsets["zd"]
    df["ln_ja"] -= offsets["ja"]
    df["ln_oh"] -= offsets["oh"]

    codes, uniques = pd.factorize(df.exp_id, sort=True)
    df["group"] = codes
    return df, uniques, offsets


def true_intercept(lnC_centered, a, b, c, offsets):
    """Undo feature centering: C in the original (uncentered) power law."""
    return np.exp(lnC_centered - (a * offsets["zd"] + b * offsets["ja"] + c * offsets["oh"]))


# --------------------------------------------------------------- model ----

def joint_model(zd, ja, oh, group, n_groups, y_w=None, y_f=None):
    lnC_w = numpyro.sample("lnC_w", dist.Normal(0.0, 10.0))
    a_w = numpyro.sample("a_w", dist.Normal(0.0, 3.0))
    b_w = numpyro.sample("b_w", dist.Normal(0.0, 3.0))
    c_w = numpyro.sample("c_w", dist.Normal(0.0, 3.0))
    tau_w = numpyro.sample("tau_w", dist.HalfNormal(2.0))
    with numpyro.plate("groups_w", n_groups):
        u_raw = numpyro.sample("u_raw", dist.Normal(0.0, 1.0))
    u = u_raw * tau_w  # non-centered: avoids the tau/u funnel

    lnC_f = numpyro.sample("lnC_f", dist.Normal(0.0, 10.0))
    a_f = numpyro.sample("a_f", dist.Normal(0.0, 3.0))
    b_f = numpyro.sample("b_f", dist.Normal(0.0, 3.0))
    c_f = numpyro.sample("c_f", dist.Normal(0.0, 3.0))
    tau_f = numpyro.sample("tau_f", dist.HalfNormal(2.0))
    with numpyro.plate("groups_f", n_groups):
        v_raw = numpyro.sample("v_raw", dist.Normal(0.0, 1.0))
    v = v_raw * tau_f  # non-centered: avoids the tau/v funnel
    sigma_f = numpyro.sample("sigma_f", dist.HalfNormal(2.0))

    sigma_misfit = numpyro.sample("sigma_misfit", dist.HalfNormal(1.0))

    mu_f = lnC_f + a_f * zd + b_f * ja + c_f * oh + v[group]
    numpyro.sample("y_f", dist.Normal(mu_f, sigma_f), obs=y_f)

    fluct_pred = jnp.exp(mu_f + 0.5 * sigma_f ** 2)  # lognormal mean
    sigma_w = jnp.sqrt(fluct_pred ** 2 + sigma_misfit ** 2)

    mu_w = lnC_w + a_w * zd + b_w * ja + c_w * oh + u[group]
    numpyro.sample("y_w", dist.Normal(mu_w, sigma_w), obs=y_w)


def fit(zd, ja, oh, group, n_groups, y_w, y_f, seed, num_warmup, num_samples,
        num_chains=1, chain_method="sequential", progress_bar=True):
    kernel = NUTS(joint_model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples,
                num_chains=num_chains, chain_method=chain_method,
                progress_bar=progress_bar)
    mcmc.run(jax.random.PRNGKey(seed),
              jnp.asarray(zd), jnp.asarray(ja), jnp.asarray(oh),
              jnp.asarray(group), n_groups,
              y_w=jnp.asarray(y_w), y_f=jnp.asarray(y_f),
              extra_fields=("diverging",))
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=False).items()}
    n_divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    return samples, n_divergences, mcmc


# ------------------------------------------------------- prediction -----

def predict_new_group(samples, zd, ja, oh, rng):
    """For query rows (zd, ja, oh) NOT belonging to any training group,
    return (epistemic mu_w samples, full predictive y_w samples, sigma_w
    samples), each shaped (n_posterior_draws, n_query)."""
    zd, ja, oh = np.asarray(zd), np.asarray(ja), np.asarray(oh)

    eta_w = (samples["lnC_w"][:, None] + samples["a_w"][:, None] * zd
              + samples["b_w"][:, None] * ja + samples["c_w"][:, None] * oh)
    u_new = rng.normal(0.0, samples["tau_w"][:, None], size=eta_w.shape)
    mu_w_epi = eta_w + u_new

    eta_f = (samples["lnC_f"][:, None] + samples["a_f"][:, None] * zd
              + samples["b_f"][:, None] * ja + samples["c_f"][:, None] * oh)
    v_new = rng.normal(0.0, samples["tau_f"][:, None], size=eta_f.shape)
    mu_f_new = eta_f + v_new
    sigma_f = samples["sigma_f"][:, None]
    fluct_pred = np.exp(mu_f_new + 0.5 * sigma_f ** 2)
    sigma_w = np.sqrt(fluct_pred ** 2 + samples["sigma_misfit"][:, None] ** 2)

    y_w_full = mu_w_epi + rng.normal(0.0, 1.0, size=mu_w_epi.shape) * sigma_w
    return mu_w_epi, y_w_full, sigma_w


def predict_seen_group(samples, zd, ja, oh, group, rng):
    """In-sample counterpart of predict_new_group: same model, same decomposition,
    but the query rows belong to experiments the fit has ALREADY seen, so each row
    uses that experiment's FITTED offset u_i rather than a fresh draw from
    N(0, tau_w). That one substitution is the whole difference between the two
    figures, and it is what "seen condition" means -- the model is allowed to know
    where this particular spray sits relative to the population trend.

    Returns (epistemic mu_w samples, full predictive y_w samples, sigma_w samples),
    each shaped (n_posterior_draws, n_query), exactly as predict_new_group does.
    """
    zd, ja, oh = np.asarray(zd), np.asarray(ja), np.asarray(oh)
    g = np.asarray(group)

    eta_w = (samples["lnC_w"][:, None] + samples["a_w"][:, None] * zd
             + samples["b_w"][:, None] * ja + samples["c_w"][:, None] * oh)
    u = samples["u_raw"][:, g] * samples["tau_w"][:, None]   # fitted, not resampled
    mu_w_epi = eta_w + u

    eta_f = (samples["lnC_f"][:, None] + samples["a_f"][:, None] * zd
             + samples["b_f"][:, None] * ja + samples["c_f"][:, None] * oh)
    v = samples["v_raw"][:, g] * samples["tau_f"][:, None]
    mu_f = eta_f + v
    sigma_f = samples["sigma_f"][:, None]
    fluct_pred = np.exp(mu_f + 0.5 * sigma_f ** 2)
    sigma_w = np.sqrt(fluct_pred ** 2 + samples["sigma_misfit"][:, None] ** 2)

    y_w_full = mu_w_epi + rng.normal(0.0, 1.0, size=mu_w_epi.shape) * sigma_w
    return mu_w_epi, y_w_full, sigma_w


def crps_from_samples(x, y):
    """x: (S, N) predictive samples, y: (N,) true values -> (N,) CRPS,
    via the O(S log S) sorted-sample identity (Zamo & Naveau 2018) --
    NOT the naive O(S^2) pairwise-difference sum."""
    x_sorted = np.sort(x, axis=0)
    S = x.shape[0]
    i = np.arange(1, S + 1)[:, None]
    term1 = np.mean(np.abs(x_sorted - y[None, :]), axis=0)
    term2 = np.sum((2 * i - S - 1) * x_sorted, axis=0) / (S ** 2)
    return term1 - term2


# ------------------------------------------------------------- report ----

def coeff_report(samples, offsets):
    C_w = true_intercept(samples["lnC_w"], samples["a_w"], samples["b_w"], samples["c_w"], offsets)
    C_f = true_intercept(samples["lnC_f"], samples["a_f"], samples["b_f"], samples["c_f"], offsets)
    lines = []
    for name, label in [("a_w", "z/d"), ("b_w", "Ja_PZ"), ("c_w", "Oh")]:
        s = samples[name]
        lines.append(f"  width exponent  {label:6s}: {s.mean():+.3f}  "
                      f"90% CI [{np.percentile(s,5):+.3f}, {np.percentile(s,95):+.3f}]")
    # MEDIAN, not mean. C is exp() of a posterior that is roughly normal in
    # log space, so its distribution is right-skewed and E[C] sits well above
    # the typical draw -- E[exp(x)] > exp(E[x]). Pairing that mean with the
    # mean EXPONENTS (which are means of x, not of exp(x)) is mixing two
    # different summaries of the same posterior, and the resulting formula
    # overpredicts W by ~60% on this dataset (predicted/measured median 1.60
    # over all 2873 fitting rows; the median intercept gives 0.97). The median
    # is invariant under the exp, so it is the one that belongs next to the
    # mean exponents in a quoted power law.
    lines.append(f"  width intercept C (uncentered, MEDIAN -- use this one): "
                 f"{np.median(C_w):.4g}")
    lines.append(f"    posterior mean of C is {C_w.mean():.4g}; do NOT put it in the "
                 f"power law with the mean exponents (see comment in coeff_report)")
    lines.append(f"  width tau (between-exp sd): {samples['tau_w'].mean():.3f}")
    lines.append(f"  width sigma_misfit        : {samples['sigma_misfit'].mean():.3f}")
    lines.append("")
    for name, label in [("a_f", "z/d"), ("b_f", "Ja_PZ"), ("c_f", "Oh")]:
        s = samples[name]
        lines.append(f"  fluct exponent  {label:6s}: {s.mean():+.3f}  "
                      f"90% CI [{np.percentile(s,5):+.3f}, {np.percentile(s,95):+.3f}]")
    lines.append(f"  fluct intercept C_f (uncentered, MEDIAN): {np.median(C_f):.4g}")
    lines.append(f"    posterior mean of C_f is {C_f.mean():.4g}; same caveat as C above")
    lines.append(f"  fluct tau (between-exp sd): {samples['tau_f'].mean():.3f}")
    lines.append(f"  fluct sigma_f (row noise) : {samples['sigma_f'].mean():.3f}")
    return "\n".join(lines)


def diagnostics_report(mcmc, num_chains):
    """Effective sample size + divergence count always; R-hat only when
    num_chains>=2 (it's undefined for a single chain -- no between-chain
    variance to compare against). Multi-chain fits OOM'd on the 16GB
    machine this was developed on (Windows already running Memory
    Compression, i.e. genuinely out of real RAM) -- default is 1 chain,
    which is what the proven-stable LOEO loop always used anyway."""
    chain_samples = mcmc.get_samples(group_by_chain=True)
    lines = [f"MCMC diagnostics ({num_chains} chain{'s' if num_chains > 1 else ''}):"]
    if num_chains >= 2:
        diag = numpyro_summary(chain_samples, prob=0.9)
        worst_rhat = 0.0
        for p in SCALAR_PARAMS:
            r_hat = float(np.asarray(diag[p]["r_hat"]))
            n_eff = float(np.asarray(diag[p]["n_eff"]))
            worst_rhat = max(worst_rhat, r_hat)
            lines.append(f"  {p:12s} r_hat={r_hat:.3f}  n_eff={n_eff:.0f}")
        lines.append(f"  worst r_hat across fixed effects: {worst_rhat:.3f} "
                     f"({'OK (<1.01)' if worst_rhat < 1.01 else 'CHECK -- chains have not mixed'})")
    else:
        lines.append("  r_hat: not available (single chain -- multi-chain diagnostic "
                      "fits ran out of memory on the development machine)")
        diag = numpyro_summary(chain_samples, prob=0.9)
        for p in SCALAR_PARAMS:
            n_eff = float(np.asarray(diag[p]["n_eff"]))
            lines.append(f"  {p:12s} n_eff={n_eff:.0f}")
    n_div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    total = mcmc.num_samples * num_chains
    lines.append(f"  divergent transitions: {n_div} / {total} "
                 f"({'OK' if n_div == 0 else 'CHECK -- reparameterize or raise target_accept_prob'})")
    return "\n".join(lines)


def forest_plot(samples):
    labels = [("a_w", "z/d  (width)"), ("b_w", "Ja_PZ  (width)"), ("c_w", "Oh  (width)"),
              ("a_f", "z/d  (fluct)"), ("b_f", "Ja_PZ  (fluct)"), ("c_f", "Oh  (fluct)")]
    ys = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    for y, (key, label) in zip(ys, labels):
        s = samples[key]
        mean = s.mean()
        lo, hi = np.percentile(s, [5, 95])
        ax.errorbar([mean], [y], xerr=[[mean - lo], [hi - mean]], fmt="o", capsize=3, color="C0")
    ax.set_yticks(ys)
    ax.set_yticklabels([tex_safe(label) for _, label in labels])
    ax.axvline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel(tex_safe("exponent (90% credible interval)"))
    ax.set_title("Power-law exponent posteriors")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step9_forest.pdf"))


def correlation_heatmap(samples):
    keys = ["lnC_w", "a_w", "b_w", "c_w", "lnC_f", "a_f", "b_f", "c_f"]
    mat = np.corrcoef(np.stack([samples[k] for k in keys]))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = [tex_safe(k) for k in keys]
    ax.set_xticks(range(len(keys)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(keys)), labels=labels)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(tex_safe("Posterior correlation (intercepts/exponents)"))
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step9_correlation.pdf"))


def attach_truth(pred, df):
    """Give a predictions CSV the d_mm / W_mean columns plot_zprofiles needs.

    step9_insample_predictions.csv already carries both; step9_loeo_predictions.csv
    does not. An unconditional merge on the former is what broke --eval-only:
    pandas sees d_mm/W_mean on both sides and renames them d_mm_x / d_mm_y, so
    `g.d_mm` disappears. Only pull across what is actually missing.
    """
    need = [c for c in ("d_mm", "W_mean") if c not in pred.columns]
    if not need:
        return pred
    return pred.merge(df[["exp_id", "z_mm"] + need], on=["exp_id", "z_mm"], how="left")


def plot_zprofiles(m, suptitle, fname, ymax=None):
    """Best / median / worst experiment by mean CRPS, epistemic vs. full
    (epistemic + aleatoric) uncertainty decomposed, both as mean +/- 2 SD in
    log space then exponentiated -- the asymmetric-in-mm treatment appropriate
    for a lognormal-ish quantity.

    Shared by the LOEO figure and the in-sample (seen-condition) figure so the
    two are drawn by identical code and can be compared panel for panel. Pass
    `ymax` to force a common W axis across the pair.
    """
    crps_by_exp = m.groupby("exp_id").crps_log.mean().sort_values()
    n = len(crps_by_exp)
    picks = [("best (lowest CRPS)", crps_by_exp.index[0], crps_by_exp.iloc[0]),
             ("median", crps_by_exp.index[n // 2], crps_by_exp.iloc[n // 2]),
             ("worst (highest CRPS)", crps_by_exp.index[-1], crps_by_exp.iloc[-1])]
    # Deliberately short and wide (was 14 x 4.5): the LOEO and in-sample
    # versions of this figure go one above the other on a single slide, so the
    # height is cut ~35% and every font size raised to stay readable at that
    # size. Only the left panel carries the y-label and the legend -- with the
    # panels this short, repeating them costs more space than it conveys.
    fig, axes = plt.subplots(1, 3, figsize=(14, 2.9))
    for k, (ax, (role, eid, crps)) in enumerate(zip(axes, picks)):
        g = m[m.exp_id == eid].sort_values("z_mm")
        d = g.d_mm.values
        ax.fill_between(g.z_mm, np.exp(g.full_mean - 2 * g.full_sd) * d,
                         np.exp(g.full_mean + 2 * g.full_sd) * d,
                         alpha=0.18, color="C0",
                         label=tex_safe("full (epistemic+aleatoric), +/-2 SD"))
        ax.fill_between(g.z_mm, np.exp(g.epi_mean - 2 * g.epi_sd) * d,
                         np.exp(g.epi_mean + 2 * g.epi_sd) * d,
                         alpha=0.45, color="C0",
                         label=tex_safe("epistemic only, +/-2 SD"))
        ax.plot(g.z_mm, np.exp(g.full_mean) * d, lw=1.5, color="C1", label="predicted mean")
        ax.scatter(g.z_mm, g.W_mean, s=8, color="k", label="measured")
        ax.set_title(tex_safe(f"{role}: {eid} (CRPS={crps:.3f})"), fontsize=11, pad=4)
        ax.set_xlabel("z [mm]", fontsize=11, labelpad=1)
        if k == 0:
            ax.set_ylabel("W [mm]", fontsize=11, labelpad=2)
        ax.tick_params(labelsize=10, pad=2)
        if ymax:
            ax.set_ylim(0, ymax)
    axes[0].legend(fontsize=8.5, loc="upper left", framealpha=0.85,
                   handlelength=1.4, borderpad=0.3, labelspacing=0.25)
    fig.suptitle(tex_safe(suptitle), fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save_figure(fig, os.path.join(OUT, fname))
    plt.close(fig)


def make_eval_plots(df, pred):
    """LOEO parity plot + example z-profiles + OLS-comparable metrics
    (R2 in log space, RMSE in mm), from the already-computed LOEO
    predictions -- no refitting needed."""
    m = attach_truth(pred, df)   # same-name-column safe; see attach_truth

    r2 = 1 - np.sum((m.y_true - m.full_mean) ** 2) / np.sum((m.y_true - m.y_true.mean()) ** 2)
    W_pred_mm = np.exp(m.full_mean) * m.d_mm
    rmse_mm = np.sqrt(np.mean((W_pred_mm - m.W_mean) ** 2))
    lines = [f"LOEO R2 (log-space, full predictive mean)  = {r2:.3f}",
             f"LOEO RMSE                                  = {rmse_mm:.2f} mm "
             f"(mean W = {m.W_mean.mean():.2f} mm)",
             "cf. OLS baseline (05b_model.py, Batches 1-2 only): "
             "LOEO R2=0.923 (log-space), RMSE=1.29 mm"]
    if "crps_log" in m.columns:
        lines.append(f"LOEO CRPS (log-space)                      = {m.crps_log.mean():.4f}")
        lines.append(f"LOEO CRPS (mm)                              = {m.crps_mm.mean():.3f} mm")
    print("\n".join(lines))
    with open(os.path.join(OUT, "step9_metrics.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- parity plot ----
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for eid, g in m.groupby("exp_id"):
        ax.scatter(g.W_mean, np.exp(g.full_mean) * g.d_mm, s=4, alpha=0.4)
    lim = [0, m.W_mean.max()]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("measured W [mm]")
    ax.set_ylabel("LOEO-predicted W [mm] (full predictive mean)")
    ax.set_title(f"Width parity: LOEO R2={r2:.3f}, RMSE={rmse_mm:.2f} mm")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step9_parity.pdf"))

    # ---- z-profiles: best/median/worst held-out experiment by mean CRPS,
    # epistemic vs. full (epistemic+aleatoric) uncertainty decomposed,
    # both shown as mean +/- 2 SD (in log-space, then exponentiated -- the
    # asymmetric-in-mm treatment appropriate for a lognormal-ish quantity) ----
    saved = ["step9_metrics.txt", "step9_parity.pdf"]
    if "epi_sd" in m.columns and "crps_log" in m.columns:
        plot_zprofiles(m, "LOEO width profiles, epistemic vs. full uncertainty "
                          "decomposed (best/median/worst by CRPS)",
                       "step9_zprofiles.pdf")
        saved.append("step9_zprofiles.pdf")

    if "pit_full" in m.columns:
        # ---- PIT histogram: should be ~uniform on [0,1] if calibrated ----
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(m.pit_full, bins=20, range=(0, 1), density=True, color="C0", alpha=0.8)
        ax.axhline(1.0, color="k", ls="--", lw=1)
        ax.set_xlabel("PIT (empirical CDF of full predictive at the true value)")
        ax.set_ylabel("density")
        ax.set_title("PIT histogram (uniform = calibrated)")
        fig.tight_layout()
        save_figure(fig, os.path.join(OUT, "step9_pit_histogram.pdf"))
        saved.append("step9_pit_histogram.pdf")

    if "sigma_w_mean" in m.columns:
        # ---- noise-magnitude calibration: predicted sigma_w vs realized spread ----
        resid = m.y_true - m.full_mean
        bins = pd.qcut(m.sigma_w_mean, q=10, duplicates="drop")
        g = pd.DataFrame({"sigma_w_mean": m.sigma_w_mean, "resid": resid, "bin": bins}).groupby("bin", observed=True)
        binned = g.apply(lambda d: pd.Series({"pred_sigma": d.sigma_w_mean.mean(),
                                               "realized_sd": d.resid.std(), "n": len(d)}),
                          include_groups=False)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(binned.pred_sigma, binned.realized_sd, s=binned.n / 3, alpha=0.8)
        lim = [0, max(binned.pred_sigma.max(), binned.realized_sd.max()) * 1.1]
        ax.plot(lim, lim, "k--", lw=1, label="perfect calibration")
        ax.set_xlabel(tex_safe("predicted sigma_w (mean over posterior draws)"))
        ax.set_ylabel("realized residual SD in bin")
        ax.set_title("Noise-magnitude calibration (bin size = marker size)")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, os.path.join(OUT, "step9_sigma_calibration.pdf"))
        saved.append("step9_sigma_calibration.pdf")

    print("saved " + ", ".join(saved))


def reliability_and_coverage(pred):
    """Per-experiment coverage (not pooled across rows -- rows within one
    held-out experiment share a random-effect draw and are correlated, so
    pooling overstates precision). Reports mean +/- SE across experiments
    and saves a per-experiment coverage boxplot alongside the usual
    reliability curve and QQ plot."""
    cov = {"full": {}, "epi": {}}
    for kind in ("full", "epi"):
        for p in NOMINAL:
            by_exp = pred.groupby("exp_id").apply(
                lambda g, p=p, kind=kind: np.mean(
                    (g.y_true >= g[f"{kind}_lo{p}"]) & (g.y_true <= g[f"{kind}_hi{p}"])) * 100,
                include_groups=False)
            cov[kind][p] = by_exp

    lines = ["per-experiment coverage, mean +/- SE across experiments "
             f"(n_exp={pred.exp_id.nunique()}):"]
    for p in NOMINAL:
        mf, sf = cov["full"][p].mean(), cov["full"][p].sem()
        me, se = cov["epi"][p].mean(), cov["epi"][p].sem()
        lines.append(f"  {p:3d}% -> full {mf:5.1f} +/- {sf:4.1f}%   "
                      f"epistemic {me:5.1f} +/- {se:4.1f}%")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    nominal_arr = np.array(NOMINAL)
    axes[0].plot([0, 100], [0, 100], "k--", lw=1, label="perfect calibration")
    axes[0].errorbar(nominal_arr, [cov["full"][p].mean() for p in NOMINAL],
                      yerr=[cov["full"][p].sem() for p in NOMINAL], fmt="o-", label="full predictive")
    axes[0].errorbar(nominal_arr, [cov["epi"][p].mean() for p in NOMINAL],
                      yerr=[cov["epi"][p].sem() for p in NOMINAL], fmt="s-", label="epistemic-only")
    axes[0].set_xlabel(tex_safe("nominal interval coverage [%]"))
    axes[0].set_ylabel(tex_safe("mean per-experiment coverage [%] (+/- SE)"))
    axes[0].set_title("Reliability curve (per-experiment, not pooled)")
    axes[0].legend()

    z = (pred.y_true - pred.full_mean) / pred.full_sd
    sstats.probplot(z, dist="norm", plot=axes[1])
    axes[1].set_title("Standardized residual QQ (full predictive)")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step9_reliability.pdf"))

    # ---- per-experiment coverage boxplot (shows the spread hidden by the mean) ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    data = [cov["full"][p].values for p in NOMINAL]
    ax.boxplot(data, tick_labels=[str(p) for p in NOMINAL])
    for i, p in enumerate(NOMINAL):
        ax.axhline(p, xmin=(i + 0.6) / len(NOMINAL), xmax=(i + 1.4) / len(NOMINAL),
                    color="r", ls="--", lw=1)
    ax.set_xlabel(tex_safe("nominal interval [%]"))
    ax.set_ylabel(tex_safe("per-experiment empirical coverage [%]"))
    ax.set_title("Coverage spread across the 43 held-out experiments")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step9_coverage_boxplot.pdf"))

    print(f"\nstandardized residual: mean={z.mean():+.3f}, std={z.std():.3f} (target 0, 1)")
    with open(os.path.join(OUT, "step9_metrics.txt"), "a") as f:
        f.write("\n" + "\n".join(lines) + "\n")
        f.write(f"standardized residual: mean={z.mean():+.3f}, std={z.std():.3f} (target 0, 1)\n")


# ---------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                     help="smoke test: few samples, 3 LOEO folds")
    ap.add_argument("--no-loeo", action="store_true", help="skip LOEO validation")
    ap.add_argument("--loeo-only", action="store_true",
                     help="skip the full-data diagnostic fit entirely and only run "
                          "LOEO -- run as a SEPARATE process from --no-loeo so JAX's "
                          "compiled-program memory pool from the diagnostic fit is "
                          "fully released by the OS before LOEO starts (gc.collect() "
                          "alone did not prevent an OOM kill on this machine)")
    ap.add_argument("--eval-only", action="store_true",
                     help="skip fitting entirely; just rebuild parity/z-profile "
                          "plots and metrics from the existing step9_loeo_predictions.csv")
    ap.add_argument("--num-warmup", type=int, default=None)
    ap.add_argument("--num-samples", type=int, default=None)
    ap.add_argument("--num-chains", type=int, default=1,
                     help="chains for the full-data diagnostic fit. R-hat needs >=2, "
                          "but both 4 (vectorized) and 2 (sequential) chains OOM'd on "
                          "a 16GB machine already under memory pressure; default 1 "
                          "reports effective sample size + divergences only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--z_max", type=float, default=Z_MAX_MM,
                    help=f"upper z limit of the analysis window in mm "
                         f"(default {Z_MAX_MM}; pass 25 to reproduce the earlier fits)")
    ap.add_argument("--no-insample", action="store_true",
                    help="skip the in-sample (seen-condition) predictions and figure")
    args = ap.parse_args()

    if args.eval_only:
        df, _, _ = load_data(args.z_max)
        pred = pd.read_csv(os.path.join(OUT, "step9_loeo_predictions.csv"))
        make_eval_plots(df, pred)
        ins_path = os.path.join(OUT, "step9_insample_predictions.csv")
        if not args.no_insample and os.path.exists(ins_path):
            plot_zprofiles(
                attach_truth(pd.read_csv(ins_path), df),
                "In-sample width profiles (seen conditions), epistemic vs. full "
                "uncertainty decomposed (best/median/worst by CRPS)",
                "step9_zprofiles_insample.pdf")
        if "pit_full" in pred.columns:
            reliability_and_coverage(pred)
        return

    num_warmup = args.num_warmup or (300 if args.quick else 1000)
    num_samples = args.num_samples or (300 if args.quick else 1000)

    df, group_names, offsets = load_data(args.z_max)
    n_groups = len(group_names)
    print(f"rows: {len(df)}, experiments: {n_groups}")

    if not args.loeo_only:
        # ---- full-data fit (the reported posterior; multi-chain for real diagnostics) ----
        # chain_method="sequential": chains run one after another instead of a single
        # vectorized (vmapped) program holding all chains' computation graph in memory
        # at once -- slower, but a 4-chain vectorized x64 fit OOM'd on a 16GB machine.
        samples, _, mcmc = fit(df.ln_zd.values, df.ln_ja.values, df.ln_oh.values,
                                df.group.values, n_groups, df.y_w.values, df.y_f.values,
                                seed=args.seed, num_warmup=num_warmup, num_samples=num_samples,
                                num_chains=args.num_chains, chain_method="sequential")

        report = coeff_report(samples, offsets)
        diag_report = diagnostics_report(mcmc, args.num_chains)
        print(report)
        print(diag_report)
        with open(os.path.join(OUT, "step9_posterior_summary.txt"), "w") as f:
            f.write(report + "\n\n" + diag_report + "\n")

        forest_plot(samples)
        correlation_heatmap(samples)

        C_w = true_intercept(samples["lnC_w"], samples["a_w"], samples["b_w"], samples["c_w"], offsets)
        C_f = true_intercept(samples["lnC_f"], samples["a_f"], samples["b_f"], samples["c_f"], offsets)
        # C_w/C_f are MEDIANS so that plugging this row straight into
        # W/d = C (z/d)^a Ja^b Oh^c reproduces the measured widths. The
        # posterior means are kept alongside, under explicit names, because
        # they are what earlier versions of this file wrote and because the
        # gap between them is itself informative (it was ~1.65x here) -- but
        # they must not be used as the intercept. See coeff_report().
        coeffs = pd.DataFrame([{
            "C_w": np.median(C_w), "a_w": samples["a_w"].mean(),
            "b_w": samples["b_w"].mean(), "c_w": samples["c_w"].mean(),
            "tau_w": samples["tau_w"].mean(), "sigma_misfit": samples["sigma_misfit"].mean(),
            "C_f": np.median(C_f), "a_f": samples["a_f"].mean(),
            "b_f": samples["b_f"].mean(), "c_f": samples["c_f"].mean(),
            "tau_f": samples["tau_f"].mean(), "sigma_f": samples["sigma_f"].mean(),
            "C_w_posterior_mean": C_w.mean(), "C_f_posterior_mean": C_f.mean(),
        }])
        coeffs.to_csv(os.path.join(OUT, "step9_coeffs.csv"), index=False)

        # ---- in-sample (seen conditions): same decomposition, same plot, but each
        # row uses its own experiment's FITTED offset instead of a fresh draw. The
        # companion to the LOEO figure -- the gap between the two is the price of
        # predicting a spray nobody has filmed, which is the quantity the paper is
        # really about. NOT a validation result: every row here was in the fit.
        if not args.no_insample:
            rng_ins = np.random.default_rng(args.seed + 10_000)
            mu_epi, y_full, sigma_w = predict_seen_group(
                samples, df.ln_zd.values, df.ln_ja.values, df.ln_oh.values,
                df.group.values, rng_ins)
            y_true = df.y_w.values
            W_true_mm = df.W_mean.values
            W_full_mm = np.exp(y_full) * df.d_mm.values[None, :]

            ins = pd.DataFrame(dict(
                exp_id=df.exp_id.values, z_mm=df.z_mm.values, d_mm=df.d_mm.values,
                W_mean=W_true_mm, y_true=y_true,
                epi_mean=mu_epi.mean(axis=0), epi_sd=mu_epi.std(axis=0),
                full_mean=y_full.mean(axis=0), full_sd=y_full.std(axis=0),
                sigma_w_mean=sigma_w.mean(axis=0),
                pit_full=(y_full <= y_true[None, :]).mean(axis=0),
                crps_log=crps_from_samples(y_full, y_true),
                crps_mm=crps_from_samples(W_full_mm, W_true_mm),
            ))
            ins.to_csv(os.path.join(OUT, "step9_insample_predictions.csv"), index=False)
            plot_zprofiles(ins, "In-sample width profiles (seen conditions), "
                                "epistemic vs. full uncertainty decomposed "
                                "(best/median/worst by CRPS)",
                           "step9_zprofiles_insample.pdf")
            print(f"in-sample: mean CRPS (log) = {ins.crps_log.mean():.4f}, "
                  f"mean CRPS (mm) = {ins.crps_mm.mean():.3f} mm "
                  f"-- compare with the LOEO values in step9_metrics.txt")
            print("wrote step9_insample_predictions.csv, step9_zprofiles_insample.pdf")
    else:
        print("--loeo-only: skipping the full-data diagnostic fit "
              "(run separately with --no-loeo)")

    if args.no_loeo:
        print("skipping LOEO (--no-loeo)")
        return

    # ---- LOEO validation ----
    rng = np.random.default_rng(args.seed)
    fold_groups = group_names if not args.quick else group_names[:3]
    rows = []
    total_divergences = 0
    for gi, gname in enumerate(fold_groups):
        held = df.exp_id == gname
        train = ~held
        s, ndiv, _ = fit(df.loc[train, "ln_zd"].values, df.loc[train, "ln_ja"].values,
                          df.loc[train, "ln_oh"].values,
                          pd.factorize(df.loc[train, "exp_id"])[0],
                          df.loc[train, "exp_id"].nunique(),
                          df.loc[train, "y_w"].values, df.loc[train, "y_f"].values,
                          seed=args.seed + gi + 1, num_warmup=num_warmup,
                          num_samples=num_samples, progress_bar=False)
        total_divergences += ndiv
        mu_epi, y_full, sigma_w = predict_new_group(
            s, df.loc[held, "ln_zd"].values, df.loc[held, "ln_ja"].values,
            df.loc[held, "ln_oh"].values, rng)
        y_true = df.loc[held, "y_w"].values
        d_mm = df.loc[held, "d_mm"].values
        W_true_mm = df.loc[held, "W_mean"].values
        W_full_mm = np.exp(y_full) * d_mm[None, :]

        pit = (y_full <= y_true[None, :]).mean(axis=0)
        crps_log = crps_from_samples(y_full, y_true)
        crps_mm = crps_from_samples(W_full_mm, W_true_mm)
        sigma_w_mean = sigma_w.mean(axis=0)

        for j, idx in enumerate(df.index[held]):
            row = dict(
                exp_id=gname, z_mm=df.loc[idx, "z_mm"], y_true=y_true[j],
                epi_mean=mu_epi[:, j].mean(), epi_sd=mu_epi[:, j].std(),
                full_mean=y_full[:, j].mean(), full_sd=y_full[:, j].std(),
                pit_full=pit[j], crps_log=crps_log[j], crps_mm=crps_mm[j],
                sigma_w_mean=sigma_w_mean[j],
            )
            for p in NOMINAL:
                row[f"epi_lo{p}"] = np.percentile(mu_epi[:, j], 50 - p / 2)
                row[f"epi_hi{p}"] = np.percentile(mu_epi[:, j], 50 + p / 2)
                row[f"full_lo{p}"] = np.percentile(y_full[:, j], 50 - p / 2)
                row[f"full_hi{p}"] = np.percentile(y_full[:, j], 50 + p / 2)
            for q in QGRID:
                row[f"full_q{q}"] = np.percentile(y_full[:, j], q)
            rows.append(row)
        print(f"[{gi+1}/{len(fold_groups)}] LOEO held out {gname}: "
              f"{held.sum()} rows, mean|resid|={np.abs(y_true - y_full.mean(0)).mean():.3f}, "
              f"divergences={ndiv}")

    print(f"\ntotal divergent transitions across {len(fold_groups)} LOEO folds: {total_divergences}")

    pred = pd.DataFrame(rows)
    pred.to_csv(os.path.join(OUT, "step9_loeo_predictions.csv"), index=False)
    make_eval_plots(df, pred)
    reliability_and_coverage(pred)


if __name__ == "__main__":
    main()
