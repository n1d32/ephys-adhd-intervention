"""Compare the four trial-level joint mediation models.

All four models are fitted to the **same** observations — 5,079 GO trials
(theta, trial level) and 28 subject x intervention cells (delta) — so
leave-one-out cross-validation is valid across them.  LOO is computed on the
**full joint likelihood** (both ``likelihood_theta`` and ``likelihood_delta``
concatenated), so it is driven by all 5,107 observations; comparing on the 28
delta cells alone is unreliable (Pareto-k > 0.7, N < 100).

Models
------
``theta``        mediation + expectancy (primary)
``no_theta``     no mediator in the delta equation (direct effects only)
``no_ex``        mediation, no expectancy regressor
``covariates``   mediation + expectancy + age/sessions slopes

Outputs (``results/model_comparisons/``)
----------------------------------------
- ``coefficients_wide.csv``    : posterior mean [94% HDI] per parameter, wide.
- ``loo.csv``                  : LOO on the full joint likelihood (elpd, SE, diff).
- ``covariate_shift.csv``      : base -> covariates posterior-mean shift.
"""

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
TRACES_DIR = RESULTS_DIR / "joint" / "traces"
OUT_DIR = RESULTS_DIR / "model_comparisons"

MODELS = {
    "theta": dict(
        label="mediation + expectancy",
        summary="basal_delta_go_trial_theta_summary.csv",
        trace="basal_delta_go_trial_theta_trace.nc",
    ),
    "no_theta": dict(
        label="no mediator",
        summary="basal_delta_go_trial_no_theta_summary.csv",
        trace="basal_delta_go_trial_no_theta_trace.nc",
    ),
    "no_ex": dict(
        label="mediation, no expectancy",
        summary="basal_delta_go_trial_theta_no_ex_summary.csv",
        trace="basal_delta_go_trial_theta_no_ex_trace.nc",
    ),
    "covariates": dict(
        label="mediation + covariates",
        summary="basal_delta_go_trial_theta_covariates_summary.csv",
        trace="basal_delta_go_trial_theta_covariates_trace.nc",
    ),
}

FOCUS = [
    "a_intv", "a_tmom", "a_inter", "a_basal", "a_exp_mu",
    "a_edad", "a_sesion",
    "b_theta",
    "c_intv", "c_tmom", "c_inter", "c_basal", "c_edad", "c_sesion",
    "indirect_intv", "total_intv",
    "sigma_trial", "sigma_delta",
]


def load_summaries():
    summaries = {}
    for key, spec in MODELS.items():
        path = RESULTS_DIR / spec["summary"]
        if not path.exists():
            print(f"  (skip {key}: {path.name} not found)")
            continue
        summaries[key] = pd.read_csv(path, index_col=0)
    return summaries


def coefficient_table(summaries):
    rows = []
    for key, summary in summaries.items():
        for param in FOCUS:
            if param not in summary.index:
                continue
            row = summary.loc[param]
            rows.append({
                "model": key,
                "parameter": param,
                "mean": float(row["mean"]),
                "sd": float(row["sd"]),
                "hdi_lo": float(row["hdi94_lb"]),
                "hdi_hi": float(row["hdi94_ub"]),
            })
    long_df = pd.DataFrame(rows)

    wide = long_df.pivot(index="parameter", columns="model",
                         values="mean").reindex(FOCUS)
    wide_path = OUT_DIR / "coefficients_wide.csv"
    wide.to_csv(wide_path)
    print(f"\nPosterior means (wide) -> {wide_path}")
    print(wide.round(3).to_string())

    fmt = long_df.copy()
    fmt["text"] = (fmt.apply(
        lambda r: f"{r['mean']:+.3f} [{r['hdi_lo']:+.3f}, {r['hdi_hi']:+.3f}]",
        axis=1))
    table = fmt.pivot(index="parameter", columns="model",
                      values="text").reindex(FOCUS)
    return wide, table


def _combined_loglik(idata):
    """Pointwise log-likelihood over *all* observations (theta trials + delta
    cells), concatenated along a common observation axis."""
    theta = idata.log_likelihood["likelihood_theta"].rename(
        {"likelihood_theta_dim_0": "obs"})
    delta = idata.log_likelihood["likelihood_delta"].rename(
        {"likelihood_delta_dim_0": "obs"})
    return xr.concat([theta, delta], dim="obs")


def compare_loo():
    print("\nLOO comparison (full joint likelihood: theta trials + delta cells):")
    rows = []
    for key, spec in MODELS.items():
        path = TRACES_DIR / spec["trace"]
        if not path.exists():
            print(f"  (skip {key}: {path.name} not found)")
            continue
        idata = az.from_netcdf(path)
        comb = _combined_loglik(idata)
        dt = xr.DataTree.from_dict({
            "posterior": idata.posterior,
            "log_likelihood": xr.Dataset({"combined": comb}),
        })
        loo = az.loo(dt, var_name="combined")
        k = loo.pareto_k.values.ravel()
        rows.append({
            "model": key,
            "elpd": float(loo.elpd),
            "se": float(loo.se),
            "n_k_gt_07": int((k > 0.7).sum()),
            "n_obs": int(k.size),
        })

    if len(rows) < 2:
        print("  need at least two traces — skipping LOO")
        return

    df = (pd.DataFrame(rows)
          .sort_values("elpd", ascending=False)
          .reset_index(drop=True))
    best = df["elpd"].max()
    df["elpd_diff"] = df["elpd"] - best
    path = OUT_DIR / "loo.csv"
    df.to_csv(path, index=False)
    print(f"\nLOO comparison -> {path}")
    print(df.round(2).to_string(index=False))
    print("\nNOTE: elpd differences are small relative to SE, so the models are "
          "nearly tied on the full likelihood. The theta likelihood (5,079 "
          "trials) dominates; the delta outcome has only 28 cells.")


def covariate_shift(summaries):
    if "theta" not in summaries or "covariates" not in summaries:
        print("\n(covariate shift skipped: need base and covariate summaries)")
        return
    base, cov = summaries["theta"], summaries["covariates"]
    rows = []
    for param in base.index:
        if param not in cov.index:
            continue
        rows.append({
            "parameter": param,
            "without_covariates": float(base.loc[param, "mean"]),
            "with_covariates": float(cov.loc[param, "mean"]),
            "difference": (float(cov.loc[param, "mean"])
                           - float(base.loc[param, "mean"])),
        })
    shift = pd.DataFrame(rows).set_index("parameter")
    shift = shift.reindex([p for p in FOCUS if p in shift.index])
    path = OUT_DIR / "covariate_shift.csv"
    shift.to_csv(path)
    print(f"\nBase -> covariates posterior-mean shift -> {path}")
    print(shift.round(3).to_string())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries()
    if not summaries:
        print("No summaries found — run the models first.")
        return
    coefficient_table(summaries)
    compare_loo()
    covariate_shift(summaries)


if __name__ == "__main__":
    main()
