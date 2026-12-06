"""Results figures for the trial-level joint mediation models.

Reads the four summary CSVs (and the primary model's trace) and renders:

1. ``figs/results_forest.png``  — posterior mean + 94% HDI of the key
   coefficients (neural path, mediation, direct path, derived effects) across
   the four models.
2. ``figs/results_effects.png`` — posterior distribution of the indirect and
   total intervention effect for the primary mediation model.

Run after the models: ``python src/visualization/results_figures.py``.
"""

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
TRACES_DIR = RESULTS_DIR / "joint" / "traces"
FIGS_DIR = REPO_ROOT / "figs"

MODELS = {
    "theta": dict(
        label="mediation + expectancy",
        summary="basal_delta_go_trial_theta_summary.csv",
    ),
    "no_theta": dict(
        label="no mediator",
        summary="basal_delta_go_trial_no_theta_summary.csv",
    ),
    "no_ex": dict(
        label="mediation, no expectancy",
        summary="basal_delta_go_trial_theta_no_ex_summary.csv",
    ),
    "covariates": dict(
        label="mediation + covariates",
        summary="basal_delta_go_trial_theta_covariates_summary.csv",
    ),
}

FOCUS = [
    "a_intv", "b_theta", "c_intv", "c_inter",
    "indirect_intv", "total_intv",
]


def load_summaries():
    summaries = {}
    for key, spec in MODELS.items():
        path = RESULTS_DIR / spec["summary"]
        if path.exists():
            summaries[key] = pd.read_csv(path, index_col=0)
    return summaries


def forest(summaries):
    params = [p for p in FOCUS if any(p in s.index for s in summaries.values())]
    models = list(summaries.keys())
    n_params, n_models = len(params), len(models)

    fig, ax = plt.subplots(figsize=(9, 0.7 * n_params * n_models + 1.5))
    colors = plt.cm.tab10(np.linspace(0, 1, n_models))

    y = 0
    yticks, yticklabels = [], []
    for pi, param in enumerate(params):
        for mi, (key, summary) in enumerate(summaries.items()):
            if param not in summary.index:
                continue
            row = summary.loc[param]
            mean, lo, hi = row["mean"], row["hdi94_lb"], row["hdi94_ub"]
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]],
                        fmt="o", color=colors[mi], markersize=4, capsize=3,
                        linewidth=1.2)
            yticks.append(y)
            yticklabels.append("")
            y -= 1
        y -= 0.6

    # re-collect for the parameter labels
    yticks = []
    y = 0
    for pi, param in enumerate(params):
        # label at the middle of the model block
        block = []
        for mi in range(n_models):
            if param in summaries[models[mi]].index:
                block.append(y)
            y -= 1
        yticks.append((block[0] + block[-1]) / 2)
        y -= 0.6

    ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
    ax.set_yticks(yticks)
    ax.set_yticklabels(params)
    ax.set_xlabel("posterior mean ± 94% HDI")
    ax.set_title("Trial-level joint models — key coefficients", fontsize=11)
    ax.legend(handles=[plt.Line2D([0], [0], marker="o", color=colors[i],
                                  label=MODELS[m]["label"], linestyle="")
                       for i, m in enumerate(models)],
              loc="upper right", fontsize=8)
    fig.tight_layout()
    path = FIGS_DIR / "results_forest.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Forest plot -> {path}")


def effects_posterior():
    trace = TRACES_DIR / "basal_delta_go_trial_theta_trace.nc"
    if not trace.exists():
        print(f"  (skip effects posterior: {trace.name} not found)")
        return
    idata = az.from_netcdf(trace)
    posterior = idata.posterior

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, title in [
        (axes[0], "indirect_intv", "Indirect effect (a_intv × b_theta)"),
        (axes[1], "total_intv", "Total effect"),
    ]:
        vals = posterior[name].values.ravel()
        ax.hist(vals, bins=50, color="#4C72B0", alpha=0.85, density=True)
        hdi = az.hdi(vals, prob=0.94)
        ax.axvline(hdi[0], color="red", linestyle="--", linewidth=1)
        ax.axvline(hdi[1], color="red", linestyle="--", linewidth=1)
        ax.axvline(0, color="0.4", linestyle=":", linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("value")
        ax.annotate(f"94% HDI [{hdi[0]:+.2f}, {hdi[1]:+.2f}]",
                    xy=(0.02, 0.95), xycoords="axes fraction",
                    va="top", fontsize=8, color="red")
    fig.suptitle("Intervention effects — primary mediation model", fontsize=11)
    fig.tight_layout()
    path = FIGS_DIR / "results_effects.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Effects posterior -> {path}")


def main():
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries()
    if not summaries:
        print("No summaries found — run the models first.")
        return
    forest(summaries)
    effects_posterior()


if __name__ == "__main__":
    main()
