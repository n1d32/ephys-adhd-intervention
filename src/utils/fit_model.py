"""Shared fitting helpers for the joint mediation models.

Why this module exists
----------------------
The joint models (trial-level theta + cell-level delta) are meant to be read
side by side: same data preparation, same prior conventions, same sampler
configuration and same summary format.  The only thing a model script is
allowed to change is its likelihood block.  Keeping the rest here guarantees
that equivalence by construction instead of by copy-paste: every
``joint_model_basal_delta_*_go_trial*.py`` script calls
:func:`fit_and_summarize` and never draws or summarises a posterior itself.

Reporting
---------
``CI_PROB = 0.94`` with ``ci_kind="hdi"`` writes the ``hdi94_lb`` / ``hdi94_ub``
columns (named ``hdi_3%`` / ``hdi_97%`` in arviz<1) that ``src/auditing``
consumes.
"""

import os

import arviz as az
import matplotlib.pyplot as plt
import pymc as pm

from src.utils.traces_utils import check_divergences, save_traces

# --- Sampler configuration shared by every joint model ----------------------
DRAWS = 2000
TUNE = 2000
# 0.98 (not 0.95): the mediation model's b_theta <-> eta_theta coupling produced
# a handful of divergent transitions with the DASA subject at 0.95.  Raising
# the target acceptance clears them while keeping the configuration shared.
TARGET_ACCEPT = 0.98
CHAINS = 4
CORES = 4
RANDOM_SEED = 42
PRIOR_SAMPLES = 200
CI_PROB = 0.94


def fit_and_summarize(model, var_names, model_name, title,
                      trace_dir='results/joint/traces/',
                      results_dir='results', figs_dir='figs'):
    """Run prior checks, sample, save the trace, summary CSV and figures.

    Parameters
    ----------
    model : pymc.Model
        Model already constructed (outside its context manager).
    var_names : list of str
        Group-level parameters reported in the summary/figure.
    model_name : str
        Output prefix, e.g. ``'basal_delta_go_trial_theta'``.
    title : str
        Human readable label used in the figure titles.

    Returns
    -------
    (arviz.InferenceData, pandas.DataFrame)
        Posterior ``idata`` (with ``log_likelihood`` and
        ``posterior_predictive`` groups) and the ArviZ summary.
    """
    prefix = model_name
    os.makedirs(figs_dir, exist_ok=True)

    print("\nRunning prior predictive checks")
    with model:
        prior_idata = pm.sample_prior_predictive(PRIOR_SAMPLES,
                                                random_seed=RANDOM_SEED)
    az.plot_ppc_dist(prior_idata, group="prior_predictive", kind="kde")
    plt.title(f"Prior predictive — {title}", fontsize=8)
    plt.savefig(f"{figs_dir}/{prefix}_prior.png", dpi=150)
    plt.close()

    print(f"Sampling ({CHAINS} chains x {DRAWS} draws, tune={TUNE}, "
          f"target_accept={TARGET_ACCEPT})")
    with model:
        idata = pm.sample(
            draws=DRAWS,
            tune=TUNE,
            target_accept=TARGET_ACCEPT,
            random_seed=RANDOM_SEED,
            chains=CHAINS,
            cores=CORES,
        )
    idata = pm.compute_log_likelihood(idata, model=model, progressbar=False)

    check_divergences(idata)

    print("Saving traces...")
    save_traces(idata, filename=f'{prefix}_trace.nc', directory=trace_dir)

    summary = az.summary(idata, var_names=var_names, ci_prob=CI_PROB,
                         ci_kind="hdi")
    summary_path = os.path.join(results_dir, f'{prefix}_summary.csv')
    os.makedirs(results_dir, exist_ok=True)
    summary.to_csv(summary_path)

    print("\n" + "=" * 78)
    print(f"Summary — {title}")
    print("=" * 78)
    print(summary.to_string())
    print(f"\nSummary saved to {summary_path}")

    az.plot_trace(idata, var_names=var_names)
    plt.savefig(f"{figs_dir}/{prefix}_trace.png", dpi=150)
    plt.close()

    with model:
        pm.sample_posterior_predictive(idata, extend_inferencedata=True,
                                       random_seed=RANDOM_SEED)
    az.plot_ppc_dist(idata, num_samples=200)
    plt.title(f"Posterior predictive — {title}", fontsize=8)
    plt.savefig(f"{figs_dir}/{prefix}_ppc.png", dpi=150)
    plt.close()

    print(f"Figures saved to {figs_dir}/{prefix}_{{prior,trace,ppc}}.png")
    print(f"Reported interval: {int(round(CI_PROB * 100))}% HDI "
          "(hdi94_lb / hdi94_ub columns)")
    return idata, summary
