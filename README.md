# ephys-adhd-intervention

Bayesian mediation models linking a psychomotor intervention to the change in
hyperactivity through a theta-band EEG mediator, in children with ADHD.

## The model family

Four joint models share one design and differ only in their likelihood block:

| script | description |
|---|---|
| `joint_model_basal_delta_go_trial_theta.py` | mediation + expectancy (primary) |
| `joint_model_basal_delta_go_trial_no_theta.py` | no mediator (direct effects only) |
| `joint_model_basal_delta_go_trial_theta_no_ex.py` | mediation, no expectancy |
| `joint_model_basal_delta_go_trial_theta_covariates.py` | mediation + age/sessions covariates |

**Design — "different pooling by data type".** Theta (the neural mediator) is
modelled at the *trial* level (every GO trial, ~5,000 trials), while delta (the
hyperactivity change) is modelled at the *cell* level (28 subject × intervention
cells, 2 per subject). The two are linked by the latent cell-mean theta
`eta_theta`, so the trial-level residual `sigma_trial` separates within-cell
(trial-to-trial) variance from the between-cell variance that drives mediation —
without pseudo-replicating the behavioural outcome.

```
theta_z ~ N(mu_theta, sigma_trial)     # all trials
    eta_theta = alpha_theta_subj[cell] + a_intv*intv + ...
    mu_theta  = eta_theta[trial_cell] + a_exp_subj[trial_subj] * exp_z

delta_z ~ N(mu_delta, sigma_delta)     # 28 cells
    mu_delta = alpha_delta_subj[cell] + b_theta*eta_theta + c_intv*intv + ...

indirect = a_intv * b_theta ;  total = a_intv * b_theta + c_intv
```

See `reports/results.md` for the full results, and `figs/` for the figures.

## Layout

- `src/models/` — the four model scripts.
- `src/utils/` — shared data prep (`trial_cell_model.py`), fitting
  (`fit_model.py`), data loading and trace helpers.
- `src/auditing/` — model comparison (`model_comparison.py`) and report
  (`report.py`).
- `src/visualization/` — results figures (`results_figures.py`) and the model
  path diagram (`model_graph.py`, Graphviz).
- `src/run_models.sh` — runs everything end-to-end.
- `results/`, `figs/`, `reports/` — outputs (summary CSVs, figures, report).

## Getting started

### 1. Data

The raw data is **not** version-controlled (it is sensitive and lives in
`data/`, which is git-ignored).  Place the following two files in `data/`:

- `data/data_tdah_grupo_theta_main_EX_corrected.csv` — trial-level theta-band EEG.
- `data/data_long_deltas_integrada_21012021_main.csv` — intervention / clinical data.

### 2. Environment

Requires a recent Python 3 (tested on 3.13).  From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> `pymc` 6.x requires `arviz` ≥ 1.1, and the code targets the arviz 1.x API.

### 3. Run the analysis

```bash
bash src/run_models.sh
```

This runs, in order:

1. the four models (each writes a summary CSV, a data CSV, and prior/trace/PPC
   figures);
2. `python src/auditing/model_comparison.py` — LOO comparison (on the full joint
   likelihood), a coefficient table, and a covariate-shift table;
3. `python src/visualization/results_figures.py` — forest plot + effects posterior;
4. `python src/visualization/model_graph.py` — the model path diagram (`figs/`);
5. `python src/auditing/report.py` — `reports/results.md`.

To run a single model (e.g. the primary one):

```bash
python src/models/joint_model_basal_delta_go_trial_theta.py
```

## Outputs

- `results/*_summary.csv` — posterior mean / SD / 94% HDI per coefficient.
- `results/model_comparisons/{loo,coefficients_wide,covariate_shift}.csv` — comparison tables.
- `figs/results_forest.png`, `figs/results_effects.png` — results figures.
- `figs/joint_model_trial_theta.{dot,svg,pdf,png}` — the model path diagram
  (Graphviz; requires the system `dot` binary).
- `reports/results.md` — the results report.

Trace files (`results/joint/traces/*.nc`) are large and git-ignored.
