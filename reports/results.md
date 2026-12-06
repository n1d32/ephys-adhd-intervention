# Trial-level joint mediation models — results

Bayesian mediation of a psychomotor intervention on the change in
hyperactivity, through a theta-band EEG mediator, in children with
ADHD.  Four joint models share one design and differ only in their
likelihood block.

## Design — "different pooling by data type"

Theta (the neural mediator) is modelled at the **trial** level
(5,079 GO trials), delta (the hyperactivity change) at the **cell**
level (28 subject × intervention cells, 2 per subject).  The two are
linked by the latent cell-mean theta `eta_theta`, so the trial-level
residual `sigma_trial` separates within-cell variance from the
between-cell variance that drives mediation — without
pseudo-replicating the behavioural outcome.

```
theta_z ~ N(mu_theta, sigma_trial)      # all trials
    eta_theta = alpha_theta_subj[cell] + a_intv*intv + ...
    mu_theta  = eta_theta[trial_cell] + a_exp_subj[trial_subj]*exp_z

delta_z ~ N(mu_delta, sigma_delta)      # 28 cells
    mu_delta = alpha_delta_subj[cell] + b_theta*eta_theta + c_intv*intv + ...

indirect = a_intv * b_theta ;  total = a_intv*b_theta + c_intv
```

## Models

- **theta** — mediation + expectancy (primary)
- **no_theta** — no mediator (direct effects only)
- **no_ex** — mediation, no expectancy
- **covariates** — mediation + age/sessions covariates

## Key findings

- **The intervention raises theta**: `a_intv` = +0.30 [+0.24, +0.37], precisely estimated and stable across all four models.  Keeping theta at the trial level recovers the neural path with high precision.
- **Most theta variance is within-cell trial noise**: `sigma_trial` = 0.94 [0.92, 0.95] (≈88% of the pooled theta variance).
- **The expectancy regressor is null**: `a_exp_mu` = -0.01 [-0.04, +0.02].
- **The mediation slope is not credibly identified**: `b_theta` = +0.35 [-0.72, +1.43] — limited by the 28 outcome cells.
- **A strong order effect on delta**: `c_inter` = -1.32 [-2.01, -0.62].
- **The total intervention effect is positive**: `total_intv` = +0.60 [+0.13, +1.07].
- **The indirect (mediated) effect is wide**: `indirect_intv` = +0.10 [-0.24, +0.42].

## Coefficients (posterior mean [94% HDI])

| parameter | theta | no_theta | no_ex | covariates |
|---|---|---|---|---|
| a_intv | +0.30 [+0.24, +0.37] | +0.30 [+0.24, +0.37] | +0.30 [+0.24, +0.37] | +0.30 [+0.24, +0.37] |
| a_tmom | +0.05 [-0.33, +0.48] | +0.06 [-0.34, +0.45] | +0.06 [-0.33, +0.47] | +0.16 [-0.25, +0.60] |
| a_inter | -0.00 [-0.10, +0.10] | -0.00 [-0.10, +0.10] | -0.00 [-0.11, +0.10] | -0.00 [-0.10, +0.10] |
| a_basal | +0.05 [-0.15, +0.26] | +0.05 [-0.15, +0.25] | +0.05 [-0.15, +0.26] | -0.02 [-0.23, +0.19] |
| a_exp_mu | -0.01 [-0.04, +0.02] | -0.01 [-0.04, +0.01] | - | -0.01 [-0.04, +0.01] |
| a_edad | - | - | - | -0.18 [-0.41, +0.04] |
| a_sesion | - | - | - | -0.10 [-0.32, +0.11] |
| b_theta | +0.35 [-0.72, +1.43] | - | +0.34 [-0.67, +1.45] | +0.11 [-1.07, +1.26] |
| c_intv | +0.50 [-0.05, +1.06] | +0.60 [+0.14, +1.07] | +0.50 [-0.06, +1.05] | +0.56 [-0.00, +1.14] |
| c_tmom | +0.10 [-0.74, +0.94] | +0.11 [-0.73, +0.91] | +0.10 [-0.72, +0.91] | +0.19 [-0.72, +1.06] |
| c_inter | -1.32 [-2.01, -0.62] | -1.31 [-2.02, -0.64] | -1.32 [-2.03, -0.60] | -1.31 [-2.03, -0.57] |
| c_basal | -0.27 [-0.70, +0.14] | -0.25 [-0.69, +0.15] | -0.27 [-0.69, +0.16] | -0.34 [-0.83, +0.11] |
| c_edad | - | - | - | -0.20 [-0.72, +0.32] |
| c_sesion | - | - | - | -0.19 [-0.67, +0.30] |
| indirect_intv | +0.10 [-0.24, +0.42] | - | +0.10 [-0.24, +0.41] | +0.03 [-0.31, +0.39] |
| total_intv | +0.60 [+0.13, +1.07] | +0.60 [+0.14, +1.07] | +0.61 [+0.13, +1.08] | +0.60 [+0.11, +1.06] |
| sigma_trial | 0.94 [0.92, 0.95] | 0.94 [0.92, 0.95] | 0.94 [0.92, 0.95] | 0.94 [0.92, 0.95] |
| sigma_delta | 0.52 [0.31, 0.78] | 0.52 [0.31, 0.77] | 0.52 [0.31, 0.77] | 0.52 [0.31, 0.77] |

## Model comparison (LOO on the full joint likelihood)

```
     model     elpd    se  n_k_gt_07  n_obs  elpd_diff
     no_ex -6907.44 55.87          4   5107       0.00
  no_theta -6909.00 55.86          3   5107      -1.56
covariates -6909.22 55.86          7   5107      -1.78
     theta -6909.28 55.83          6   5107      -1.83
```

Higher `elpd` is better.  The differences are small relative to the
standard error, so the four models are nearly tied on the full
likelihood; the theta likelihood (5,079 trials) dominates, and the
delta outcome has only 28 cells.  `n_k_gt_07` is the number of
observations with Pareto-k > 0.7 (an LOO reliability diagnostic).

## Covariate adjustment (base → covariates)

| parameter | without | with | difference |
|---|---|---|---|
| a_intv | +0.301 | +0.300 | -0.001 |
| b_theta | +0.346 | +0.112 | -0.234 |
| c_intv | +0.500 | +0.564 | +0.063 |
| c_inter | -1.318 | -1.309 | +0.008 |
| indirect_intv | +0.105 | +0.034 | -0.070 |
| total_intv | +0.605 | +0.598 | -0.007 |

Age (`a_edad`) and sessions (`a_sesion`) have wide posteriors and
shift the mediation slope (`b_theta`) toward zero, but do not
change the neural (`a_intv`) or total (`total_intv`) effects.

## Figures

- `figs/results_forest.png` — posterior mean ± 94% HDI of the key
  coefficients across the four models.
- `figs/results_effects.png` — posterior of the indirect and total
  intervention effect (primary model).
- `figs/joint_model_trial_theta.{dot,svg,pdf,png}` — the model path diagram
  (trial-level theta → cell-level delta), generated by
  `src/visualization/model_graph.py`.

## Reading the table

- `a_intv` — intervention effect on cell-mean theta (neural path).
- `b_theta` — mediation slope (cell-mean theta → delta).
- `c_intv` / `c_inter` — direct intervention / order effects on delta.
- `indirect_intv` = `a_intv × b_theta`; `total_intv` = indirect + `c_intv`.
- `sigma_trial` / `sigma_delta` — trial-level and cell-level residual SD.

The trial-level design recovers the neural path (`a_intv`) precisely
because theta uses every trial, while the behavioural path (`b_theta`,
`indirect_intv`) remains limited by the 28 outcome cells.

