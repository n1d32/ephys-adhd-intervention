"""Joint mediation model with trial-level theta and cell-level delta, WITH
between-subject covariates: intervention → Δtheta (all GO trials) →
Δhiperactividad, adjusting for **age** and **number of sessions**.

This is ``joint_model_basal_delta_go_trial_theta.py`` plus two subject-level
covariate slopes in **both** equations.  The analysis set, standardisation and
trial/cell design are otherwise identical: GO trials only, theta at the trial
level (``theta_delta`` = per-trial theta minus basal theta, z-scored across all
trials), delta at the 28 cells (``delta_hip_basal`` = ``post - basal``,
z-scored across cells), expectancy ``exp`` at the trial level with a subject
random slope.

Covariates
----------
``edad_z``   — age in months (``edad_meses``), z-scored across the 14 analysed
              subjects.
``sesion_z`` — number of sessions (``xsesion``), z-scored across the same 14.

Subject-level covariates are constant within subject, so they enter at the
**cell** level in both equations (they cannot vary across trials).  They are
standardised across the analysed subjects via
``prepare_trial_cells(..., covariate_zscore_cols=...)``.  ``Escolaridad`` is
deliberately not modelled (r ≈ .88 with age in months).

Equations
---------
theta_z ~ N(mu_theta, sigma_trial)                  # neural path (a), all trials
    eta_theta = alpha_theta_subj[cell]
              + a_intv * intv + a_tmom * tmom2 + a_inter * intv*tmom2
              + a_basal * basal
              + a_edad * edad_z + a_sesion * sesion_z            # covariates
    mu_theta  = eta_theta[trial_cell] + a_exp_subj[trial_subj] * exp_z

delta_z ~ N(mu_delta, sigma_delta)                  # behavioural path (b + c')
    mu_delta = alpha_delta_subj[cell]
             + b_theta * eta_theta
             + c_intv * intv + c_tmom * tmom2 + c_inter * intv*tmom2
             + c_basal * basal
             + c_edad * edad_z + c_sesion * sesion_z            # covariates

Indirect (mediated) effect   = a_intv * b_theta   (holding covariates constant)
Total effect of intervention = a_intv * b_theta + c_intv

Covariates enter as main effects in both equations and are not interacted with
the intervention.  With 14 subjects their slopes are wide and describe the
sample, not causal effects.

Shared specification: data prep from ``src.utils.trial_cell_model``; sampler,
prior/posterior checks, summary and figures from ``src.utils.fit_model``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pymc as pm

from src.utils.load_preprocess import (build_theta_with_intervention,
                                       DEFAULT_THETA_PATH,
                                       load_subject_covariates)
from src.utils.fit_model import fit_and_summarize
from src.utils.trial_cell_model import prepare_trial_cells, trial_cell_arrays

MODEL_NAME = 'basal_delta_go_trial_theta_covariates'
TRIAL_TYPE = 'GO_t'
THETA_PATH = DEFAULT_THETA_PATH
DELTA_COL = 'delta_hip_basal'
THETA_COL = 'theta_delta'


joint = build_theta_with_intervention(theta_path=THETA_PATH, save_to=None)

print("Trial types in the joint data:")
print(joint['names'].value_counts(dropna=False).to_string())

covariates = load_subject_covariates()

df, cells = prepare_trial_cells(
    joint, trial_type=TRIAL_TYPE, delta_col=DELTA_COL,
    theta_col=THETA_COL,
    covariates=covariates,
    covariate_zscore_cols={'edad_meses': 'edad_z', 'xsesion': 'sesion_z'},
    data_path=f'results/{MODEL_NAME}_data.csv',
)

arrays = trial_cell_arrays(df, cells, extra_cols=['edad_z', 'sesion_z'])

with pm.Model(coords={'subject': arrays['subjects'],
                      'cell': np.arange(arrays['n_cells'])}) as model:
    # --- Theta equation: subject random intercept + expectancy random slope
    alpha_theta_mu = pm.Normal('alpha_theta_mu', 0, 1)
    alpha_theta_sigma = pm.HalfNormal('alpha_theta_sigma', 0.5)
    alpha_theta_offset = pm.Normal('alpha_theta_offset', 0, 1,
                                   dims='subject')
    alpha_theta_subj = pm.Deterministic(
        'alpha_theta_subject',
        alpha_theta_mu + alpha_theta_offset * alpha_theta_sigma,
        dims='subject',
    )

    a_exp_mu = pm.Normal('a_exp_mu', 0, 1)
    a_exp_sigma = pm.HalfNormal('a_exp_sigma', 0.5)
    a_exp_offset = pm.Normal('a_exp_offset', 0, 1, dims='subject')
    a_exp_subj = pm.Deterministic(
        'a_exp_subject',
        a_exp_mu + a_exp_offset * a_exp_sigma,
        dims='subject',
    )

    a_intv = pm.Normal('a_intv', 0, 1)
    a_tmom = pm.Normal('a_tmom', 0, 1)
    a_inter = pm.Normal('a_inter', 0, 1)
    a_basal = pm.Normal('a_basal', 0, 1)
    a_edad = pm.Normal('a_edad', 0, 1)        # age in months (z)
    a_sesion = pm.Normal('a_sesion', 0, 1)    # number of sessions (z)

    eta_theta = pm.Deterministic(
        'eta_theta',
        alpha_theta_subj[arrays['cell_subj']]
        + a_intv * arrays['intv']
        + a_tmom * arrays['tmom2']
        + a_inter * arrays['intv'] * arrays['tmom2']
        + a_basal * arrays['basal']
        + a_edad * arrays['edad_z']
        + a_sesion * arrays['sesion_z'],
        dims='cell',
    )

    sigma_trial = pm.HalfStudentT('sigma_trial', 4, 1)
    mu_theta = (eta_theta[arrays['trial_cell']]
                + a_exp_subj[arrays['trial_subj']] * arrays['exp'])
    pm.Normal('likelihood_theta', mu_theta, sigma_trial,
              observed=arrays['theta'])

    # --- Behavioural equation: subject random intercept
    alpha_delta_mu = pm.Normal('alpha_delta_mu', 0, 1)
    alpha_delta_sigma = pm.HalfNormal('alpha_delta_sigma', 0.5)
    alpha_delta_offset = pm.Normal('alpha_delta_offset', 0, 1,
                                   dims='subject')
    alpha_delta_subj = pm.Deterministic(
        'alpha_delta_subject',
        alpha_delta_mu + alpha_delta_offset * alpha_delta_sigma,
        dims='subject',
    )

    b_theta = pm.Normal('b_theta', 0, 1)

    c_intv = pm.Normal('c_intv', 0, 1)
    c_tmom = pm.Normal('c_tmom', 0, 1)
    c_inter = pm.Normal('c_inter', 0, 1)
    c_basal = pm.Normal('c_basal', 0, 1)
    c_edad = pm.Normal('c_edad', 0, 1)
    c_sesion = pm.Normal('c_sesion', 0, 1)
    sigma_delta = pm.HalfStudentT('sigma_delta', 4, 1)

    mu_delta = (
        alpha_delta_subj[arrays['cell_subj']]
        + b_theta * eta_theta
        + c_intv * arrays['intv']
        + c_tmom * arrays['tmom2']
        + c_inter * arrays['intv'] * arrays['tmom2']
        + c_basal * arrays['basal']
        + c_edad * arrays['edad_z']
        + c_sesion * arrays['sesion_z']
    )
    pm.Normal('likelihood_delta', mu_delta, sigma_delta,
              observed=arrays['delta'])

    indirect_intv = pm.Deterministic('indirect_intv', a_intv * b_theta)
    total_intv = pm.Deterministic('total_intv', a_intv * b_theta + c_intv)

var_names = [
    'a_exp_mu',
    'a_intv', 'a_tmom', 'a_inter', 'a_basal', 'a_edad', 'a_sesion',
    'b_theta',
    'c_intv', 'c_tmom', 'c_inter', 'c_basal', 'c_edad', 'c_sesion',
    'indirect_intv', 'total_intv',
    'sigma_trial', 'sigma_delta',
]

idata, summary = fit_and_summarize(
    model, var_names, MODEL_NAME,
    title=f"trial-theta cell-delta + age + sessions ({TRIAL_TYPE} trials)",
)

print(idata)
print("Done. Bye!")
