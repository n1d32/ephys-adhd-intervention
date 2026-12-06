"""Joint model (no mediation) with trial-level theta and cell-level delta:
intervention → Δtheta, intervention → Δhiperactividad (direct effects only).

Same analysis set, standardisation and trial/cell design as
``joint_model_basal_delta_go_trial_theta.py``, but the mediator does **not**
enter the delta equation (``b_theta`` ≡ 0).  Theta is still modelled at the
trial level (every GO trial), delta at the 28 cells; the two equations are now
independent, so the model is a direct-effects-only reference against which the
mediation path is tested.

Equations
---------
theta_z ~ N(mu_theta, sigma_trial)                  # neural path (a), all trials
    eta_theta = alpha_theta_subj[cell]
              + a_intv * intv + a_tmom * tmom2 + a_inter * intv*tmom2
              + a_basal * basal
    mu_theta  = eta_theta[trial_cell] + a_exp_subj[trial_subj] * exp_z

delta_z ~ N(mu_delta, sigma_delta)                  # behavioural path (c' only)
    mu_delta = alpha_delta_subj[cell]
             + c_intv * intv + c_tmom * tmom2 + c_inter * intv*tmom2
             + c_basal * basal

total_intv = c_intv   (no mediator: the total effect equals the direct effect)

Shared specification: data prep from ``src.utils.trial_cell_model``; sampler,
prior/posterior checks, summary and figures from ``src.utils.fit_model``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pymc as pm

from src.utils.load_preprocess import (build_theta_with_intervention,
                                       DEFAULT_THETA_PATH)
from src.utils.fit_model import fit_and_summarize
from src.utils.trial_cell_model import prepare_trial_cells, trial_cell_arrays

MODEL_NAME = 'basal_delta_go_trial_no_theta'
TRIAL_TYPE = 'GO_t'
THETA_PATH = DEFAULT_THETA_PATH
DELTA_COL = 'delta_hip_basal'
THETA_COL = 'theta_delta'


joint = build_theta_with_intervention(theta_path=THETA_PATH, save_to=None)

print("Trial types in the joint data:")
print(joint['names'].value_counts(dropna=False).to_string())

df, cells = prepare_trial_cells(
    joint, trial_type=TRIAL_TYPE, delta_col=DELTA_COL,
    theta_col=THETA_COL, data_path=f'results/{MODEL_NAME}_data.csv',
)

arrays = trial_cell_arrays(df, cells)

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

    eta_theta = pm.Deterministic(
        'eta_theta',
        alpha_theta_subj[arrays['cell_subj']]
        + a_intv * arrays['intv']
        + a_tmom * arrays['tmom2']
        + a_inter * arrays['intv'] * arrays['tmom2']
        + a_basal * arrays['basal'],
        dims='cell',
    )

    sigma_trial = pm.HalfStudentT('sigma_trial', 4, 1)
    mu_theta = (eta_theta[arrays['trial_cell']]
                + a_exp_subj[arrays['trial_subj']] * arrays['exp'])
    pm.Normal('likelihood_theta', mu_theta, sigma_trial,
              observed=arrays['theta'])

    # --- Behavioural equation (direct effects only)
    alpha_delta_mu = pm.Normal('alpha_delta_mu', 0, 1)
    alpha_delta_sigma = pm.HalfNormal('alpha_delta_sigma', 0.5)
    alpha_delta_offset = pm.Normal('alpha_delta_offset', 0, 1,
                                   dims='subject')
    alpha_delta_subj = pm.Deterministic(
        'alpha_delta_subject',
        alpha_delta_mu + alpha_delta_offset * alpha_delta_sigma,
        dims='subject',
    )

    c_intv = pm.Normal('c_intv', 0, 1)
    c_tmom = pm.Normal('c_tmom', 0, 1)
    c_inter = pm.Normal('c_inter', 0, 1)
    c_basal = pm.Normal('c_basal', 0, 1)
    sigma_delta = pm.HalfStudentT('sigma_delta', 4, 1)

    mu_delta = (
        alpha_delta_subj[arrays['cell_subj']]
        + c_intv * arrays['intv']
        + c_tmom * arrays['tmom2']
        + c_inter * arrays['intv'] * arrays['tmom2']
        + c_basal * arrays['basal']
    )
    pm.Normal('likelihood_delta', mu_delta, sigma_delta,
              observed=arrays['delta'])

    total_intv = pm.Deterministic('total_intv', c_intv)

var_names = [
    'a_exp_mu',
    'a_intv', 'a_tmom', 'a_inter', 'a_basal',
    'c_intv', 'c_tmom', 'c_inter', 'c_basal',
    'total_intv',
    'sigma_trial', 'sigma_delta',
]

idata, summary = fit_and_summarize(
    model, var_names, MODEL_NAME,
    title=f"trial-theta cell-delta, no mediator ({TRIAL_TYPE} trials)",
)

print(idata)
print("Done. Bye!")
