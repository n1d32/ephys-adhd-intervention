#! /bin/bash

# Trial-level theta + cell-level delta joint mediation suite (primary analysis).
# Theta (the neural mediator) is modelled at the trial level (every GO trial),
# delta (hyperactivity change) at the 28 subject x intervention cells; the two
# are linked by the latent cell-mean theta.  See src/utils/trial_cell_model.py.
#
# Logs are written to logs/final_runs/<step>.log.

set -euo pipefail

source .venv/bin/activate
mkdir -p logs/final_runs

run() {
    local name="$1"
    shift
    echo
    echo "=== ${name} ==="
    "$@" 2>&1 | tee "logs/final_runs/${name}.log"
}

# The four models share the same data prep and sampler config; they differ only
# in the likelihood block (mediator / expectancy / covariates).
run trial_theta            python src/models/joint_model_basal_delta_go_trial_theta.py
run trial_no_theta         python src/models/joint_model_basal_delta_go_trial_no_theta.py
run trial_theta_no_ex      python src/models/joint_model_basal_delta_go_trial_theta_no_ex.py
run trial_theta_covariates python src/models/joint_model_basal_delta_go_trial_theta_covariates.py

# Comparison (LOO + coefficient table + covariate shift), figures, report.
run model_comparison python src/auditing/model_comparison.py
run results_figures  python src/visualization/results_figures.py
run model_graph      python src/visualization/model_graph.py
run report           python src/auditing/report.py
