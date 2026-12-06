"""Shared data preparation for trial-level-theta + cell-level-delta joint models.

Why this module exists
----------------------
The trial/cell joint models keep the theta (neural mediator) at the *trial*
level (every GO trial) while the delta (hyperactivity change) stays at the
subject x intervention *cell* level (2 observations per subject).  This is the
"different pooling by data type" design: theta uses every trial, delta is never
pseudo-replicated, and the two are linked by the latent cell-mean theta
``eta_theta`` (see the model scripts in ``src/models``).

Mirroring the model scripts in ``src/models``, this module builds the analysis
arrays and the trial->cell / trial->subject index maps shared by every
trial/cell model, so the only thing a model script is allowed to change is its
likelihood block.

Standardisation
---------------
* ``theta_delta`` — the per-trial change from the subject's basal theta — is
  z-scored *across all trials* (pooled), which keeps the neural coefficients on
  a comparable SD scale.
* ``exp`` (expectancy, ``Ex_model``) is z-scored *within subject*: it is a
  within-subject, per-trial regressor with no between-subject meaning.
* ``delta_hip_basal`` and ``hip_basal`` are z-scored *across the 28 cells*
  (each cell weighs the same), so the behavioural equation has the same 28-cell
  scale as the neural coefficients.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import zscore

from src.utils.subject_utils import zscore_within


def prepare_trial_cells(joint, trial_type="GO_t", delta_col="delta_hip_basal",
                        theta_col="theta_delta", covariates=None,
                        covariate_zscore_cols=None, data_path=None):
    """Aggregate the behavioural side to cells, keep theta at the trial level.

    Parameters
    ----------
    joint : pandas.DataFrame
        Output of ``build_theta_with_intervention`` (trial level).
    trial_type : str
        Trial type kept for the analysis (default ``'GO_t'``).
    delta_col : str
        Behavioural outcome column, referenced to baseline (``'delta_hip_basal'``).
    theta_col : str
        Per-trial baseline-referenced theta column (``'theta_delta'``).
    data_path : str, optional
        If given, the cell-level analysis table (one row per cell) is written
        there.

    Returns
    -------
    (df, cells) : (pandas.DataFrame, pandas.DataFrame)
        ``df`` is the filtered trial-level frame (with ``theta_z``, ``exp_z``,
        ``cell_idx`` added); ``cells`` is the 28-row subject x intervention
        table (with ``delta_z``, ``basal_z``, ``intv``, ``tmom2`` added).
    """
    df = joint[
        joint[delta_col].notna()
        & joint[theta_col].notna()
        & joint["Ex_model"].notna()
        & (joint["names"] == trial_type)
    ].copy().reset_index(drop=True)

    assert not df.empty, f"No rows left for trial type {trial_type!r}"
    assert (df["names"] == trial_type).all(), "Unexpected trial types kept"

    df["intv"] = (df["intervention"] == "TPMS").astype(int)
    df["tmom2"] = (df["TMomento"] == 2).astype(int)
    df["exp_z"] = zscore_within(df, "Subject", "Ex_model")
    df["theta_z"] = zscore(df[theta_col])  # pooled across all trials

    cells = (
        df.groupby(["Subject", "intervention"], as_index=False)
        .agg(
            delta=(delta_col, "first"),
            basal=("hip_basal", "first"),
            intv=("intv", "first"),
            tmom2=("tmom2", "first"),
            n_trials=("theta_z", "size"),
            N_participante=("N_participante", "first"),
        )
        .sort_values(["Subject", "intervention"])
        .reset_index(drop=True)
    )
    cells["delta_z"] = zscore(cells["delta"])
    cells["basal_z"] = zscore(cells["basal"])

    assert cells["Subject"].nunique() * 2 == len(cells), (
        "Every subject must contribute exactly two intervention cells"
    )
    assert cells["intv"].nunique() == 2, "Both interventions must be present"

    # Subject-level covariates (age, sessions, ...) are constant within subject,
    # so they are z-scored across the analysed subjects (one value per subject)
    # and broadcast back to both cells.
    if covariates is not None:
        cov = covariates.copy()
        cov["N_participante"] = cov["N_participante"].astype(int)
        cells["N_participante"] = cells["N_participante"].astype(int)
        cov_cols = [c for c in cov.columns if c != "N_participante"]
        cells = cells.merge(cov, on="N_participante", how="left",
                            validate="many_to_one")
        assert not cells[cov_cols].isna().any().any(), (
            "Covariates missing for some subject cells: "
            f"{cells.loc[cells[cov_cols].isna().any(axis=1), 'N_participante'].unique()}"
        )
        if covariate_zscore_cols:
            subj_rows = cells.drop_duplicates("Subject").set_index("Subject")
            for raw_col, z_col in covariate_zscore_cols.items():
                if raw_col not in subj_rows.columns:
                    raise KeyError(f"{raw_col!r} not in the merged covariates")
                zmap = pd.Series(zscore(subj_rows[raw_col]),
                                 index=subj_rows.index)
                cells[z_col] = cells["Subject"].map(zmap)
            z_cols = list(covariate_zscore_cols.values())
            assert not cells[z_cols].isna().any().any(), (
                f"Missing values in standardised covariates {z_cols}"
            )

    # trial -> cell index (cell order fixed by the sort above)
    cell_keys = list(zip(cells["Subject"], cells["intervention"]))
    cell_lookup = {k: i for i, k in enumerate(cell_keys)}
    df["cell_idx"] = [cell_lookup[k] for k in zip(df["Subject"],
                                                  df["intervention"])]

    print("\nTrial/cell analysis set")
    print("-" * 60)
    print(f"trial type kept     : {trial_type}")
    print(f"delta outcome       : {delta_col}")
    print(f"theta (trial) col   : {theta_col}")
    print(f"trials (theta)      : {len(df)}")
    print(f"cells (delta)       : {len(cells)}")
    print(f"subjects            : {cells['Subject'].nunique()}")
    print(f"trials per cell     : min={cells['n_trials'].min()} "
          f"median={int(cells['n_trials'].median())} "
          f"max={cells['n_trials'].max()}")
    print("-" * 60)

    if data_path:
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        cells.to_csv(data_path, index=False)
        print(f"Data saved to {data_path}\n")

    return df, cells


def trial_cell_arrays(df, cells, extra_cols=()):
    """Return the numpy arrays/index maps shared by every trial/cell model.

    Using one function for all models guarantees the same cell and subject
    ordering, hence the same ``trial_cell`` / ``trial_subj`` / ``cell_subj``
    index maps.  ``extra_cols`` adds cell-level columns (e.g. covariate
    z-scores) to the returned dict.
    """
    cell_subj, subjects = cells["Subject"].factorize()
    subj_lookup = {s: i for i, s in enumerate(subjects)}
    arrays = dict(
        theta=df["theta_z"].values,
        exp=df["exp_z"].values,
        trial_cell=df["cell_idx"].values.astype(int),
        trial_subj=df["Subject"].map(subj_lookup).values.astype(int),
        delta=cells["delta_z"].values,
        basal=cells["basal_z"].values,
        intv=cells["intv"].values.astype(float),
        tmom2=cells["tmom2"].values.astype(float),
        cell_subj=cell_subj.astype(int),
        subjects=subjects.to_list(),
        n_cells=len(cells),
        n_trials=len(df),
    )
    for col in extra_cols:
        arrays[col] = cells[col].values
    return arrays
