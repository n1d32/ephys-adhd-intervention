"""
Reads data/data_long_deltas_integrada_21012021_main and constructs a long-format DataFrame
with columns: hip_basal, delta_hip, intervention (TPMS | TPAD).

Each subject contributes two rows (one per intervention).

Rules:
- time == 1 -> hip_basal value
- TMomento == 1: subject took TPSM first, TPAD second
    * delta TPMS = time 2 - time 1
    * delta TPAD = time 3 - time 2
- TMomento == 2: subject took TPAD first, TPSM second
    * delta TPAD = time 2 - time 1
    * delta TPMS = time 3 - time 2


array(['Basal', 'Post_FBT', 'Post_FBT_CPT', 'Post_CPT', 'Post_CPT_FBT'],


The resulting DataFrame is suitable for the regression model:
    delta_hip (z-scored) ~ intervention * TMomento + basal (z-scored),
    groups = N_participante

Also provides load_gonogo_data() for reading the Go/No-Go theta-band data,
add_trial_type() to expose GO vs No-Go trials as a numeric regressor, and
build_theta_with_intervention() to join both sources for the joint model.
"""

import pandas as pd
from scipy.stats import zscore

from src.utils.subject_utils import _normalise_subject


#  Default raw trial-level theta data
#  This is the only theta file used by the models: its ``Ex_model`` column
#  has non-degenerate expectancy values.
DEFAULT_THETA_PATH = "data/data_tdah_grupo_theta_main_EX_corrected.csv"


#  Per-subject overrides for the ``Condicion_real`` -> intervention mapping.
#
#  ``build_theta_with_intervention`` maps each post-intervention condition to
#  TPMS/TPAD from the session order implied by ``TMomento`` in the
#  intervention file:
#
#      TMomento == 1 (TPMS first):  Post_CPT     -> TPMS, Post_CPT_FBT -> TPAD
#      TMomento == 2 (TPAD first):  Post_FBT     -> TPAD, Post_FBT_CPT -> TPMS
#
#  A few subjects carry a ``Condicion_real`` labelling that contradicts that
#  behavioural session order.  Those exceptions are listed here explicitly
#  (instead of silently guessing per row) so that they are documented,
#  auditable and cannot drop a subject from the analysis.
SUBJECT_CONDITION_INTERVENTION = {
    # DASA (N_participante = 4) is recorded as TMomento = 2 ("Indirecta",
    # FBT/TPAD first).  Three behavioural encodings agree that its first
    # post-intervention measurement (time 2) is TPAD:
    #   * ``TMomento == 2`` and ``terapia == 'Indirecta'``;
    #   * the ``intervencion`` order column (``Post_CPT`` is the first post
    #     block, ``intervencion == 2``, exactly as in every TMomento == 1
    #     subject);
    #   * the wide ``BaHiperTPSM``/``BaHiperTPAD`` deltas, where the *first*
    #     intervention equals ``time2 - baseline`` for all 16 subjects
    #     (DASA: BaHiperTPAD = -3 = 47 - 50).
    # The theta file, however, labels its two post blocks with the
    # TMomento == 1 names (``Post_CPT``, ``Post_CPT_FBT``).  Read in block
    # order, DASA's first post block is therefore TPAD and the second TPMS.
    'DASA': {'Post_CPT': 'TPAD', 'Post_CPT_FBT': 'TPMS'},
}


#  Load intervention data
def load_intervention_data(
    path: str = "data/data_long_deltas_integrada_21012021_main.csv",
) -> pd.DataFrame:
    """Read and clean the intervention data CSV."""
    df = pd.read_csv(path, sep=';')

    df = df[['ID_LAB', 'N_participante', 'Edad', 'Escolaridad', 'TMomento',
             'xsesion', 'time', 'Basc_hiperatividad']]
    df.columns = df.columns.str.strip()
    return df


#  Subject-level covariates (age, schooling, sessions)
def edad_to_months(value):
    """Convert the ``YY.MM`` age encoding of the source CSV to months.

    ``Edad`` stores years and months without a separator, so ``'7.1'`` means
    7 years and **10** months and ``'8'`` means 8 years and 0 months.  The
    column must therefore be read as text: as a float, ``6.10`` and ``6.1``
    are indistinguishable.
    """
    if pd.isna(value):
        return float('nan')
    txt = str(value).strip()
    if txt == '':
        return float('nan')
    if '.' in txt:
        years_str, months_str = txt.split('.', 1)
        months_str = (months_str + '0')[:2]  # '1' -> '10'
    else:
        years_str, months_str = txt, '0'
    years = int(float(years_str))
    months = int(months_str)
    assert 0 <= months <= 11, f"Invalid month component in Edad={txt!r}"
    return years * 12 + months


def load_subject_covariates(
    path: str = "data/data_long_deltas_integrada_21012021_main.csv",
) -> pd.DataFrame:
    """One row per subject with the between-subject covariates.

    Columns: ``N_participante``, ``ID_LAB``, ``Edad`` (original ``YY.MM``
    text), ``edad_meses`` (age in months), ``Escolaridad`` and ``xsesion``
    (number of sessions).

    All three covariates are constant within subject in the source file (this is
    asserted here) and are meant to be merged onto the analysis cells by
    ``N_participante``.  ``Escolaridad`` is returned for description only: in
    this sample it correlates r = .88 with age in months, so it is redundant
    with ``Edad`` and is not used as a predictor.
    """
    raw = pd.read_csv(path, sep=';', dtype={'Edad': str, 'ID_LAB': str})
    cols = ['N_participante', 'ID_LAB', 'Edad', 'Escolaridad', 'xsesion']
    cov = raw[cols].dropna(subset=['N_participante']).copy()
    cov['N_participante'] = cov['N_participante'].astype(float).astype(int)

    # Covariates are subject constants: check before collapsing the rows
    varying = (
        cov.groupby('N_participante')[['Edad', 'Escolaridad', 'xsesion']]
        .nunique()
        .gt(1)
    )
    assert not varying.any().any(), (
        "Covariates vary within subject for N_participante = "
        f"{varying.index[varying.any(axis=1)].tolist()}"
    )
    cov = cov.drop_duplicates('N_participante').reset_index(drop=True)

    cov['edad_meses'] = cov['Edad'].apply(edad_to_months)
    cov['Escolaridad'] = pd.to_numeric(cov['Escolaridad'], errors='coerce')
    cov['xsesion'] = pd.to_numeric(cov['xsesion'], errors='coerce')
    return cov


#  Make intervention data long format
def build_long_format(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform the wide-format (3 time points per subject) CSV data
    into a long-format DataFrame with one row per intervention per subject.
    """
    records = []

    for n_participante, grupo in df.groupby('N_participante'):
        tmomento = grupo['TMomento'].iloc[0]

        basal = grupo.loc[grupo['time'] == 1, 'Basc_hiperatividad'].iloc[0]
        val_t2 = grupo.loc[grupo['time'] == 2, 'Basc_hiperatividad'].iloc[0]
        val_t3 = grupo.loc[grupo['time'] == 3, 'Basc_hiperatividad'].iloc[0]

        if tmomento == 1:
            # TPMS first (time 2), then TPAD (time 3)
            delta_tpms = val_t2 - basal
            delta_tpad = val_t3 - val_t2
            # Change from baseline for BOTH interventions
            delta_tpms_basal = val_t2 - basal
            delta_tpad_basal = val_t3 - basal
        else:
            # TMomento == 2: TPAD first (time 2), then TPMS (time 3)
            delta_tpad = val_t2 - basal
            delta_tpms = val_t3 - val_t2
            # Change from baseline for BOTH interventions
            delta_tpms_basal = val_t3 - basal
            delta_tpad_basal = val_t2 - basal

        records.append({
            'N_participante': n_participante,
            'hip_basal': basal,
            'delta_hip': delta_tpms,
            'delta_hip_basal': delta_tpms_basal,
            'intervention': 'TPMS',
            'TMomento': tmomento,
        })
        records.append({
            'N_participante': n_participante,
            'hip_basal': basal,
            'delta_hip': delta_tpad,
            'delta_hip_basal': delta_tpad_basal,
            'intervention': 'TPAD',
            'TMomento': tmomento,
        })

    long_df = pd.DataFrame(records)

    ### Check z-score !!
    # Add z-scored versions for the regression model
    long_df['hip_basal_z'] = zscore(long_df['hip_basal'])
    long_df['delta_hip_z'] = zscore(long_df['delta_hip'])
    long_df['delta_hip_basal_z'] = zscore(long_df['delta_hip_basal'])

    return long_df


#  Loads Go/No-Go theta data
def load_gonogo_data(
    path=DEFAULT_THETA_PATH,
) -> pd.DataFrame:
    """
    Load the Go/No-Go theta-band power data and reconstruct stored
    floating-point values that lost their decimal point during export.

    The columns ``theta_mean`` and ``theta_cm_amp`` are encoded as
    integers whose true value is obtained by dividing by 10**14.

    Parameters
    ----------
    path : str
        Path to the raw CSV file (semicolon-separated).  Defaults to
        ``DEFAULT_THETA_PATH`` (the corrected ``Ex_model`` file).
    reconstruct_theta : bool, default=True
        If True, reconstruct ``theta_mean`` and ``theta_cm_amp`` by
        dividing by 10**14.  If False, leave them as raw integers.
    save_to : str or None
        Where to save the cleaned DataFrame.  Pass None to skip saving.

    Returns
    -------
    pd.DataFrame
        The cleaned Go/No-Go theta data.
    """
    df = pd.read_csv(path, sep=",")
    myvars = [
        "response", "rt", "good", "Sub", "accuracy", "error",
        "intervencion", "names", "est", "resp", "laten", "T1",
        "seq", "Uno", "Condicion_real", "trial", "Ex_model",
        "theta_mean", "theta_cm_freq", "theta_cm_amp", "valid_EEG",
    ]
    df = df[myvars]

    if False:
        df.to_csv(save_to, index=False)
        print(f"Saved cleaned Go/No-Go theta data → {save_to}")

    return df


#  Trial-type helper
def add_trial_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add explicit trial-type columns to the trial-level Go/No-Go data.

    The ``names`` column mixes the two conditions of the task in a single
    string ('GO_t' / 'NGOt').  Downstream models need a numeric dummy so
    that trial type can enter the regression *explicitly* instead of being
    pooled away.

    Columns added
    -------------
    trial_type : str
        ``'GO'`` for ``names == 'GO_t'``, ``'NOGO'`` for ``names == 'NGOt'``
        (NaN for any unexpected label).
    nogo : int
        1 for No-Go trials, 0 otherwise — ready to be used as a regressor.

    Examples
    --------
    >>> add_trial_type(pd.DataFrame({'names': ['GO_t', 'NGOt']}))['nogo'].tolist()
    [0, 1]
    """
    df = df.copy()
    df['trial_type'] = df['names'].map({'GO_t': 'GO', 'NGOt': 'NOGO'})
    df['nogo'] = (df['names'] == 'NGOt').astype(int)
    return df


#  Joint data builder
def build_theta_with_intervention(
    intervention_path="data/data_long_deltas_integrada_21012021_main.csv",
    save_to="data/gonogo_theta_with_deltas.csv",
    theta_path=DEFAULT_THETA_PATH,
) -> pd.DataFrame:
    """
    Join the Go/No-Go theta data with the intervention deltas so that
    a joint (mediation) model can be fitted.

    The function:

    1. Loads the raw trial-level theta data and adds a standardised
       ``Subject`` column (4-letter code) and explicit trial-type columns
       (``trial_type``, ``nogo``) via :func:`add_trial_type`.
    2. Loads the intervention data and builds the long-format deltas via
       :func:`build_long_format`.
    3. Maps each trial's ``Condicion_real`` to the appropriate ``hip_basal`` /
       ``delta_hip`` / ``intervention`` based on ``TMomento``.

    **Condition-to-delta mapping rules**

    .. code-block:: text

        TMomento == 1 (TPMS first, TPAD second):
            'Basal'       → hip_basal
            'Post_CPT'    → delta_hip, intervention='TPMS'
            'Post_CPT_FBT'→ delta_hip, intervention='TPAD'

        TMomento == 2 (TPAD first, TPSM second):
            'Basal'       → hip_basal
            'Post_FBT'    → delta_hip, intervention='TPAD'
            'Post_FBT_CPT'→ delta_hip, intervention='TPMS'

    Subject-specific exceptions to these rules are listed in
    :data:`SUBJECT_CONDITION_INTERVENTION` (currently DASA, whose theta labels
    follow the ``TMomento == 1`` names even though the subject is
    ``TMomento == 2``).  After mapping, the function raises if any
    post-intervention trial fails to resolve to an intervention, so a subject
    cannot be dropped silently by a labelling mismatch.

    The result is saved to ``save_to`` and also returned as a DataFrame.
    ``data/gonogo_theta_with_deltas.csv`` is therefore a *derived
    artefact*, not an input: it is rewritten on every call, so hand edits
    are lost the next time a model script runs.  Change the filtering or
    the columns here (or in the model scripts) instead.

    Parameters
    ----------
    intervention_path : str
        Path to the raw intervention data CSV.
    save_to : str or None
        Where to save the joined result; ``None`` skips saving.
    theta_path : str
        Path to the raw trial-level theta CSV.  Defaults to
        ``DEFAULT_THETA_PATH``
        (``data/data_tdah_grupo_theta_main_EX_corrected.csv``), the
        ``Ex_model`` file used by every model.

    Returns
    -------
    pd.DataFrame
        Joined trial-level data with columns:
        ``Sub``, ``Subject``, ``Condicion_real``, ``names``, ``trial_type``,
        ``nogo``, ``theta_mean``, ``theta_basal_mean``, ``theta_delta``,
        ``hip_basal``, ``delta_hip``, ``delta_hip_basal``, ``intervention``,
        ``TMomento``, ``N_participante``, plus any auxiliary theta columns.
        ``delta_hip`` references the second post-intervention measurement to
        the first one (``post2 - post1``); ``delta_hip_basal`` references both
        measurements to baseline (``post - basal``).  ``theta_delta`` is the
        per-trial ``theta_mean`` minus the subject's basal theta mean.
    """
    ### 1. Load raw trial-level theta data (no aggregation)
    theta = load_gonogo_data(path=theta_path)
    theta['Subject'] = theta['Sub'].apply(_normalise_subject)
    theta = add_trial_type(theta)   # adds 'trial_type' and 'nogo' columns

    ### 1b. Baseline-referenced theta (per-trial change from basal).
    # Basal theta is a subject-level constant (mean over the subject's own
    # pre-intervention Go/No-Go block, restricted to valid-EEG trials), so
    # ``theta_delta = theta_mean - theta_basal_mean`` is a per-trial
    # "change from baseline" score analogous to ``delta_hip_basal``.
    basal = theta[(theta['Condicion_real'] == 'Basal')
                  & (theta['valid_EEG'] == 1)]
    theta_basal_mean = basal.groupby('Subject')['theta_mean'].mean()
    # Fallback: any subject without valid-EEG basal trials uses all basal trials.
    theta_basal_all = (theta[theta['Condicion_real'] == 'Basal']
                       .groupby('Subject')['theta_mean'].mean())
    theta['theta_basal_mean'] = (theta['Subject'].map(theta_basal_mean)
                                 .fillna(theta['Subject'].map(theta_basal_all)))
    theta['theta_delta'] = theta['theta_mean'] - theta['theta_basal_mean']

    ### 2. Intervention long-format data
    int_raw = load_intervention_data(intervention_path)
    int_long = build_long_format(int_raw)  # N_participante, hip_basal, ...
    int_long['Subject'] = int_long['N_participante'].map(
        int_raw[['N_participante', 'ID_LAB']]
        .drop_duplicates()
        .set_index('N_participante')['ID_LAB']
        .apply(_normalise_subject)
    )

    # Build lookups from the intervention long format
    basal_lookup = (
        int_long[['Subject', 'hip_basal']]
        .drop_duplicates('Subject')
        .set_index('Subject')['hip_basal']
    )
    delta_lookup = (
        int_long[['Subject', 'intervention', 'delta_hip']]
        .set_index(['Subject', 'intervention'])
    )
    delta_basal_lookup = (
        int_long[['Subject', 'intervention', 'delta_hip_basal']]
        .set_index(['Subject', 'intervention'])
    )
    tmom_lookup = (
        int_long[['Subject', 'TMomento']]
        .drop_duplicates('Subject')
        .set_index('Subject')['TMomento']
    )

    # 3. Map conditions to deltas at the trial level
    theta['TMomento'] = theta['Subject'].map(tmom_lookup)

    def _map_row(row):
        subj = row['Subject']
        cond = row['Condicion_real']
        tmom = row['TMomento']

        if cond == 'Basal':
            return pd.Series({
                'hip_basal': basal_lookup.get(subj, None),
                'delta_hip': None,
                'delta_hip_basal': None,
                'intervention': None,
            })

        if tmom == 1:
            intv = 'TPMS' if cond == 'Post_CPT' else (
                'TPAD' if cond == 'Post_CPT_FBT' else None)
        else:
            intv = 'TPAD' if cond == 'Post_FBT' else (
                'TPMS' if cond == 'Post_FBT_CPT' else None)

        # Explicit per-subject exception takes precedence over the
        # TMomento-based convention (see SUBJECT_CONDITION_INTERVENTION).
        override = SUBJECT_CONDITION_INTERVENTION.get(subj)
        if override is not None:
            intv = override.get(cond)

        if intv is None:
            return pd.Series({'hip_basal': None, 'delta_hip': None,
                              'delta_hip_basal': None, 'intervention': None})

        try:
            delta_val = delta_lookup.loc[(subj, intv), 'delta_hip']
            delta_basal_val = delta_basal_lookup.loc[(subj, intv),
                                                     'delta_hip_basal']
        except KeyError:
            delta_val = None
            delta_basal_val = None

        return pd.Series({
            'hip_basal': basal_lookup.get(subj, None),
            'delta_hip': delta_val,
            'delta_hip_basal': delta_basal_val,
            'intervention': intv,
        })

    joined = theta.join(theta.apply(_map_row, axis=1))

    # Guard: every post-intervention trial must resolve to TPMS or TPAD.
    # Without this, a mislabelled ``Condicion_real`` (or a subject missing
    # from SUBJECT_CONDITION_INTERVENTION) silently yields all-NaN deltas and
    # the subject quietly disappears from the analysis.
    post = joined[joined['Condicion_real'] != 'Basal']
    unresolved = post['intervention'].isna()
    if unresolved.any():
        bad = (
            post.loc[unresolved]
            .groupby('Subject')['Condicion_real']
            .apply(lambda s: sorted(map(str, s.unique())))
            .to_dict()
        )
        raise ValueError(
            "Condition -> intervention mapping failed for post-intervention "
            f"trials of {bad}.  Their Condicion_real labels do not follow the "
            "TMomento convention; add an explicit entry to "
            "SUBJECT_CONDITION_INTERVENTION in load_preprocess.py."
        )

    # Bring in N_participante for completeness
    np_lookup = (
        int_long[['Subject', 'N_participante']]
        .drop_duplicates('Subject')
        .set_index('Subject')['N_participante']
    )
    joined['N_participante'] = joined['Subject'].map(np_lookup)

    ### 4. Save and return
    if save_to:
        joined.to_csv(save_to, index=False)
        print(f"Saved joined theta + intervention data → {save_to}")

    return joined


#  Entry point (demonstration)
if __name__ == '__main__':
    # --- Intervention data only ---
    df_raw = load_intervention_data()
    result = build_long_format(df_raw)
    print(result)
    print(f'\nShape: {result.shape}')
    print(f'\nColumns: {list(result.columns)}')
    result.to_csv('results/data_long.csv')

    print("\n" + "=" * 60)

    # --- Go/No-Go theta data ---
    gng = load_gonogo_data()
    print(f'\nShape: {gng.shape}')
    print(f'Columns: {list(gng.columns)}')
    print(gng[["theta_mean", "theta_cm_freq", "theta_cm_amp"]].head())

    print("\n" + "=" * 60)

    # --- Joint data ---
    joint = build_theta_with_intervention()
    print(f'\nShape: {joint.shape}')
    print(f'Columns: {list(joint.columns)}')
    print(joint.to_string())