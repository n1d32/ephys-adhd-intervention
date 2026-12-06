"""
Subject ID normalization and within-group z-scoring utilities.

Provides a mapping and functions to convert inconsistent subject
identifiers (from intervention data ID_LAB codes) to standard
4-letter subject codes used in the Go/No-Go data.

Also provides :func:`zscore_within` for robust within-group
standardisation of continuous variables.
"""

import re
import numpy as np
import pandas as pd


# Explicit mapping from intervention ID_LAB code segment
# (the part before the first date) to the 4-letter subject
# code used in the Go/No-Go data (Sub column).
# This is needed because the ID_LAB encoding is inconsistent.
_ID_LAB_TO_SUBJECT = {
    'A_CC':  'AICC',
    'ADSA':  'ADSA',
    'DAFH':  'DAFH',
    'DASA':  'DASA',
    'EACH':  'EACH',
    'F_CP':  'FPCP',
    'J_OR':  'JAOR',
    'JFVS':  'JFVS',
    'EEPA':  'EEPA',
    'LSPA':  'LSPA',
    'RAOR':  'RAOR',
    'TAGR':  'TAGP',   # typo in intervention data vs gonogo Sub
    'BAPN':  'BAPN',
    'BAAM':  'BAAM',
    'VSSL':  'VSSL',
    'IAMS':  'IAMS',
}


def _extract_code_segment(name: str) -> str:
    """
    Extract the code segment from a subject identifier, i.e. everything
    before the first 8-digit number (a date).

    Examples
    --------
    'AICC_14072012'       → 'AICC'
    'F_CP_28062013_decoys'→ 'F_CP'
    'TAGR_08022012_decoys'→ 'TAGR'
    'BAAM_18082011'       → 'BAAM'
    """
    parts = name.strip().split('_')
    fragments = []
    for p in parts:
        if re.match(r'^\d{8}', p):
            break
        fragments.append(p)
    if len(fragments) == 1:
        return fragments[0]
    return '_'.join(fragments)


def _normalise_subject(name: str) -> str:
    """
    Convert a subject identifier to a standard 4-letter code.

    Strategy:
    1. Extract the code segment before the first 8-digit number.
    2. If that segment is in the explicit mapping ``_ID_LAB_TO_SUBJECT``,
       return the mapping value (handles messy cases like TAGR→TAGP).
    3. Otherwise, if the original name matches the Go/No-Go Sub pattern
       ``'XXXX_YYYYYYYY'``, use the first 4 chars.
    4. Fallback: first 4 uppercase chars of the code segment.

    Examples
    --------
    >>> _normalise_subject('AICC_14072012')
    'AICC'
    >>> _normalise_subject('F_CP_28062013_05112019')
    'FPCP'
    >>> _normalise_subject('J_OR_28082011')
    'JAOR'
    >>> _normalise_subject('A_CC_10072012_10112019')
    'AICC'
    >>> _normalise_subject('TAGR_08022012_07112019')
    'TAGP'
    """
    if not isinstance(name, str):
        return None
    s = name.strip()
    code = _extract_code_segment(s)

    # 1. Explicit mapping first (catches TAGR→TAGP etc.)
    if code in _ID_LAB_TO_SUBJECT:
        return _ID_LAB_TO_SUBJECT[code]

    # 2. Go/No-Go Sub pattern
    if re.match(r'^[A-Za-z]{4}_\d{8}', s):
        return s[:4].upper()

    # 3. Fallback
    return code[:4].upper()


def zscore_within(df, group_col, value_col, ddof=0):
    """
    Z-score *value_col* within each group defined by *group_col*.

    Returns a pandas Series aligned with the input DataFrame.

    Robust to edge cases that break ``scipy.stats.zscore`` inside
    ``groupby().transform()``:

    - Groups with < 2 valid observations → returns 0.0 for all rows
    - Groups with zero variance (constant values) → returns 0.0
    - NaN inputs are preserved as NaN in the output

    Parameters
    ----------
    df : pd.DataFrame
    group_col : str
        Column name defining groups (e.g. ``'Subject'``).
    value_col : str
        Column name of the continuous variable to standardise.
    ddof : int, default=0
        Delta degrees of freedom for the standard deviation.

    Returns
    -------
    pd.Series
        Z-scored values, same index as *df*.
    """
    def _zscore_group(series):
        valid = series.dropna()
        n = len(valid)
        if n < 2:
            return pd.Series(0.0, index=series.index)
        mean = valid.mean()
        std = valid.std(ddof=ddof)
        if std == 0 or np.isnan(std):
            return pd.Series(0.0, index=series.index)
        return (series - mean) / std

    return df.groupby(group_col)[value_col].transform(_zscore_group)
