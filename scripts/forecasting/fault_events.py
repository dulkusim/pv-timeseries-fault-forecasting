"""Causal evaluation anchors and retrospective, coverage-qualified targets."""

import numpy as np
import pandas as pd


def grid_inputs(status, operating):
    idx = status.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or idx.empty
        or idx.has_duplicates
        or not idx.is_monotonic_increasing
        or not idx.equals(idx.floor("min"))
        or not idx.equals(operating.index)
    ):
        raise ValueError("Invalid aligned minute index")
    if not status.dropna().isin([0, 1]).all():
        raise ValueError("Invalid status")
    grid = pd.date_range(idx[0], idx[-1], freq="min")
    return status.reindex(grid), operating.reindex(grid)


def future_evidence(status, operating, horizon):
    """Count evidence in (t,t+h], on a complete wall-clock grid within a split."""
    if horizon < 1 or not isinstance(horizon, int):
        raise ValueError("Invalid horizon")
    s, op = grid_inputs(status, operating)
    n = len(s)
    start = np.arange(n) + 1
    end = np.minimum(start + horizon, n)

    def count(mask):
        prefix = np.r_[0, np.cumsum(mask.to_numpy(dtype=bool), dtype=np.int64)]
        return prefix[end] - prefix[start]

    known = count(op.eq(1) & s.notna())
    operating_count = count(op.eq(1))
    missing = count(~op.isin([0, 1]))
    # NOT_EVALUABLE during operation remains unknown, not a negative.
    coverage = np.divide(
        known, operating_count, out=np.zeros(n), where=operating_count > 0
    )
    return pd.DataFrame(
        {
            "positive": count(op.eq(1) & s.eq(1)),
            "known": known,
            "operating": operating_count,
            "missing": missing,
            "coverage": coverage,
            "full": start + horizon <= n,
        },
        index=s.index,
    ).reindex(status.index)


def qualified_target(evidence, status, operating, coverage, mode="occurrence"):
    """Apply identical coverage requirements to positives and negatives."""
    if not 0 < coverage <= 1 or mode not in ("occurrence", "onset"):
        raise ValueError("Invalid target policy")
    valid = (
        evidence["full"]
        & evidence["missing"].eq(0)
        & evidence["known"].gt(0)
        & evidence["coverage"].ge(coverage)
        & operating.eq(1)
    )
    if mode == "onset":
        valid &= status.eq(0)
    return evidence["positive"].gt(0).astype(float).where(valid)


def observed_events(status, operating):
    """Observed contiguous fault runs; onset confirmed only after known absence."""
    s, op = grid_inputs(status, operating)
    active = s.eq(1) & op.eq(1)
    starts = active & ~active.shift(1, fill_value=False)
    ends = active & ~active.shift(-1, fill_value=False)
    confirmed = s.shift(1).eq(0) & op.shift(1).eq(1)
    return pd.DataFrame(
        {
            "start": s.index[starts],
            "end": s.index[ends],
            "confirmed_onset": confirmed.loc[starts].to_numpy(),
        }
    )


def fault_state(status, operating):
    """0 normal, 1 impending, 2 fault; unknown or censored anchors remain NaN."""
    s, op = grid_inputs(status, operating)
    normal = s.eq(0) & op.eq(1)
    active = s.eq(1) & op.eq(1)
    result = pd.Series(np.nan, index=s.index)
    result.loc[active] = 2
    # Require known operating status until the first observed fault, or all 3 minutes.
    pending = normal.copy()
    for step in (1, 2, 3):
        hit = pending & active.shift(-step, fill_value=False)
        result.loc[hit] = 1
        pending &= normal.shift(-step, fill_value=False)
    result.loc[pending] = 0
    return result.reindex(status.index)
