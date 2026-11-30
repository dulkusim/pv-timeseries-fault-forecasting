"""Index windows lazily; avoid materializing overlapping 3-D tensors."""

import numpy as np
import pandas as pd

from .config import CONTEXTUAL_FEATURES, HORIZON, PRIMARY_FEATURES, SEQ_LEN, TARGET
from .data import healthy_mask, validate_index


def window_starts(frame, healthy=True, length=SEQ_LEN, horizon=HORIZON):
    """Return starts with inputs [s,s+L), target s+L+H-1.

    The predecessor s-1 must be eligible too, because the first input has a lag.
    For healthy regression all rows through the target must be healthy.
    For inference only historical inputs/predecessor must be operating; the
    target must be operating and finite, but its fault labels are not consulted.
    """
    if length < 1 or horizon < 1:
        raise ValueError("Positive length and horizon required")
    validate_index(frame.index)
    n = len(frame)
    starts = np.arange(1, max(1, n - length - horizon + 1), dtype=np.int64)
    ends = starts + length + horizon - 1
    adjacent = frame.index.to_series().diff().eq(pd.Timedelta(minutes=1))
    gaps = np.r_[0, np.cumsum(~adjacent.to_numpy())]
    valid = gaps[ends + 1] == gaps[starts]
    eligible = (healthy_mask(frame) if healthy else frame["Op_Mask"].eq(1)).to_numpy(
        dtype=bool
    )
    bad = np.r_[0, np.cumsum(~eligible)]
    valid &= bad[ends + 1] == bad[starts - 1]
    inputs = frame[list(PRIMARY_FEATURES + CONTEXTUAL_FEATURES)].to_numpy(float)
    finite = np.isfinite(inputs).all(axis=1)
    bad_input = np.r_[0, np.cumsum(~finite)]
    valid &= bad_input[starts + length] == bad_input[starts]
    target = frame[TARGET].to_numpy(float)
    valid &= np.isfinite(target[ends]) & np.isfinite(target[starts - 1])
    return starts[valid]


def window_report(frame, length=SEQ_LEN, horizon=HORIZON):
    return {
        "rows": len(frame),
        "healthy_rows": int(healthy_mask(frame).sum()),
        "healthy_windows": len(window_starts(frame, True, length, horizon)),
        "inference_windows": len(window_starts(frame, False, length, horizon)),
    }


class WindowDataset:
    """Duck-typed PyTorch dataset; store annual arrays once, slice on demand."""

    def __init__(
        self,
        frame,
        starts,
        primary_scaler,
        target_scaler,
        length=SEQ_LEN,
        horizon=HORIZON,
    ):
        self.starts = np.asarray(starts, dtype=np.int64)
        self.length = length
        self.horizon = horizon
        primary = frame[list(PRIMARY_FEATURES)].to_numpy(dtype=np.float32)
        self.primary = (
            (primary - primary_scaler.mean_) / primary_scaler.scale_
        ).astype(np.float32)
        self.context = frame[list(CONTEXTUAL_FEATURES)].to_numpy(dtype=np.float32)
        self.actual = frame[TARGET].to_numpy(dtype=np.float32)
        self.target = (
            (self.actual - target_scaler.mean_[0]) / target_scaler.scale_[0]
        ).astype(np.float32)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, item):
        start = self.starts[item]
        end = start + self.length
        return (
            self.primary[start:end],
            self.context[start:end],
            self.target[end + self.horizon - 1],
        )

    @property
    def target_positions(self):
        return self.starts + self.length + self.horizon - 1


def fit_scalers(frames, starts_by_year, length=SEQ_LEN, horizon=HORIZON):
    """Match original window-weighted scaling without expanding all windows."""
    from sklearn.preprocessing import StandardScaler

    primary = StandardScaler()
    target = StandardScaler()
    for year, frame in frames.items():
        starts = starts_by_year[year]
        if not len(starts):
            continue
        delta = np.zeros(len(frame) + 1, dtype=np.int64)
        np.add.at(delta, starts, 1)
        np.add.at(delta, starts + length, -1)
        weights = np.cumsum(delta[:-1])
        used = weights > 0
        primary.partial_fit(
            frame[list(PRIMARY_FEATURES)].to_numpy(float)[used],
            sample_weight=weights[used],
        )
        positions = starts + length + horizon - 1
        target.partial_fit(frame[TARGET].to_numpy(float)[positions, None])
    if not hasattr(primary, "mean_"):
        raise ValueError("No healthy training windows")
    return primary, target
