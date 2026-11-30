"""Read labeled data and derive causal features without filling gaps."""

import numpy as np
import pandas as pd

from .config import (
    CONTEXTUAL_FEATURES,
    LABELS,
    PRIMARY_FEATURES,
    SITES,
    TARGET,
    YEARS,
)


def load_year(root, site, year):
    if site not in SITES or year not in YEARS:
        raise ValueError("Unsupported site/year")
    columns = [
        "TIMESTAMP",
        "Op_Mask",
        "InvOpStatus_Avg",
        TARGET,
        *LABELS,
        *PRIMARY_FEATURES[:-1],
    ]
    frame = pd.read_csv(root / f"{site}_{year}.csv", usecols=columns)
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("TIMESTAMP")))
    frame.index.name = "TIMESTAMP"
    validate_index(frame.index)
    if not (frame.index.year == year).all():
        raise ValueError("Wrong year in labeled data")
    return frame


def validate_index(index):
    if (
        not isinstance(index, pd.DatetimeIndex)
        or not len(index)
        or index.hasnans
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Expected nonempty, unique, ordered timestamps")
    if (index.second != 0).any() or (index.microsecond != 0).any():
        raise ValueError("Expected minute-aligned timestamps")


def add_features(frame):
    validate_index(frame.index)
    result = frame.copy()
    adjacent = frame.index.to_series().diff().eq(pd.Timedelta(minutes=1))
    result[PRIMARY_FEATURES[-1]] = frame[TARGET].shift(1).where(adjacent)
    doy = frame.index.dayofyear.to_numpy()
    hour = frame.index.hour.to_numpy() + frame.index.minute.to_numpy() / 60
    # Preserve the original notebook's 365-day contextual encoding.
    result[CONTEXTUAL_FEATURES[0]] = np.sin(2 * np.pi * doy / 365)
    result[CONTEXTUAL_FEATURES[1]] = np.cos(2 * np.pi * doy / 365)
    result[CONTEXTUAL_FEATURES[2]] = np.sin(2 * np.pi * hour / 24)
    result[CONTEXTUAL_FEATURES[3]] = np.cos(2 * np.pi * hour / 24)
    return result


def healthy_mask(frame):
    return (
        frame["Op_Mask"].eq(1)
        & frame["InvOpStatus_Avg"].between(1, 5)
        & frame[list(LABELS)].eq("NORMAL").all(axis=1)
    ).fillna(False)
