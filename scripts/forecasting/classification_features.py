"""Explicit feature allowlists; no labels or fault flags enter model inputs."""

import numpy as np
import pandas as pd

RAW = (
    "POA_fused",
    "AmbTemp_C_Avg",
    "module_temp",
    "InvPAC_kW_Avg",
    "InvPDC_kW_Avg",
    "InvVDCin_Avg",
    "InvIDCin_Avg",
    "InvOpStatus_Avg",
)
CURRENTS = tuple(f"ShuntCurrent_A_Avg_{i}" for i in range(1, 8))
PHYSICAL = ("PR_roll_15min_weighted", "inv_efficiency_roll5", "I_rel_dev_max_roll5")
LABELS = ("label_power", "label_string", "label_inverter")


def build_features(residuals, labeled):
    """Return feature frame and explicit E0/E1/E2 allowlists, retaining all rows."""
    idx = residuals.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or idx.has_duplicates
        or not idx.is_monotonic_increasing
        or not idx.equals(idx.floor("min"))
        or not idx.equals(labeled.index)
    ):
        raise ValueError("Timestamp alignment mismatch")
    for col in (*LABELS, "Op_Mask"):
        if not residuals[col].equals(labeled[col]):
            raise ValueError(f"Label/operation mismatch: {col}")
    r = residuals["residual_kw"].where(residuals["prediction_available"].eq(True))
    op = residuals["Op_Mask"].eq(1)
    r = r.where(op).replace([np.inf, -np.inf], np.nan)
    # Break at gaps, non-operating minutes and unavailable residuals.
    valid = r.notna()
    boundary = idx.to_series().diff().ne(pd.Timedelta(minutes=1))
    segment = (boundary | ~valid | ~valid.shift(1, fill_value=False)).cumsum()
    group = r.groupby(segment)
    f = pd.DataFrame({"residual_kw": r, "abs_residual": r.abs()}, index=idx)
    f["residual_delta1"] = group.diff()
    for lag in (1, 5, 15):
        f[f"residual_lag{lag}"] = group.shift(lag)
    for w in (5, 15, 60):
        roll = group.rolling(w, min_periods=w)
        for name in ("mean", "std", "min", "max"):
            f[f"residual_{name}{w}"] = getattr(roll, name)().droplevel(0)
        f[f"residual_rmse{w}"] = np.sqrt(
            r.pow(2).groupby(segment).rolling(w, min_periods=w).mean().droplevel(0)
        )
    for col in RAW:
        f[col] = pd.to_numeric(labeled[col], errors="raise")
    currents = labeled[list(CURRENTS)].astype(float)
    f["current_mean"] = currents.mean(axis=1, skipna=False)
    f["current_std"] = currents.std(axis=1, skipna=False)
    f["current_min"] = currents.min(axis=1, skipna=False)
    f["current_max"] = currents.max(axis=1, skipna=False)
    hour = idx.hour + idx.minute / 60
    for name, angle in [
        ("hour", 2 * np.pi * hour / 24),
        ("doy", 2 * np.pi * (idx.dayofyear - 1) / 365.25),
    ]:
        f[f"sin_{name}"] = np.sin(angle)
        f[f"cos_{name}"] = np.cos(angle)
    e1 = tuple(f.columns)
    for col in PHYSICAL:
        f[col] = pd.to_numeric(labeled[col], errors="raise")
    f = f.replace([np.inf, -np.inf], np.nan).astype("float32")
    f.loc[~op, :] = np.nan
    return f, {"E0": ("residual_kw",), "E1": e1, "E2": tuple(f.columns)}
