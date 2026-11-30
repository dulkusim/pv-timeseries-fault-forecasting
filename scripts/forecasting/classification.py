"""Residual-only fault detection with explicit unknown labels and coverage."""

import numpy as np
import pandas as pd

from .config import LABELS
from .data import validate_index

FAULTS = {
    "label_power": {
        "CRITICAL_UNDERPERFORMANCE",
        "SEVERE_UNDERPERFORMANCE",
        "UNDERPERFORMANCE",
        "SUSPICIOUSLY_HIGH",
        "NEGATIVE_AC_POWER",
    },
    "label_string": {"OPEN_CIRCUIT_STRING", "STRING_IMBALANCE"},
    "label_inverter": {"INVERTER_SHUTDOWN", "INVERTER_EFFICIENCY_FAULT"},
}
UNKNOWN = {"NOT_EVALUABLE", "MISSING_DATA", "INSUFFICIENT_DATA"}
FEATURES = ("residual_kw",)


def load_residuals(path, year):
    frame = pd.read_csv(path)
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("TIMESTAMP")))
    frame.index.name = "TIMESTAMP"
    validate_index(frame.index)
    if not (frame.index.year == year).all():
        raise ValueError("Wrong residual year")
    available = frame["prediction_available"]
    if not pd.api.types.is_bool_dtype(available) or available.isna().any():
        raise ValueError("Invalid availability flag")
    finite = np.isfinite(frame[["actual_kw", "predicted_kw", "residual_kw"]]).all(
        axis=1
    )
    if not available.eq(finite).all():
        raise ValueError("Inconsistent prediction availability")
    if not np.allclose(
        frame.loc[available, "residual_kw"],
        frame.loc[available, "actual_kw"] - frame.loc[available, "predicted_kw"],
        atol=1e-5,
    ):
        raise ValueError("Residual mismatch")
    return frame


def binary_target(frame):
    fault = pd.DataFrame(index=frame.index)
    for col in LABELS:
        values = frame[col]
        unexpected = set(values.dropna().unique()) - FAULTS[col] - UNKNOWN - {"NORMAL"}
        if unexpected:
            raise ValueError(f"Unrecognized {col} labels: {unexpected}")
        fault[col] = values.isin(FAULTS[col])
    return pd.Series(
        np.select(
            [
                fault.any(axis=1),
                frame[list(LABELS)].eq("NORMAL").fillna(False).all(axis=1),
            ],
            [1.0, 0.0],
            default=np.nan,
        ),
        index=frame.index,
        name="target",
    )


def prepare(frame):
    target = binary_target(frame)
    eligible = frame["Op_Mask"].eq(1) & frame["prediction_available"].eq(True)
    eligible &= np.isfinite(frame[list(FEATURES)]).all(axis=1)
    selected = eligible & target.notna()
    report = {
        "rows": len(frame),
        "known_operating": int((frame["Op_Mask"].eq(1) & target.notna()).sum()),
        "known_faults": int((frame["Op_Mask"].eq(1) & target.eq(1)).sum()),
        "selected": int(selected.sum()),
        "selected_faults": int((selected & target.eq(1)).sum()),
        "selected_normal": int((selected & target.eq(0)).sum()),
    }
    return frame.loc[selected, list(FEATURES)], target.loc[selected].astype(int), report


def evaluate(y, probability, threshold=0.5):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    if y.nunique() != 2:
        raise ValueError("Evaluation requires both classes")
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "threshold": threshold,
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
