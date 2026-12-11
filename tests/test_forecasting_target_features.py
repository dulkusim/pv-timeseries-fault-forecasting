import numpy as np
import pandas as pd

from scripts.forecasting.classification_features import (
    CURRENTS,
    LABELS,
    PHYSICAL,
    RAW,
    build_features,
)
from scripts.forecasting.fault_events import (
    fault_state,
    future_evidence,
    observed_events,
    qualified_target,
)


def test_symmetric_coverage_and_boundary():
    idx = pd.date_range("2017-01-01", periods=6, freq="min")
    s = pd.Series([0, 1, np.nan, 0, 0, 0], index=idx)
    op = pd.Series(1, index=idx)
    e = future_evidence(s, op, 2)
    strict = qualified_target(e, s, op, 1)
    relaxed = qualified_target(e, s, op, 0.5)
    assert strict.iloc[:2].isna().all()
    assert relaxed.iloc[0] == 1 and relaxed.iloc[1] == 0
    assert relaxed.iloc[-2:].isna().all()


def test_gap_and_night():
    idx = pd.date_range("2017-01-01", periods=6, freq="min").delete(2)
    s = pd.Series([0, np.nan, 1, 0, 0], index=idx)
    op = pd.Series([1, 0, 1, 1, 1], index=idx)
    e = future_evidence(s, op, 3)
    assert pd.isna(qualified_target(e, s, op, 0.7).iloc[0])
    assert e.iloc[0]["missing"] == 1


def test_states_and_events():
    idx = pd.date_range("2017-01-01", periods=9, freq="min")
    s = pd.Series([0, 0, 0, 0, 1, 1, np.nan, 1, 0], index=idx)
    op = pd.Series(1, index=idx)
    state = fault_state(s, op)
    assert state.iloc[:6].tolist() == [0, 1, 1, 1, 2, 2]
    assert pd.isna(state.iloc[6]) and pd.isna(state.iloc[-1])
    assert observed_events(s, op)["confirmed_onset"].tolist() == [True, False]


def test_causal_features():
    idx = pd.date_range("2017-01-01", periods=12, freq="min").delete(6)
    r = pd.DataFrame(
        {
            "residual_kw": np.arange(len(idx), dtype=float),
            "prediction_available": True,
            "Op_Mask": 1,
        },
        index=idx,
    )
    for col in LABELS:
        r[col] = "NORMAL"
    labeled = r.copy()
    for col in (*RAW, *CURRENTS, *PHYSICAL):
        labeled[col] = 1.0
    f, sets = build_features(r, labeled)
    assert f.iloc[4]["residual_mean5"] == 2
    assert pd.isna(f.iloc[6]["residual_lag1"])
    assert pd.isna(f.iloc[6]["residual_mean5"])
    r.loc[idx[-1], "residual_kw"] = 999
    changed, _ = build_features(r, labeled)
    pd.testing.assert_frame_equal(f.iloc[:-1], changed.iloc[:-1])
    assert not set(LABELS) & set(sets["E2"])
