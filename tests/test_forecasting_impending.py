import numpy as np
import pandas as pd

from scripts.forecasting.impending import future_target


def test_future_excludes_current_and_censors_end():
    idx = pd.date_range("2017-01-01", periods=5, freq="min")
    s = pd.Series([1, 0, 0, 1, 0], index=idx)
    op = pd.Series(1, index=idx)
    y, valid = future_target(s, op, 2)
    np.testing.assert_equal(y.to_numpy(), [0, 1, 1, np.nan, np.nan])
    assert valid.sum() == 3
    onset, _ = future_target(s, op, 2, "onset")
    assert np.isnan(onset.iloc[0])
    assert onset.iloc[1] == 1


def test_gap_and_night():
    idx = pd.date_range("2017-01-01", periods=6, freq="min").delete(2)
    s = pd.Series([0, np.nan, 0, 1, 0], index=idx)
    op = pd.Series([1, 0, 1, 1, 1], index=idx)
    y, _ = future_target(s, op, 3)
    assert np.isnan(y.iloc[0])
    assert y.iloc[1] == 1
    assert np.isnan(y.iloc[-1])


def test_night_not_negative_without_observation():
    idx = pd.date_range("2017-01-01", periods=4, freq="min")
    s = pd.Series([0, np.nan, np.nan, 0], index=idx)
    op = pd.Series([1, 0, 0, 1], index=idx)
    y, _ = future_target(s, op, 2)
    assert np.isnan(y.iloc[0])
    assert y.iloc[1] == 0
