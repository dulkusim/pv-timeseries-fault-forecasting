import numpy as np
import pandas as pd
import pytest

from scripts.forecasting.config import LABELS, PRIMARY_FEATURES, TARGET
from scripts.forecasting.data import add_features
from scripts.forecasting.windows import WindowDataset, fit_scalers, window_starts


def frame(n=70):
    index = pd.date_range("2015-01-01", periods=n, freq="min")
    data = pd.DataFrame(1.0, index=index, columns=list(PRIMARY_FEATURES[:-1]))
    data[TARGET] = np.arange(n, dtype=float)
    data["Op_Mask"] = 1
    data["InvOpStatus_Avg"] = 1
    for label in LABELS:
        data[label] = "NORMAL"
    return data


def test_exact_alignment():
    data = add_features(frame(62))
    assert window_starts(data).tolist() == [1]
    assert data.iloc[1][PRIMARY_FEATURES[-1]] == 0
    assert data.iloc[61][TARGET] == 61
    assert np.isnan(data.iloc[0][PRIMARY_FEATURES[-1]])


def test_gap_and_fault():
    raw = frame(130)
    raw = raw.drop(raw.index[65])
    data = add_features(raw)
    assert window_starts(data).tolist() == [1, 2, 3, 4, 66, 67, 68]
    raw.loc[raw.index[61], LABELS[0]] = "MISSING_DATA"
    data = add_features(raw)
    assert window_starts(data).tolist() == [66, 67, 68]
    assert 1 in window_starts(data, healthy=False)


def test_weighted_scaling_and_lazy_alignment():
    sklearn = pytest.importorskip("sklearn.preprocessing")
    data = add_features(frame())
    starts = window_starts(data)
    primary, target = fit_scalers({2015: data}, {2015: starts})
    values = data[list(PRIMARY_FEATURES)].to_numpy()
    dense = np.concatenate([values[s : s + 60] for s in starts])
    expected = sklearn.StandardScaler().fit(dense)
    np.testing.assert_allclose(primary.mean_, expected.mean_)
    np.testing.assert_allclose(primary.scale_, expected.scale_)
    dataset = WindowDataset(data, starts, primary, target)
    xp, xc, y = dataset[0]
    assert xp.shape == (60, 8)
    assert xc.shape == (60, 4)
    assert target.inverse_transform([[y]])[0, 0] == pytest.approx(61)
