"""Mechanics tests requiring numpy and pandas (model libraries are lazy imports)."""

import numpy as np
import pandas as pd

from scripts.forecasting.stage3_degradation import (
    ACTUAL,
    EXPECTED,
    aggregate_year,
    fill_single_internal_gap,
    monthly_pr,
)
from scripts.forecasting.stage3_fault_forecasting import choose_heads, window_anchors
from scripts.forecasting.stage3_hmm import causal_filter, segment_lengths


def test_causal_prefix_invariance_and_gap_reset():
    x = np.array([[0.0], [1.0], [2.0], [-4.0], [5.0]])
    start = np.array([0.6, 0.3, 0.1])
    trans = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.1, 0.8]])
    means = np.array([[0.0], [1.0], [2.0]])
    var = np.ones_like(means)
    all_scores = causal_filter(x, [3, 2], start, trans, means, var)
    prefix = causal_filter(x[:2], [2], start, trans, means, var)
    after_gap = causal_filter(x[3:], [2], start, trans, means, var)
    np.testing.assert_allclose(prefix, all_scores[:2])
    np.testing.assert_allclose(after_gap, all_scores[3:])
    np.testing.assert_allclose(all_scores.sum(axis=1), 1.0)


def test_minute_windows_do_not_bridge_gaps():
    a = pd.date_range("2016-01-01", periods=5, freq="min", tz="Etc/GMT+5")
    b = pd.date_range("2016-01-02", periods=4, freq="min", tz="Etc/GMT+5")
    lengths = segment_lengths(a.append(b))
    np.testing.assert_array_equal(lengths, [5, 4])
    np.testing.assert_array_equal(window_anchors(lengths, 3), [2, 3, 4, 7, 8])
    np.testing.assert_array_equal(window_anchors(lengths, 3, 2), [2, 4, 7])


def test_head_selection_uses_no_test_year_and_excludes_degenerate_target():
    a = "occurrence_60_ANY_FAULT_target"
    b = "occurrence_1440_ANY_FAULT_target"
    c = "occurrence_1440_STRING_IMBALANCE_target"
    development = pd.DataFrame(
        {
            a: [0, 1] * 60,
            b: [1] * 120,
            c: [1, 0] * 60,
        }
    )
    frames = {2016: development, 2017: development}
    anchors = {2016: np.arange(120), 2017: np.arange(120)}
    selected, support = choose_heads(frames, [a, b, c], anchors)
    assert selected == [a, c]
    status = support.loc[support["head"].eq(b.removesuffix("_target")), "status"].item()
    assert status == "insufficient_training_classes"


def test_weighted_pr_excludes_invalid_minutes():
    idx = pd.date_range("2015-01-01 10:00", periods=4, freq="min", tz="Etc/GMT+5")
    frame = pd.DataFrame(
        {
            "Op_Mask": [1, 1, 1, 0],
            "PR_evaluable": [1, 1, 1, 0],
            ACTUAL: [1.0, 20.0, np.nan, 1000.0],
            EXPECTED: [2.0, 20.0, 5.0, 1000.0],
        },
        index=idx,
    )
    daily, mask = aggregate_year(frame, 2015, min_minutes=2, coverage=0.6)
    assert mask.sum() == 2
    assert daily.loc["2015-01-01", "accepted"]
    np.testing.assert_allclose(daily.loc["2015-01-01", "pr"], 21 / 22)
    result = monthly_pr(daily, min_days=1)
    np.testing.assert_allclose(result.loc["2015-01-01", "pr"], 21 / 22)
    assert pd.isna(result.loc["2015-02-01", "pr"])


def test_stl_interpolation_only_isolated_missing_month():
    idx = pd.date_range("2015-01-01", periods=4, freq="MS")
    pr = pd.Series([0.8, np.nan, 0.6, 0.7], index=idx)
    filled, flag = fill_single_internal_gap(pr)
    np.testing.assert_allclose(filled.to_numpy(), [0.8, 0.7, 0.6, 0.7])
    assert flag.sum() == 1
    try:
        fill_single_internal_gap(pd.Series([0.8, np.nan, np.nan, 0.7], index=idx))
    except ValueError:
        pass
    else:
        raise AssertionError("Long gap was filled")
