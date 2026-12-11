import numpy as np
import pandas as pd
import pytest

from scripts.forecasting.multilabel import targets


def test_family_unknown_and_cooccurrence():
    frame = pd.DataFrame(
        {
            "label_power": ["UNDERPERFORMANCE", "MISSING_DATA", "NORMAL"],
            "label_string": ["STRING_IMBALANCE", "NORMAL", "NORMAL"],
            "label_inverter": ["NORMAL", "NOT_EVALUABLE", "NORMAL"],
        }
    )
    result = targets(frame)
    assert result.loc[0, "UNDERPERFORMANCE"] == 1
    assert result.loc[0, "STRING_IMBALANCE"] == 1
    assert np.isnan(result.loc[1, "UNDERPERFORMANCE"])
    assert result.loc[1, "STRING_IMBALANCE"] == 0
    assert result.loc[2].eq(0).all()


def test_unknown_label_rejected():
    frame = pd.DataFrame(
        {
            "label_power": ["TYPO"],
            "label_string": ["NORMAL"],
            "label_inverter": ["NORMAL"],
        }
    )
    with pytest.raises(ValueError):
        targets(frame)


def test_threshold():
    pytest.importorskip("sklearn")
    from scripts.forecasting.multilabel import select_threshold

    assert select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 0.3
    assert select_threshold([0, 0], [0.1, 0.2]) is None
