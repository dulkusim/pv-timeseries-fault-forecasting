import numpy as np
import pandas as pd
import pytest

from scripts.forecasting.classification import binary_target, load_residuals, prepare


def test_targets_and_coverage(tmp_path):
    frame = pd.DataFrame(
        {
            "TIMESTAMP": pd.date_range("2017-01-01", periods=4, freq="min"),
            "label_power": ["NORMAL", "NORMAL", "MISSING_DATA", "NORMAL"],
            "label_string": ["NORMAL", "NORMAL", "NORMAL", "NORMAL"],
            "label_inverter": [
                "NORMAL",
                "INVERTER_EFFICIENCY_FAULT",
                "NORMAL",
                "INVERTER_SHUTDOWN",
            ],
            "Op_Mask": [1, 1, 1, 1],
            "actual_kw": [10.0, 8.0, 9.0, 0.0],
            "predicted_kw": [10.0, 10.0, 10.0, np.nan],
            "residual_kw": [0.0, -2.0, -1.0, np.nan],
            "prediction_available": [True, True, True, False],
        }
    )
    path = tmp_path / "residuals.csv"
    frame.to_csv(path, index=False)
    loaded = load_residuals(path, 2017)
    x, y, report = prepare(loaded)
    assert y.tolist() == [0, 1]
    assert x["residual_kw"].tolist() == [0.0, -2.0]
    assert report["known_faults"] == 2
    assert report["selected_faults"] == 1
    loaded.loc[loaded.index[0], "label_power"] = "TYPO"
    with pytest.raises(ValueError, match="Unrecognized"):
        binary_target(loaded)
