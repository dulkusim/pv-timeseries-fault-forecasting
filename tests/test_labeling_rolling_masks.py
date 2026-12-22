"""Regression cases for evaluation masks, gaps and missing measurement precedence."""

import numpy as np
import pandas as pd

from scripts.config import CANOPY, GROUND
from scripts.inverter import FAULT_FLAG_COLUMNS, inverter_features, label_inverter
from scripts.strings import (
    apply_string_baselines,
    label_string,
    string_imbalance_metric,
)
from scripts.temporal import minute_rolling


def test_mask_resets_history_and_timestamp_gaps():
    idx = pd.DatetimeIndex(
        [
            "2016-01-01 10:00",
            "2016-01-01 10:01",
            "2016-01-01 10:02",
            "2016-01-01 10:03",
            "2016-01-01 10:04",
            "2016-01-01 10:05",
            "2016-01-01 10:07",
            "2016-01-01 10:08",
        ]
    )
    values = pd.Series([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=idx)
    allowed = pd.Series([False, False, False, True, True, True, True, True], index=idx)
    result = minute_rolling(values, 5, 3, eligible=allowed).mean()
    assert result.iloc[:5].isna().all()
    assert result.iloc[5] == 0
    assert result.iloc[6:].isna().all()


def circuit_frame():
    idx = pd.date_range("2016-06-01 10:00", periods=9, freq="min")
    f = pd.DataFrame(
        {
            "Op_Mask": [1] * 9,
            "POA_fused": [100, 100, 100, 800, 800, 800, 800, 800, 800],
            "InvOpStatus_Avg": [1] * 9,
        },
        index=idx,
    )
    for i in range(1, 8):
        f[f"ShuntCurrent_A_Avg_{i}"] = [20, 20, 20, 80, 80, 80, 80, 80, 80]
    f.loc[idx[6] :, "ShuntCurrent_A_Avg_2"] = 40
    currents = f.filter(like="ShuntCurrent")
    f["I_string_mean"] = currents.mean(axis=1)
    f["I_string_min"] = currents.min(axis=1)
    return f


def test_string_non_evaluable_history_is_not_a_fault():
    raw = circuit_frame()
    f = raw.join(apply_string_baselines(raw, dict.fromkeys(range(1, 8), 0.1)))
    for site in (CANOPY, GROUND):
        labels = label_string(f, site.core_strings)
        assert labels.iloc[:6].tolist() == [
            "NOT_EVALUABLE",
            "NOT_EVALUABLE",
            "NOT_EVALUABLE",
            "INSUFFICIENT_DATA",
            "INSUFFICIENT_DATA",
            "NORMAL",
        ]
        assert labels.iloc[-1] == "STRING_IMBALANCE"
    assert f["I_rel_dev_max_roll5"].iloc[:5].isna().all()
    assert string_imbalance_metric(f, CANOPY.core_strings).iloc[5] == 0


def test_missing_circuit_cannot_be_called_open_or_imbalanced():
    raw = circuit_frame()
    raw.iloc[5, raw.columns.get_loc("ShuntCurrent_A_Avg_1")] = np.nan
    raw.iloc[5, raw.columns.get_loc("I_string_min")] = 0.0
    f = raw.join(apply_string_baselines(raw, dict.fromkeys(range(1, 8), 0.1)))
    assert label_string(f, CANOPY.core_strings).iloc[5] == "MISSING_DATA"
    assert string_imbalance_metric(f, CANOPY.core_strings).iloc[6:8].isna().all()


def test_canopy_core_selection_preserved():
    raw = circuit_frame()
    raw.loc[raw.index[3] :, "ShuntCurrent_A_Avg_2"] = 80
    raw.loc[raw.index[3] :, "ShuntCurrent_A_Avg_1"] = 40
    f = raw.join(apply_string_baselines(raw, dict.fromkeys(range(1, 8), 0.1)))
    assert label_string(f, CANOPY.core_strings).iloc[5] == "NORMAL"
    assert label_string(f, GROUND.core_strings).iloc[5] == "STRING_IMBALANCE"


def test_inverter_low_load_and_invalid_efficiency_reset_history():
    idx = pd.date_range("2016-06-01 10:00", periods=12, freq="min")
    f = pd.DataFrame(0.0, columns=list(FAULT_FLAG_COLUMNS), index=idx)
    f = f.assign(
        Op_Mask=1,
        POA_fused=800,
        InvOpStatus_Avg=1,
        InvPDC_kW_Avg=[20, 20, 20] + [100] * 9,
        InvPAC_kW_Avg=[10, 10, 10, 96, 96, 96, 110, 96, 70, 70, 70, 0],
        P_string_total=100,
    )
    f = f.join(inverter_features(f, CANOPY))
    labels = label_inverter(f)
    assert labels.iloc[:6].tolist() == [
        "NOT_EVALUABLE",
        "NOT_EVALUABLE",
        "NOT_EVALUABLE",
        "INSUFFICIENT_DATA",
        "INSUFFICIENT_DATA",
        "NORMAL",
    ]
    assert f["inv_efficiency_roll5"].iloc[5] == 0.96
    assert f["inv_efficiency_out_of_bounds"].iloc[6] == 1
    assert f["inv_efficiency"].iloc[6] == 1.1
    assert labels.iloc[6] == "MISSING_DATA"
    assert labels.iloc[7:9].eq("INSUFFICIENT_DATA").all()
    assert labels.iloc[10] == "INVERTER_EFFICIENCY_FAULT"
    assert labels.iloc[11] == "INVERTER_SHUTDOWN"


def test_regression_counts_and_event_gaps():
    from scripts.labeling_regression import LABELS, compare_label_versions

    index = pd.DatetimeIndex(
        [
            "2016-01-01 10:00",
            "2016-01-01 10:01",
            "2016-01-01 10:03",
        ]
    )
    old = pd.DataFrame({col: ["NORMAL"] * 3 for col in LABELS}, index=index)
    old["Op_Mask"] = 1
    new = old.copy()
    new.loc[index[1], "label_string"] = "INSUFFICIENT_DATA"
    summary, changes, events = compare_label_versions(old, new, "canopy", 2016)
    assert summary["changed"].tolist() == [0, 1, 0]
    assert changes.query("family == 'label_string'")["count"].sum() == 3
    assert (
        events.query(
            "family == 'label_power' and version == 'v2' and label == 'NORMAL'"
        )["events"].item()
        == 2
    )
