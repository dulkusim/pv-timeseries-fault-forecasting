import pytest

from scripts.forecasting.config import CSLSTMConfig


def test_baseline():
    config = CSLSTMConfig()
    assert (config.seq_len, config.horizon, config.hidden_size) == (60, 1, 20)
    assert config.max_epochs == 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"site": "roof"},
        {"device": "gpu"},
        {"seq_len": 0},
        {"horizon": 2},
        {"batch_size": True},
        {"learning_rate": float("nan")},
        {"seed": -1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        CSLSTMConfig(**kwargs)
