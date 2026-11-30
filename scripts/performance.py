import numpy as np
import pandas as pd

from .temporal import minute_rolling

from .config import (
    PR_CRITICAL,
    PR_SEVERE,
    PR_SUSPICIOUS_HIGH,
    PR_UNDERPERFORMANCE,
    SiteConfig,
)


def expected_power(
    df: pd.DataFrame,
    site: SiteConfig,
) -> pd.DataFrame:
    """Calculate temperature-corrected expected DC/AC power."""

    expected_dc = (
        site.p_rated_dc_kw
        * (df["POA_fused"] / 1000.0)
        * (1 + site.gamma * (df["module_temp"] - site.t_stc))
    )

    expected_ac = expected_dc.clip(upper=site.p_ac_max_kw)

    return pd.DataFrame(
        {
            "P_expected_DC_kW": expected_dc,
            "P_expected_AC_kW": expected_ac,
        },
        index=df.index,
    )


def performance_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate PR, rolling PR, volatility and deficit."""

    actual = df["InvPAC_kW_Avg"]
    expected = df["P_expected_AC_kW"]

    pr = actual / expected.replace(0, np.nan)

    evaluable = df["PR_evaluable"] == 1

    valid = (
        evaluable
        & actual.notna()
        & expected.notna()
        & expected.gt(0)
    )

    actual_masked = actual.where(valid)
    expected_masked = expected.where(valid)

    features = {
        "PR": pr,
    }

    for window, min_periods in (
        (5, 3),
        (15, 8),
        (60, 30),
    ):
        numerator = minute_rolling(actual_masked, 
            window=window,
            min_periods=min_periods,
        ).sum()

        denominator = minute_rolling(expected_masked, 
            window=window,
            min_periods=min_periods,
        ).sum()

        features[f"PR_roll_{window}min_weighted"] = numerator / denominator

    features["PR_roll_std_15min"] = minute_rolling(pr, 
        window=15,
        min_periods=8,
    ).std()

    features["power_deficit_kW"] = expected - actual

    return pd.DataFrame(features, index=df.index)


def label_power(
    df: pd.DataFrame,
    missing_label: str = "MISSING_DATA",
) -> pd.Series:
    """Assign power-performance labels without mutating df."""

    pr = df["PR_roll_15min_weighted"]
    evaluable = df["PR_evaluable"] == 1

    conditions = [
        df["PR_evaluable"] == 0,
        evaluable & (df["InvPAC_kW_Avg"] < 0),
        (
            df["P_expected_AC_kW"].isna()
            | df["P_expected_AC_kW"].le(0)
            | df["InvPAC_kW_Avg"].isna()
            | (evaluable & pr.isna())
        ),
        evaluable & (pr < PR_CRITICAL),
        evaluable & (pr >= PR_CRITICAL) & (pr < PR_SEVERE),
        evaluable & (pr >= PR_SEVERE) & (pr < PR_UNDERPERFORMANCE),
        evaluable & (pr > PR_SUSPICIOUS_HIGH),
    ]

    choices = [
        "NOT_EVALUABLE",
        "NEGATIVE_AC_POWER",
        missing_label,
        "CRITICAL_UNDERPERFORMANCE",
        "SEVERE_UNDERPERFORMANCE",
        "UNDERPERFORMANCE",
        "SUSPICIOUSLY_HIGH",
    ]

    return pd.Series(
        np.select(conditions, choices, default="NORMAL"),
        index=df.index,
        name="label_power",
    )
