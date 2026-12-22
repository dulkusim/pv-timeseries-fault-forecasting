from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SiteConfig
from .temporal import minute_rolling

FAULT_FLAG_COLUMNS = (
    "InvMainFault_Max",
    "InvDriveFault_Max",
    "InvVoltageFault_Max",
    "InvGridFault_Max",
    "InvTempFault_Max",
    "InvSystemFault_Max",
)


@dataclass(frozen=True)
class InverterPolicy:
    shutdown_column: str
    shutdown_threshold: float
    invalid_status_above_five: bool
    efficiency_min_dc_kw: float
    fault_flags_nonzero: bool


ORIGINAL_INVERTER_POLICY = InverterPolicy(
    shutdown_column="InvPAC_kW_Avg",
    shutdown_threshold=0.05,
    invalid_status_above_five=False,
    efficiency_min_dc_kw=1.0,
    fault_flags_nonzero=False,
)

REVISED_INVERTER_POLICY = InverterPolicy(
    shutdown_column="InvPDC_kW_Avg",
    shutdown_threshold=1.0,
    invalid_status_above_five=True,
    efficiency_min_dc_kw=5.0,
    fault_flags_nonzero=True,
)


def efficiency_operating_mask(df, shutdown, dc_loading_ratio, policy):
    """Shared eligibility for both the efficiency feature and its label."""
    status = df["InvOpStatus_Avg"]
    return (
        df["Op_Mask"].eq(1)
        & df["POA_fused"].ge(100)
        & status.gt(0)
        & status.le(5)
        & ~shutdown
        & np.isfinite(df["InvPAC_kW_Avg"])
        & np.isfinite(df["InvPDC_kW_Avg"])
        & df["InvPDC_kW_Avg"].gt(policy.efficiency_min_dc_kw)
        & dc_loading_ratio.gt(0.20)
    )


def inverter_features(
    df: pd.DataFrame,
    site: SiteConfig,
    policy: InverterPolicy = REVISED_INVERTER_POLICY,
) -> pd.DataFrame:
    """Compute inverter diagnostics without mutating df."""

    pac = df["InvPAC_kW_Avg"]
    pdc = df["InvPDC_kW_Avg"]

    efficiency = pac / pdc.replace(0, np.nan)
    efficiency_clipped = efficiency.clip(lower=0, upper=1)

    discrepancy = df["P_string_total"] - pdc

    flags = df.loc[:, FAULT_FLAG_COLUMNS]

    if policy.fault_flags_nonzero:
        # NaN must not be interpreted as a fault code.
        active_flags = flags.notna() & flags.ne(0)
    else:
        active_flags = flags.gt(0)

    evaluable = df["Op_Mask"].eq(1) & df["POA_fused"].ge(100)

    status = df["InvOpStatus_Avg"]

    shutdown_power = evaluable & df[policy.shutdown_column].lt(
        policy.shutdown_threshold
    )
    # Detect loss of AC output despite substantial available DC input.
    conversion_shutdown = evaluable & pdc.gt(policy.efficiency_min_dc_kw) & pac.lt(0.05)
    shutdown_power = shutdown_power | conversion_shutdown

    invalid_status = status.le(0)

    if policy.invalid_status_above_five:
        invalid_status = invalid_status | status.gt(5)

    shutdown_status = evaluable & invalid_status

    dc_loading = pdc / site.p_rated_dc_kw
    efficiency_evaluable = efficiency_operating_mask(
        df, shutdown_power | shutdown_status, dc_loading, policy
    )
    # Retain raw efficiency for diagnosis; never clip it into a healthy value.
    physical = np.isfinite(efficiency) & efficiency.between(0, 1)
    valid_efficiency = efficiency_evaluable & physical

    return pd.DataFrame(
        {
            "inv_efficiency": efficiency,
            "inv_efficiency_clipped": efficiency_clipped,
            "inv_efficiency_out_of_bounds": (
                np.isfinite(efficiency) & ~physical
            ).astype(int),
            "DC_power_discrepancy": discrepancy,
            "DC_power_discrepancy_pct": (discrepancy / pdc.replace(0, np.nan) * 100),
            "inv_loading_ratio": pac / site.p_ac_max_kw,
            "inv_dc_loading_ratio": dc_loading,
            "inv_any_fault_reported": (active_flags.any(axis=1).astype(int)),
            "inv_fault_count": (active_flags.sum(axis=1).astype(int)),
            "inv_efficiency_roll5": (
                minute_rolling(
                    efficiency, window=5, min_periods=3, eligible=valid_efficiency
                ).mean()
            ),
            "inv_shutdown_power_flag": (shutdown_power.astype(int)),
            "inv_shutdown_status_flag": (shutdown_status.astype(int)),
        },
        index=df.index,
    )


def label_inverter(
    df: pd.DataFrame,
    policy: InverterPolicy = REVISED_INVERTER_POLICY,
) -> pd.Series:
    """Return inverter fault labels without modifying df."""

    evaluable = df["Op_Mask"].eq(1) & df["POA_fused"].ge(100)

    status = df["InvOpStatus_Avg"]

    shutdown = df["inv_shutdown_power_flag"].eq(1) | df["inv_shutdown_status_flag"].eq(
        1
    )

    efficiency_evaluable = efficiency_operating_mask(
        df, shutdown, df["inv_dc_loading_ratio"], policy
    )
    invalid_efficiency = efficiency_evaluable & (
        ~np.isfinite(df["inv_efficiency"]) | ~df["inv_efficiency"].between(0, 1)
    )
    efficiency_fault = efficiency_evaluable & df["inv_efficiency_roll5"].lt(0.85)

    conditions = [
        ~evaluable,
        (~np.isfinite(df["InvPAC_kW_Avg"]) | ~np.isfinite(df["InvPDC_kW_Avg"])),
        shutdown,
        status.isna(),
        invalid_efficiency,
        efficiency_fault,
        ~efficiency_evaluable,
        df["inv_efficiency_roll5"].isna(),
    ]

    choices = [
        "NOT_EVALUABLE",
        "MISSING_DATA",
        "INVERTER_SHUTDOWN",
        "MISSING_DATA",
        "MISSING_DATA",
        "INVERTER_EFFICIENCY_FAULT",
        "NOT_EVALUABLE",
        "INSUFFICIENT_DATA",
    ]

    return pd.Series(
        np.select(
            conditions,
            choices,
            default="NORMAL",
        ),
        index=df.index,
        name="label_inverter",
    )
