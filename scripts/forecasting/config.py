"""Single source of truth for Stage 1 feature and split contracts."""

# Only historical measurements are supplied to the model. The current target
# and its future values must never enter the input window.
PRIMARY_FEATURES = (
    "POA_fused",
    "AmbTemp_C_Avg",
    "module_temp",
    "InvVDCin_Avg",
    "InvIDCin_Avg",
    "InvPDC_kW_Avg",
    "I_string_mean",
    "InvPAC_kW_Avg_lag1",
)
CONTEXTUAL_FEATURES = ("sin_doy", "cos_doy", "sin_hour", "cos_hour")
TARGET = "InvPAC_kW_Avg"
LABELS = ("label_power", "label_string", "label_inverter")
# Allowlist above is authoritative: labels, fault flags, PR, expected power,
# string deviations and inverter efficiency are excluded because they encode
# fault rules or target-derived information. Historical electrical measurements
# remain intentional inputs; this is one-minute forecasting, not fault isolation.
EXCLUDED_PREFIXES = ("label_", "has_", "fault_", "PR", "P_expected", "inv_")
TRAIN_YEARS = (2015, 2016)
VALIDATION_YEAR = 2017
TEST_YEAR = 2018
YEARS = (*TRAIN_YEARS, VALIDATION_YEAR, TEST_YEAR)
SITES = ("canopy", "ground")
SEQ_LEN = 60
HORIZON = 1
