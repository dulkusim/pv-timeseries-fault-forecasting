"""Single source of truth for Stage 1 feature and split contracts."""

from dataclasses import dataclass
from math import isfinite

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


# Planned search space from docs/main.tex; not an executed tuning experiment.
CSLSTM_SEARCH_SPACE = {
    "hidden_size": (10, 15, 20, 25, 30),
    "seq_len": (5, 10, 15, 30, 60),
    "learning_rate_bounds": (1e-5, 1e-3),
    "dropout": (0.1, 0.2, 0.3),  # Planned, not implemented.
    "batch_size": (64, 128, 256),
    "epoch_bounds": (50, 150),
    "layers": (1, 2),  # Only one layer implemented.
    "polynomial_degree": (2, 3),  # Only degree two implemented.
    "optimizer": ("RMSprop", "Adam"),  # Only RMSprop implemented.
}


@dataclass(frozen=True)
class CSLSTMConfig:
    """Baseline settings; 30 epochs intentionally precede planned tuning."""

    site: str = "canopy"
    seed: int = 42
    seq_len: int = SEQ_LEN
    horizon: int = HORIZON
    hidden_size: int = 20
    batch_size: int = 128
    learning_rate: float = 1e-5
    max_epochs: int = 30
    patience: int = 5
    gradient_clip: float = 1.0
    min_delta: float = 1e-6
    device: str = "auto"

    def __post_init__(self):
        if self.site not in SITES or self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Unsupported site or device")
        for value in (
            self.seq_len,
            self.hidden_size,
            self.batch_size,
            self.max_epochs,
            self.patience,
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("Expected positive integer settings")
        if self.horizon != 1:
            raise ValueError("Only one-step forecasting is supported")
        if (
            not isinstance(self.seed, int)
            or isinstance(self.seed, bool)
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("Invalid seed")
        for value in (self.learning_rate, self.gradient_clip, self.min_delta):
            if not isfinite(value) or value <= 0:
                raise ValueError("Expected positive finite settings")
