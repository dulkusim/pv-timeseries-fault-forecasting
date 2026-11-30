"""Fixed site-specific training references; no validation/test fitting."""

import pandas as pd

from .io import load_site_year
from .labeling import run_labeling
from .qa import check_sentinels, check_year_coverage, replace_sentinels
from .strings import fit_string_baselines

TRAIN_YEARS = (2015, 2016)


def validate_input(df, year):
    coverage = check_year_coverage(df, year)
    if (
        coverage["duplicate_timestamps"]
        or coverage["off_grid_count"]
        or not df.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid timestamp grid; inspect coverage")
    replaced = replace_sentinels(df)
    coverage["sentinel_replacements"] = replaced
    coverage["sentinel_replacements_total"] = sum(replaced.values())
    if replaced:
        print(
            f"Converted {sum(replaced.values()):,} sentinel values to NaN "
            f"across {len(replaced)} columns."
        )
    check_sentinels(df)
    return coverage


def fit_training_baselines(site):
    blocks = []
    columns = ["Op_Mask", "POA_fused", "InvOpStatus_Avg"] + [
        f"Inorm_string_{i}" for i in range(1, site.n_strings + 1)
    ]
    for year in TRAIN_YEARS:
        raw = load_site_year(site, year)
        validate_input(raw, year)
        prepared = run_labeling(
            raw,
            site,
            stages=(
                "secondary",
                "redundant",
                "rtd",
                "missing",
                "bounds",
                "operating",
                "poa",
                "normalized",
            ),
        )
        blocks.append(prepared[columns].copy())
        del raw, prepared
    return fit_string_baselines(pd.concat(blocks), site)
