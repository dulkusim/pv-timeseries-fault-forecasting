"""Review label transitions across two dataset versions on identical timestamps."""

import hashlib
from pathlib import Path

import pandas as pd

LABELS = ("label_power", "label_string", "label_inverter")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_labels(path):
    return pd.read_csv(
        path,
        usecols=["TIMESTAMP", "Op_Mask", *LABELS],
        index_col="TIMESTAMP",
        parse_dates=True,
    )


def label_runs(series):
    """Contiguous minute runs; a timestamp gap never joins two events."""
    starts = series.ne(series.shift()) | series.index.to_series().diff().ne(
        pd.Timedelta(minutes=1)
    )
    groups = starts.cumsum()
    runs = pd.DataFrame({"label": series, "group": groups}).groupby("group")
    durations = runs.size()
    names = runs["label"].first()
    stats = pd.DataFrame({"label": names, "minutes": durations})
    return stats.groupby("label").minutes.agg(
        events="count",
        total_minutes="sum",
        median_minutes="median",
        max_minutes="max",
    )


def compare_label_versions(old, new, site, year):
    """Return counts, migrations and run statistics, rejecting silent misalignment."""
    if not old.index.equals(new.index):
        raise ValueError(f"{site} {year}: v2/v3 timestamp mismatch")
    if (
        not isinstance(new.index, pd.DatetimeIndex)
        or not new.index.is_unique
        or not new.index.is_monotonic_increasing
        or not (new.index.year == year).all()
    ):
        raise ValueError("Invalid site/year index")
    if not old.Op_Mask.equals(new.Op_Mask):
        raise ValueError("Unexpected change to operating mask")
    if old[list(LABELS)].isna().any().any() or new[list(LABELS)].isna().any().any():
        raise ValueError("Missing label values")
    summary, transitions, events = [], [], []
    for family in LABELS:
        left, right = old[family], new[family]
        summary.append(
            {
                "site": site,
                "year": year,
                "family": family,
                "rows": len(new),
                "changed": int(left.ne(right).sum()),
                "changed_pct": float(100 * left.ne(right).mean()),
            }
        )
        counts = (
            pd.crosstab(left.rename("v2_label"), right.rename("v3_label"))
            .stack()
            .rename("count")
            .reset_index()
        )
        counts.columns = ["v2_label", "v3_label", "count"]
        counts = counts[counts["count"].gt(0)].assign(
            site=site,
            year=year,
            family=family,
        )
        transitions.append(counts)
        for version, series in (("v2", left), ("v3", right)):
            events.append(
                label_runs(series)
                .reset_index()
                .assign(
                    version=version,
                    site=site,
                    year=year,
                    family=family,
                )
            )
    return pd.DataFrame(summary), pd.concat(transitions), pd.concat(events)
