"""Wall-clock future fault targets and causal XGBoost baselines."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .classification import load_residuals
from .config import TEST_YEAR, TRAIN_YEARS, VALIDATION_YEAR, YEARS
from .multilabel import (
    FAULT_TYPES,
    PARAMS,
    eligible,
    metrics,
    select_threshold,
    targets,
)

HORIZONS = (60, 360, 1440)
MODES = ("occurrence", "onset")
FEATURES = ("residual_kw",)


def future_target(status, operating, horizon, mode="occurrence"):
    """Return aligned target and validity; call separately within each split.

    Night is ignored for negative evidence; missing minutes and unknown
    operating labels censor negatives. Positive evidence overrides censoring,
    but never split-end censoring. Onset means currently absent, future present.
    """
    if mode not in MODES or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Invalid target specification")
    idx = status.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.empty:
        raise ValueError("Expected nonempty DatetimeIndex")
    if idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("Invalid timestamp order")
    if not idx.equals(idx.floor("min")) or not idx.equals(operating.index):
        raise ValueError("Invalid minute alignment")
    if not status.dropna().isin([0, 1]).all():
        raise ValueError("Invalid fault status")
    grid = pd.date_range(idx[0], idx[-1], freq="min")
    s = status.reindex(grid)
    op = operating.reindex(grid)
    positive = s.eq(1).to_numpy(dtype=bool)
    unknown = (op.isna() | (~op.isin([0, 1])) | (op.eq(1) & s.isna())).to_numpy()
    known_op = (op.eq(1) & s.notna()).to_numpy()
    n = len(grid)
    start = np.arange(n) + 1
    end = np.minimum(start + horizon, n)

    def count(mask):
        prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
        return prefix[end] - prefix[start]

    pos = count(positive) > 0
    neg = (count(unknown) == 0) & (count(known_op) > 0)
    full = start + horizon <= n
    values = np.where(full & pos, 1.0, np.where(full & neg, 0.0, np.nan))
    if mode == "onset":
        values[~(s.eq(0) & op.eq(1)).to_numpy()] = np.nan
    result = pd.Series(values, index=grid).reindex(idx)
    return result, result.notna()


def run(source, destination, site, *, weighted=True, modes=MODES, horizons=HORIZONS):
    """Fit independent heads; only residual at t is a model input."""
    import xgboost as xgb

    source, destination = Path(source), Path(destination)
    if not (source / "COMPLETE").is_file():
        raise ValueError("Incomplete Stage 1")
    config = json.loads((source / "config.json").read_text())
    if (
        config["site"] != site
        or tuple(config["train_years"]) != TRAIN_YEARS
        or config["validation_year"] != VALIDATION_YEAR
        or config["test_year"] != TEST_YEAR
    ):
        raise ValueError("Stage 1 provenance mismatch")
    frames = {y: load_residuals(source / f"residuals_{y}.csv", y) for y in YEARS}
    truth = {y: targets(f) for y, f in frames.items()}
    masks = {y: eligible(f) for y, f in frames.items()}
    # Training years share one split; validation/test never share a horizon.
    groups = (TRAIN_YEARS, (VALIDATION_YEAR,), (TEST_YEAR,))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "models").mkdir()
    coverage, reports, heads = [], [], {}
    for mode in modes:
        for h in horizons:
            # Write one file per year/horizon/mode to limit peak memory.
            outputs = {y: frames[y].copy() for y in YEARS}
            for fault in FAULT_TYPES:
                labels = {}
                for group in groups:
                    s = pd.concat([truth[y][fault] for y in group])
                    op = pd.concat([frames[y]["Op_Mask"] for y in group])
                    target, _ = future_target(s, op, h, mode)
                    for y in group:
                        labels[y] = target.reindex(frames[y].index)
                selected = {y: masks[y] & labels[y].notna() for y in YEARS}
                key = f"{mode}_{h}m_{fault}"
                for y in YEARS:
                    known = frames[y]["Op_Mask"].eq(1) & labels[y].notna()
                    positive = labels[y].eq(1)
                    n = int(selected[y].sum())
                    p = int((selected[y] & positive).sum())
                    coverage.append(
                        {
                            "mode": mode,
                            "horizon_min": h,
                            "fault": fault,
                            "year": y,
                            "known": int(known.sum()),
                            "known_positive": int((known & positive).sum()),
                            "selected": n,
                            "selected_positive": p,
                            "positive_rate": p / n if n else None,
                        }
                    )
                    outputs[y][f"target_{fault}"] = labels[y]
                    outputs[y][f"prob_{fault}"] = np.nan
                    outputs[y][f"pred_{fault}"] = np.nan
                x = pd.concat(
                    [frames[y].loc[selected[y], list(FEATURES)] for y in TRAIN_YEARS]
                )
                target = pd.concat([labels[y].loc[selected[y]] for y in TRAIN_YEARS])
                pos, neg = int(target.sum()), int(len(target) - target.sum())
                head = {"train_positive": pos, "train_negative": neg, "threshold": None}
                heads[key] = head
                if not pos or not neg:
                    head["status"] = "no_training_class"
                    continue
                params = PARAMS | {"scale_pos_weight": neg / pos if weighted else 1.0}
                model = xgb.XGBClassifier(**params)
                model.fit(x, target.astype(int))
                model.save_model(destination / "models" / f"{key}.json")
                for y in YEARS:
                    if masks[y].any():
                        outputs[y].loc[masks[y], f"prob_{fault}"] = model.predict_proba(
                            frames[y].loc[masks[y], list(FEATURES)]
                        )[:, 1]
                v = VALIDATION_YEAR
                threshold = select_threshold(
                    labels[v].loc[selected[v]],
                    outputs[v].loc[selected[v], f"prob_{fault}"],
                )
                head.update(
                    threshold=threshold,
                    params=params,
                    status="ready" if threshold is not None else "no_validation_class",
                )
                for y in YEARS:
                    if threshold is not None:
                        outputs[y].loc[masks[y], f"pred_{fault}"] = (
                            outputs[y].loc[masks[y], f"prob_{fault}"] >= threshold
                        ).astype(int)
                    if y in (VALIDATION_YEAR, TEST_YEAR):
                        for policy, cut in (
                            ("default", 0.5),
                            ("validation", threshold),
                        ):
                            reports.append(
                                {
                                    "mode": mode,
                                    "horizon_min": h,
                                    "fault": fault,
                                    "year": y,
                                    "policy": policy,
                                    **metrics(
                                        labels[y].loc[selected[y]],
                                        outputs[y].loc[selected[y], f"prob_{fault}"],
                                        cut,
                                    ),
                                }
                            )
            for y, output in outputs.items():
                output.to_csv(
                    destination / f"{mode}_{h}m_{y}.csv", index_label="TIMESTAMP"
                )
            print(f"Completed {mode}, {h} minutes", flush=True)
    coverage, report = pd.DataFrame(coverage), pd.DataFrame(reports)
    coverage.to_csv(destination / "coverage.csv", index=False)
    report.to_csv(destination / "metrics.csv", index=False)
    manifest = {
        "site": site,
        "stage1_path": str(source),
        "stage1_config": config,
        "features": FEATURES,
        "weighted": weighted,
        "modes": modes,
        "horizons_min": horizons,
        "heads": heads,
        "threshold_year": VALIDATION_YEAR,
        "xgboost_version": xgb.__version__,
        "night_policy": "ignore_known_nonoperating",
        "onset_policy": "currently_known_absent_then_future_present",
    }
    (destination / "config.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False)
    )
    (destination / "COMPLETE").write_text("Finished; inspect head statuses.\n")
    return coverage, report, heads
