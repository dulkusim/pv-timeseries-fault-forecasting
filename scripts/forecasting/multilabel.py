"""Independent fault heads with family-specific missing-target masks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .classification import FAULTS, FEATURES, UNKNOWN, load_residuals
from .config import TEST_YEAR, TRAIN_YEARS, VALIDATION_YEAR, YEARS

FAULT_TYPES = tuple(sorted(fault for faults in FAULTS.values() for fault in faults))
PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.01,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 2,
}


def targets(frame):
    """One target per fault; unknown family status stays NaN."""
    result = pd.DataFrame(index=frame.index)
    for family, faults in FAULTS.items():
        values = frame[family]
        known = values.isin(faults | {"NORMAL"})
        unexpected = set(values.dropna().unique()) - faults - UNKNOWN - {"NORMAL"}
        if unexpected:
            raise ValueError(f"Unknown labels in {family}: {unexpected}")
        for fault in sorted(faults):
            result[fault] = values.eq(fault).astype(float).where(known)
    return result[list(FAULT_TYPES)]


def eligible(frame):
    return (
        frame["Op_Mask"].eq(1)
        & frame["prediction_available"].eq(True)
        & np.isfinite(frame[list(FEATURES)]).all(axis=1)
    )


def select_threshold(y, scores):
    from sklearn.metrics import precision_recall_curve

    if np.unique(y).size != 2:
        return None
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def metrics(y, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores)
    result = {"n": len(y), "positives": int(y.sum()), "threshold": threshold}
    both = np.unique(y).size == 2
    result["roc_auc"] = float(roc_auc_score(y, scores)) if both else None
    result["average_precision"] = (
        float(average_precision_score(y, scores)) if both else None
    )
    if threshold is None or not len(y):
        return result
    pred = scores >= threshold
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    result.update(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    )
    return result


def run(source, destination, site, *, weighted=False, params=None):
    """Train on 2015–16, select thresholds on 2017, report 2018."""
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
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "models").mkdir()
    outputs = {y: f.copy() for y, f in frames.items()}
    coverage, reports, heads = [], [], {}
    base_params = PARAMS | (params or {})
    for fault in FAULT_TYPES:
        selected = {y: masks[y] & truth[y][fault].notna() for y in YEARS}
        for y in YEARS:
            known = frames[y]["Op_Mask"].eq(1) & truth[y][fault].notna()
            positive = truth[y][fault].eq(1)
            coverage.append(
                {
                    "year": y,
                    "fault": fault,
                    "known": int(known.sum()),
                    "known_positive": int((known & positive).sum()),
                    "selected": int(selected[y].sum()),
                    "selected_positive": int((selected[y] & positive).sum()),
                }
            )
            outputs[y][f"target_{fault}"] = truth[y][fault]
            outputs[y][f"prob_{fault}"] = np.nan
            outputs[y][f"pred_{fault}"] = np.nan
        x = pd.concat([frames[y].loc[selected[y], list(FEATURES)] for y in TRAIN_YEARS])
        target = pd.concat([truth[y].loc[selected[y], fault] for y in TRAIN_YEARS])
        pos, neg = int(target.sum()), int(len(target) - target.sum())
        head = {"train_positive": pos, "train_negative": neg, "threshold": None}
        heads[fault] = head
        if not pos or not neg:
            head["status"] = "no_training_class"
            continue
        options = base_params | {"scale_pos_weight": neg / pos if weighted else 1.0}
        model = xgb.XGBClassifier(**options)
        model.fit(x, target.astype(int))
        model.save_model(destination / "models" / f"{fault}.json")
        for y in YEARS:
            if masks[y].any():
                outputs[y].loc[masks[y], f"prob_{fault}"] = model.predict_proba(
                    frames[y].loc[masks[y], list(FEATURES)]
                )[:, 1]
        v = VALIDATION_YEAR
        threshold = select_threshold(
            truth[v].loc[selected[v], fault],
            outputs[v].loc[selected[v], f"prob_{fault}"],
        )
        head.update(
            threshold=threshold,
            params=options,
            status="ready" if threshold is not None else "no_validation_class",
        )
        for y in YEARS:
            if threshold is not None:
                outputs[y].loc[masks[y], f"pred_{fault}"] = (
                    outputs[y].loc[masks[y], f"prob_{fault}"] >= threshold
                ).astype(int)
            if y in (VALIDATION_YEAR, TEST_YEAR):
                for name, cut in (("default", 0.5), ("validation", threshold)):
                    reports.append(
                        {
                            "year": y,
                            "fault": fault,
                            "policy": name,
                            **metrics(
                                truth[y].loc[selected[y], fault],
                                outputs[y].loc[selected[y], f"prob_{fault}"],
                                cut,
                            ),
                        }
                    )
    for y, output in outputs.items():
        output.to_csv(destination / f"multilabel_{y}.csv", index_label="TIMESTAMP")
    coverage = pd.DataFrame(coverage)
    report = pd.DataFrame(reports)
    coverage.to_csv(destination / "coverage.csv", index=False)
    report.to_csv(destination / "metrics.csv", index=False)
    aggregate = []
    for y in (VALIDATION_YEAR, TEST_YEAR):
        if report.empty:
            continue
        rows = report.loc[(report.year == y) & (report.policy == "validation")]
        rows = rows.loc[rows.threshold.notna()]
        if rows.empty:
            continue
        tp, fp, fn = (float(rows[c].sum()) for c in ("tp", "fp", "fn"))
        denom = 2 * tp + fp + fn
        aggregate.append(
            {
                "year": y,
                "evaluated_heads": len(rows),
                "micro_f1": 2 * tp / denom if denom else None,
                "macro_f1": rows.f1.mean(),
            }
        )
    pd.DataFrame(aggregate).to_csv(destination / "aggregate_metrics.csv", index=False)
    manifest = {
        "site": site,
        "stage1_path": str(source),
        "stage1_config": config,
        "features": FEATURES,
        "weighted": weighted,
        "heads": heads,
        "xgboost_version": xgb.__version__,
        "threshold_year": VALIDATION_YEAR,
    }
    (destination / "config.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False)
    )
    (destination / "COMPLETE").write_text(
        "Multilabel run finished; inspect head statuses.\n"
    )
    return coverage, report, pd.DataFrame(aggregate), heads
