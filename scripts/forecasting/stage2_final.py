"""Shared chronological classification runner; no label columns as predictors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .classification import FAULTS, binary_target
from .config import TEST_YEAR, TRAIN_YEARS, VALIDATION_YEAR, YEARS
from .fault_events import fault_state, future_evidence, qualified_target
from .multilabel import PARAMS, metrics, select_threshold, targets


def load_features(source):
    source = Path(source)
    if not (source / "COMPLETE").is_file():
        raise ValueError("Incomplete features")
    config = json.loads((source / "config.json").read_text())
    frames = {}
    for year in YEARS:
        f = pd.read_csv(
            source / f"features_{year}.csv", index_col="TIMESTAMP", parse_dates=True
        )
        if (
            f.index.has_duplicates
            or not f.index.is_monotonic_increasing
            or not (f.index.year == year).all()
        ):
            raise ValueError("Invalid annual index")
        frames[year] = f
    return frames, config


def make_targets(frames, future=False, coverage=0.8):
    result = {}
    for years in (TRAIN_YEARS, (VALIDATION_YEAR,), (TEST_YEAR,)):
        f = pd.concat([frames[y] for y in years])
        truth = targets(f)
        truth["ANY_FAULT"] = binary_target(f)
        op = f.Op_Mask
        if future:
            for name in truth:
                for h in (60, 360, 1440):
                    evidence = future_evidence(truth[name], op, h)
                    for mode in ("occurrence", "onset"):
                        key = f"{mode}_{h}_{name}"
                        result.setdefault(key, {}).update(
                            {
                                y: qualified_target(
                                    evidence, truth[name], op, coverage, mode
                                ).reindex(frames[y].index)
                                for y in years
                            }
                        )
        else:
            values = {
                "binary": truth.ANY_FAULT,
                "state": fault_state(truth.ANY_FAULT, op),
            }
            values.update({f"multi_{k}": truth[k] for k in truth if k != "ANY_FAULT"})
            for family, faults in FAULTS.items():
                values[family] = f[family].map(
                    {name: i for i, name in enumerate(["NORMAL", *sorted(faults)])}
                )
            for key, value in values.items():
                result.setdefault(key, {}).update(
                    {y: value.reindex(frames[y].index) for y in years}
                )
    return result


def run(
    source,
    destination,
    *,
    future=False,
    coverage=0.8,
    feature_sets=("E0", "E1", "E2"),
    weighted_options=(False, True),
):
    from sklearn.metrics import classification_report, confusion_matrix
    from xgboost import XGBClassifier

    frames, config = load_features(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "models").mkdir()
    truth = make_targets(frames, future, coverage)
    eligible = {
        y: f.Op_Mask.eq(1) & f.prediction_available.eq(True) & f.residual_kw.notna()
        for y, f in frames.items()
    }
    rows, manifest = [], []
    for feature_set in feature_sets:
        cols = config["feature_sets"][feature_set]
        if any(
            c.startswith(("label_", "has_", "target_", "pred_", "prob_")) for c in cols
        ):
            raise ValueError("Forbidden feature")
        for weighted in weighted_options:
            tag = f"{feature_set}_{int(weighted)}"
            for head, labels in truth.items():
                mask = {y: eligible[y] & labels[y].notna() for y in YEARS}
                x = pd.concat([frames[y].loc[mask[y], cols] for y in TRAIN_YEARS])
                ytrain = pd.concat(
                    [labels[y].loc[mask[y]] for y in TRAIN_YEARS]
                ).astype(int)
                classes, counts = np.unique(ytrain, return_counts=True)
                entry = {
                    "head": head,
                    "experiment": tag,
                    "classes": classes.tolist(),
                    "counts": counts.tolist(),
                }
                manifest.append(entry)
                if len(classes) < 2:
                    entry["status"] = "no_training_class"
                    continue
                binary = head not in (*FAULTS, "state")
                params = dict(PARAMS)
                if not binary:
                    params.update(
                        objective="multi:softprob"
                        if len(classes) > 2
                        else "binary:logistic",
                        eval_metric="mlogloss" if len(classes) > 2 else "logloss",
                    )
                weights = (
                    len(ytrain)
                    / (len(classes) * counts[np.searchsorted(classes, ytrain)])
                    if weighted
                    else None
                )
                model = XGBClassifier(**params)
                model.fit(x, np.searchsorted(classes, ytrain), sample_weight=weights)
                model.save_model(destination / "models" / f"{tag}_{head}.json")
                scores = {}
                for y in YEARS:
                    p = pd.DataFrame(
                        np.nan,
                        index=frames[y].index,
                        columns=[f"prob_{k}" for k in classes],
                    )
                    if eligible[y].any():
                        p.loc[eligible[y]] = model.predict_proba(
                            frames[y].loc[eligible[y], cols]
                        )
                    scores[y] = p
                tau = (
                    select_threshold(
                        labels[VALIDATION_YEAR][mask[VALIDATION_YEAR]],
                        scores[VALIDATION_YEAR].loc[mask[VALIDATION_YEAR], "prob_1"],
                    )
                    if binary
                    else None
                )
                entry.update(status="trained", threshold=tau)
                for y in YEARS:
                    p = scores[y]
                    pred = pd.Series(np.nan, index=p.index)
                    if binary and tau is not None:
                        pred.loc[eligible[y]] = (
                            p.loc[eligible[y], "prob_1"].ge(tau).astype(int)
                        )
                    elif not binary:
                        pred.loc[eligible[y]] = classes[
                            p.loc[eligible[y]].to_numpy().argmax(axis=1)
                        ]
                    if y in (VALIDATION_YEAR, TEST_YEAR):
                        actual = labels[y][mask[y]].astype(int)
                        if binary:
                            row = metrics(actual, p.loc[mask[y], "prob_1"], tau)
                            n, pos = len(actual), int(actual.sum())
                            row["always_positive_f1"] = (
                                2 * pos / (n + pos) if n + pos else None
                            )
                            rows.append(dict(head=head, experiment=tag, year=y, **row))
                        elif len(actual):
                            predicted = pred[mask[y]].astype(int)
                            all_classes = sorted(set(actual) | set(classes))
                            report = classification_report(
                                actual,
                                predicted,
                                labels=all_classes,
                                output_dict=True,
                                zero_division=0,
                            )
                            rows.append(
                                {
                                    "head": head,
                                    "experiment": tag,
                                    "year": y,
                                    "n": len(actual),
                                    "macro_f1": report["macro avg"]["f1-score"],
                                    "confusion": json.dumps(
                                        confusion_matrix(
                                            actual, predicted, labels=all_classes
                                        ).tolist()
                                    ),
                                    "report": json.dumps(report),
                                }
                            )
                    # Export only E1 weighted baseline to limit storage.
                    # Training scores are in-sample.
                    if tag == "E1_1":
                        pd.concat(
                            [labels[y].rename("target"), p, pred.rename("prediction")],
                            axis=1,
                        ).to_csv(
                            destination / f"{head}_{y}.csv", index_label="TIMESTAMP"
                        )
    pd.DataFrame(rows).to_csv(destination / "metrics.csv", index=False)
    (destination / "config.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "feature_config": config,
                "coverage": coverage,
                "heads": manifest,
                "training_scores": "in_sample_not_for_downstream_training",
            },
            indent=2,
        )
    )
    (destination / "COMPLETE").write_text("Completed")
    return pd.DataFrame(rows)
