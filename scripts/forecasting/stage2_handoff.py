"""Freeze validation-selected heads and export chronological downstream scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import YEARS
from .multilabel import PARAMS
from .stage2_final import load_features, make_targets


def event_metrics(status, prediction, operating, horizon=0):
    """Observed events; unavailable alarms count as missed, not negative truth."""
    from .fault_events import observed_events

    events = observed_events(status, operating)
    alarms = prediction.index[prediction.eq(1)]
    hits, delays = 0, []
    for event in events.itertuples():
        if horizon and not event.confirmed_onset:
            continue
        start = event.start - pd.Timedelta(minutes=horizon)
        end = event.start - pd.Timedelta(minutes=1) if horizon else event.end
        i = alarms.searchsorted(start)
        if i < len(alarms) and alarms[i] <= end:
            hits += 1
            delays.append((alarms[i] - event.start).total_seconds() / 60)
    n = int(events.confirmed_onset.sum()) if horizon else len(events)
    return {
        "events": n,
        "detected": hits,
        "event_recall": hits / n if n else None,
        "mean_signed_delay_min": float(np.mean(delays)) if delays else None,
    }


def freeze(source, detection, future, destination, *, experiment=None):
    from xgboost import XGBClassifier

    frames, config = load_features(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    outputs = {
        y: frames[y][["residual_kw", "Op_Mask", "prediction_available"]].copy()
        for y in YEARS
    }
    selected, reports = [], []
    eligible = {
        y: f.Op_Mask.eq(1) & f.prediction_available.eq(True) & f.residual_kw.notna()
        for y, f in frames.items()
    }
    observed = make_targets(frames)
    for folder, is_future in ((Path(detection), False), (Path(future), True)):
        if not (folder / "COMPLETE").is_file():
            raise ValueError(f"Incomplete run: {folder}")
        manifest = json.loads((folder / "config.json").read_text())
        if manifest["feature_config"] != config or Path(manifest["source"]) != Path(
            source
        ):
            raise ValueError("Feature provenance mismatch")
        truth = make_targets(frames, is_future, manifest["coverage"])
        table = pd.read_csv(folder / "metrics.csv")
        for head, labels in truth.items():
            # Ground truth must be available to Stage 3 even when a classifier
            # cannot be fitted or evaluated (e.g. rare faults).
            for year in YEARS:
                outputs[year][f"{head}_target"] = labels[year]
            candidates = table[(table.year == 2017) & (table["head"] == head)].copy()
            if experiment is not None:
                candidates = candidates[candidates.experiment == experiment]
            metric = (
                "macro_f1"
                if head in ("state", "label_power", "label_string", "label_inverter")
                else "f1"
            )
            if metric not in candidates or candidates[metric].dropna().empty:
                selected.append({"head": head, "status": "unavailable_validation"})
                continue
            best = candidates.sort_values(
                [metric, "experiment"], ascending=[False, True]
            ).iloc[0]
            tag = best.experiment
            entry = next(
                e
                for e in manifest["heads"]
                if e["head"] == head and e["experiment"] == tag
            )
            classes = np.array(entry["classes"])
            cols = config["feature_sets"][tag.split("_")[0]]
            model = XGBClassifier()
            model.load_model(folder / "models" / f"{tag}_{head}.json")
            selected.append(
                {
                    "head": head,
                    "experiment": tag,
                    "status": "selected",
                    "classes": entry["classes"],
                    "threshold": entry["threshold"],
                }
            )
            for year in YEARS:
                for k in classes:
                    outputs[year][f"{head}_score_{k}"] = np.nan
                if year < 2017:
                    continue
                if not eligible[year].any():
                    continue
                p = model.predict_proba(frames[year].loc[eligible[year], cols])
                outputs[year].loc[
                    eligible[year], [f"{head}_score_{k}" for k in classes]
                ] = p
                pred = pd.Series(np.nan, index=frames[year].index)
                if metric == "f1":
                    pred.loc[eligible[year]] = p[:, 1] >= entry["threshold"]
                else:
                    pred.loc[eligible[year]] = classes[p.argmax(axis=1)]
                outputs[year][f"{head}_prediction"] = pred
                if head == "binary" or head.startswith("multi_"):
                    reports.append(
                        dict(
                            head=head,
                            year=year,
                            **event_metrics(labels[year], pred, frames[year].Op_Mask),
                        )
                    )
                elif head.startswith("onset_"):
                    _, horizon, fault = head.split("_", 2)
                    observed_head = (
                        "binary" if fault == "ANY_FAULT" else f"multi_{fault}"
                    )
                    reports.append(
                        dict(
                            head=head,
                            year=year,
                            **event_metrics(
                                observed[observed_head][year],
                                pred.where(labels[year].notna()),
                                frames[year].Op_Mask,
                                horizon=int(horizon),
                            ),
                        )
                    )
            # Only current-state heads are needed as HMM observations. Purge three
            # minutes at fold boundaries for the retrospective state target.
            if is_future:
                continue
            for start in pd.date_range(
                "2016-01-01", "2016-10-01", freq="QS", tz=frames[2016].index.tz
            ):
                end = start + pd.offsets.QuarterBegin(startingMonth=1)
                m = (
                    eligible[2016]
                    & (frames[2016].index >= start)
                    & (frames[2016].index < end)
                )
                if not m.any():
                    continue
                x = pd.concat(
                    [
                        frames[y].loc[eligible[y] & labels[y].notna(), cols]
                        for y in (2015, 2016)
                    ]
                )
                target = pd.concat(
                    [
                        labels[y].loc[eligible[y] & labels[y].notna()]
                        for y in (2015, 2016)
                    ]
                ).astype(int)
                mask = x.index < start - pd.Timedelta(minutes=3)
                yy = target.loc[mask]
                if set(yy.unique()) != set(classes):
                    continue
                params = dict(PARAMS)
                if len(classes) > 2:
                    params.update(objective="multi:softprob", eval_metric="mlogloss")
                counts = yy.value_counts().reindex(classes).to_numpy()
                encoded = np.searchsorted(classes, yy)
                weights = (
                    len(yy) / (len(classes) * counts[encoded])
                    if tag.endswith("_1")
                    else None
                )
                fold = XGBClassifier(**params)
                fold.fit(x.loc[mask], encoded, sample_weight=weights)
                outputs[2016].loc[m, [f"{head}_score_{k}" for k in classes]] = (
                    fold.predict_proba(frames[2016].loc[m, cols])
                )
    # Stage 3 must have complete current-state probabilities on actual
    # chronological rows. Never disguise a missing class or fold as zero.
    core = ["binary_score_1", "state_score_0", "state_score_1", "state_score_2"]
    missing = set(core) - set(outputs[2016].columns)
    if missing:
        raise ValueError(f"Missing downstream probability columns: {sorted(missing)}")
    coverage_rows = []
    for year, frame in outputs.items():
        valid = eligible[year] & frame[core].notna().all(axis=1)
        state_valid = frame.loc[
            valid, ["state_score_0", "state_score_1", "state_score_2"]
        ]
        if len(state_valid) and not np.allclose(
            state_valid.sum(axis=1), 1.0, atol=1e-5
        ):
            raise ValueError(f"Invalid state probabilities for {year}")
        if year == 2015 and valid.any():
            raise ValueError("Unexpected 2015 training scores")
        for horizon in (60, 360, 1440):
            for mode in ("occurrence", "onset"):
                target = frame[f"{mode}_{horizon}_ANY_FAULT_target"]
                coverage_rows.append(
                    {
                        "year": year,
                        "mode": mode,
                        "horizon_min": horizon,
                        "eligible_rows": int(eligible[year].sum()),
                        "core_score_rows": int(valid.sum()),
                        "qualified_rows": int((valid & target.notna()).sum()),
                        "positives": int((valid & target.eq(1)).sum()),
                        "negatives": int((valid & target.eq(0)).sum()),
                    }
                )
        if year >= 2016 and not valid.any():
            raise ValueError(f"No usable chronological downstream scores in {year}")
        frame.to_csv(destination / f"handoff_{year}.csv", index_label="TIMESTAMP")
    pd.DataFrame(coverage_rows).to_csv(
        destination / "handoff_coverage.csv", index=False
    )
    pd.DataFrame(reports).to_csv(destination / "event_metrics.csv", index=False)
    (destination / "config.json").write_text(
        json.dumps(
            {
                "selected": selected,
                "experiment": experiment,
                "detection_source": str(detection),
                "future_source": str(future),
                "feature_config": config,
                "training_scores": (
                    "2016 expanding window; 2015 unavailable; "
                    "Stage1 residuals remain in-sample; selection uses 2017"
                ),
            },
            indent=2,
        )
    )
    (destination / "COMPLETE").write_text(
        "Conditional handoff; upstream residual leakage not resolved."
    )
    return pd.DataFrame(reports)
