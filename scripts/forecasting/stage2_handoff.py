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
        found = alarms[(alarms >= start) & (alarms <= end)]
        if len(found):
            hits += 1
            delays.append((found[0] - event.start).total_seconds() / 60)
    n = int(events.confirmed_onset.sum()) if horizon else len(events)
    return dict(
        events=n,
        detected=hits,
        event_recall=hits / n if n else None,
        mean_signed_delay_min=float(np.mean(delays)) if delays else None,
    )


def freeze(source, detection, future, destination):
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
    for folder, is_future in ((Path(detection), False), (Path(future), True)):
        if not (folder / "COMPLETE").is_file():
            raise ValueError(f"Incomplete run: {folder}")
        manifest = json.loads((folder / "config.json").read_text())
        if manifest["feature_config"] != config:
            raise ValueError("Feature provenance mismatch")
        truth = make_targets(frames, is_future, manifest["coverage"])
        table = pd.read_csv(folder / "metrics.csv")
        for head, labels in truth.items():
            candidates = table[(table.year == 2017) & (table["head"] == head)].copy()
            metric = (
                "macro_f1"
                if head in ("state", "label_power", "label_string", "label_inverter")
                else "f1"
            )
            if metric not in candidates or candidates[metric].dropna().empty:
                selected.append(dict(head=head, status="unavailable_validation"))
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
                dict(
                    head=head,
                    experiment=tag,
                    status="selected",
                    classes=entry["classes"],
                    threshold=entry["threshold"],
                )
            )
            for year in YEARS:
                for k in classes:
                    outputs[year][f"{head}_score_{k}"] = np.nan
                outputs[year][f"{head}_target"] = labels[year]
                if year < 2017:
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
            # Only current-state heads are needed as HMM observations. Purge three
            # minutes at fold boundaries for the retrospective state target.
            if is_future:
                continue
            for start in pd.date_range("2016-01-01", "2016-10-01", freq="QS"):
                end = start + pd.offsets.QuarterBegin(startingMonth=1)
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
                m = (
                    eligible[2016]
                    & (frames[2016].index >= start)
                    & (frames[2016].index < end)
                )
                outputs[2016].loc[m, [f"{head}_score_{k}" for k in classes]] = (
                    fold.predict_proba(frames[2016].loc[m, cols])
                )
    for year, frame in outputs.items():
        frame.to_csv(destination / f"handoff_{year}.csv", index_label="TIMESTAMP")
    pd.DataFrame(reports).to_csv(destination / "event_metrics.csv", index=False)
    (destination / "config.json").write_text(
        json.dumps(
            dict(
                selected=selected,
                feature_config=config,
                training_scores="2016 expanding window; 2015 unavailable; Stage1 residuals remain in-sample; selection uses 2017",
            ),
            indent=2,
        )
    )
    (destination / "COMPLETE").write_text(
        "Conditional handoff; upstream residual leakage not resolved."
    )
    return pd.DataFrame(reports)
