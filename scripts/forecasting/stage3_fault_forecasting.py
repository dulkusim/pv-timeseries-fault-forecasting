"""Stage 3 PV-FF: HMM filtering and masked, multi-horizon LSTM classification."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fault_events import observed_events
from .multilabel import metrics, select_threshold
from .stage3_hmm import STATE_NAMES, fit_hmm, infer, segment_lengths

YEARS = (2016, 2017, 2018)
CORE = (
    "residual_kw",
    "state_score_0",
    "state_score_1",
    "state_score_2",
    "binary_score_1",
)
RAW = (
    "POA_fused",
    "AmbTemp_C_Avg",
    "module_temp",
    "InvPAC_kW_Avg",
    "InvPDC_kW_Avg",
    "current_mean",
)
HORIZONS = (60, 360, 1440)
MODES = ("occurrence", "onset")


def load_inputs(handoff, features):
    handoff, features = Path(handoff), Path(features)
    for folder in (handoff, features):
        if not (folder / "COMPLETE").is_file():
            raise ValueError(f"Incomplete input: {folder}")
    manifest = json.loads((handoff / "config.json").read_text())
    feature_config = json.loads((features / "config.json").read_text())
    if (
        manifest["feature_config"] != feature_config
        or manifest.get("experiment") != "E1_1"
    ):
        raise ValueError("Stage 2 provenance/experiment mismatch")
    frames, full = {}, {}
    for year in YEARS:
        path = handoff / f"handoff_{year}.csv"
        header = pd.read_csv(path, nrows=0).columns
        targets = [
            c
            for c in header
            if c.endswith("_target")
            and c.startswith(tuple(f"{m}_{h}_" for m in MODES for h in HORIZONS))
        ]
        observed = [
            c
            for c in header
            if c == "binary_target"
            or (c.startswith("multi_") and c.endswith("_target"))
        ]
        columns = [
            "TIMESTAMP",
            "Op_Mask",
            "prediction_available",
            *CORE,
            *targets,
            *observed,
        ]
        frame = pd.read_csv(
            path, usecols=columns, index_col="TIMESTAMP", parse_dates=True
        )
        raw = pd.read_csv(
            features / f"features_{year}.csv",
            usecols=["TIMESTAMP", *RAW],
            index_col="TIMESTAMP",
            parse_dates=True,
        )
        if (
            not isinstance(frame.index, pd.DatetimeIndex)
            or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing
            or not (frame.index.year == year).all()
            or not frame.index.equals(raw.index)
        ):
            raise ValueError(f"Invalid annual timestamp alignment: {year}")
        valid = (
            frame.Op_Mask.eq(1)
            & frame.prediction_available.eq(True)
            & np.isfinite(frame[list(CORE)]).all(axis=1)
        )
        if not valid.any():
            raise ValueError(f"No valid Stage 2 observations in {year}")
        compact = frame.loc[valid, [*CORE, *targets, *observed]].join(raw.loc[valid])
        scores = compact[list(CORE[1:4])].to_numpy()
        if (
            (scores < 0).any()
            or (scores > 1).any()
            or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)
        ):
            raise ValueError(f"Invalid state probability vector: {year}")
        full[year] = frame[["Op_Mask", *observed]].copy()
        frames[year] = compact
    target_sets = [
        {
            c
            for c in f
            if c.endswith("_target") and c.startswith(tuple(f"{m}_" for m in MODES))
        }
        for f in frames.values()
    ]
    if any(s != target_sets[0] for s in target_sets[1:]):
        raise ValueError("Target columns differ between years")
    for mode in MODES:
        for h in HORIZONS:
            if f"{mode}_{h}_ANY_FAULT_target" not in target_sets[0]:
                raise ValueError("Missing ANY_FAULT target")
    return frames, full, manifest, sorted(target_sets[0])


def window_anchors(lengths, seq_len, stride=1):
    """Positions of trailing window endpoints; windows cannot cross gaps."""
    if seq_len < 1 or stride < 1:
        raise ValueError("Invalid window settings")
    anchors, offset = [], 0
    for length in lengths:
        anchors.extend(range(offset + seq_len - 1, offset + length, stride))
        offset += length
    return np.asarray(anchors, dtype=np.int64)


def choose_heads(frames, targets, anchors, min_train=30, min_val=10):
    """Use training and validation support only, not the test-year class mix."""
    rows, selected = [], []
    for col in targets:
        row = {"head": col.removesuffix("_target")}
        for year in (2016, 2017):
            y = frames[year][col].to_numpy()[anchors[year]]
            if not np.isin(y[np.isfinite(y)], [0, 1]).all():
                raise ValueError(f"Invalid binary target: {col}")
            row[f"positive_{year}"] = int((y == 1).sum())
            row[f"negative_{year}"] = int((y == 0).sum())
            row[f"unknown_{year}"] = int((~np.isfinite(y)).sum())
        if min(row["positive_2016"], row["negative_2016"]) < min_train:
            row["status"] = "insufficient_training_classes"
        elif min(row["positive_2017"], row["negative_2017"]) < min_val:
            row["status"] = "insufficient_validation_classes"
        else:
            row["status"] = "selected"
            selected.append(col)
        rows.append(row)
    return selected, pd.DataFrame(rows)


def prepare_arrays(frames, posteriors):
    """Median impute raw sensors from 2016 only; include missingness indicators."""
    from sklearn.preprocessing import StandardScaler

    medians = frames[2016][list(RAW)].replace([np.inf, -np.inf], np.nan).median()
    if medians.isna().any():
        missing = medians[medians.isna()].index.tolist()
        raise ValueError(f"Training sensor entirely unavailable: {missing}")
    values = {}
    names = [*CORE, *STATE_NAMES, *RAW, *[f"{c}_missing" for c in RAW]]
    for year, frame in frames.items():
        raw = frame[list(RAW)].replace([np.inf, -np.inf], np.nan)
        values[year] = np.column_stack(
            (
                frame[list(CORE)],
                posteriors[year],
                raw.fillna(medians),
                raw.isna().astype(float),
            )
        )
    scaler = StandardScaler().fit(values[2016])
    values = {y: scaler.transform(v).astype(np.float32) for y, v in values.items()}
    preprocessing = {
        "features": names,
        "raw_medians": medians.to_dict(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    return values, preprocessing


def event_report(status, operating, prediction, horizon):
    """Confirmed onsets only; count unavailable warning opportunities as missed."""
    events = observed_events(status, operating)
    alarms = prediction.index[prediction.eq(1)]
    delays = []
    for event in events[events.confirmed_onset].itertuples():
        start = event.start - pd.Timedelta(minutes=horizon)
        end = event.start - pd.Timedelta(minutes=1)
        i = alarms.searchsorted(start)
        if i < len(alarms) and alarms[i] <= end:
            delays.append((event.start - alarms[i]).total_seconds() / 60)
    n = int(events.confirmed_onset.sum())
    return {
        "confirmed_events": n,
        "detected_events": len(delays),
        "early_detection_rate": len(delays) / n if n else None,
        "mean_lead_minutes": float(np.mean(delays)) if delays else None,
        "median_lead_minutes": float(np.median(delays)) if delays else None,
    }


def train_lstm(
    values, labels, anchors, *, seq_len, hidden, epochs, batch_size, seed, device
):
    """Shared LSTM, separate logits and class-balanced masked BCE for each head."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    class Windows(Dataset):
        def __init__(self, year, positions):
            self.x = torch.from_numpy(values[year])
            y = labels[year]
            self.y = torch.from_numpy(np.nan_to_num(y, nan=0.0).astype(np.float32))
            self.mask = torch.from_numpy(np.isfinite(y))
            self.positions = positions

        def __len__(self):
            return len(self.positions)

        def __getitem__(self, i):
            k = int(self.positions[i])
            return self.x[k - seq_len + 1 : k + 1], self.y[k], self.mask[k]

    class ForecastLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(values[2016].shape[1], hidden, batch_first=True)
            self.dropout = nn.Dropout(0.1)
            self.out = nn.Linear(hidden, labels[2016].shape[1])

        def forward(self, x):
            h, _ = self.lstm(x)
            return self.out(self.dropout(h[:, -1]))

    train_y = labels[2016][anchors[2016]]
    pos = (train_y == 1).sum(axis=0)
    neg = (train_y == 0).sum(axis=0)
    total = pos + neg
    w1 = torch.tensor(total / (2 * pos), dtype=torch.float32, device=device)
    w0 = torch.tensor(total / (2 * neg), dtype=torch.float32, device=device)
    model = ForecastLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    loaders = {}
    for year in YEARS:
        positions = anchors[year]
        if year == 2016:
            positions = positions[np.isfinite(labels[year][positions]).any(axis=1)]
        loaders[year] = DataLoader(
            Windows(year, positions),
            batch_size=batch_size,
            shuffle=year == 2016,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

    def epoch_pass(year, training):
        model.train(training)
        loss_sum, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for x, y, mask in loaders[year]:
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                n = int(mask.sum().item())
                if not n:
                    continue
                logits = model(x)
                loss = (loss_fn(logits, y) * torch.where(y.eq(1), w1, w0) * mask).sum()
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    (loss / n).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                loss_sum += float(loss.detach().item())
                count += n
        if not count:
            raise ValueError(f"No evaluable targets in {year}")
        return loss_sum / count

    history, best, best_state, stale = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        train_loss = epoch_pass(2016, True)
        val_loss = epoch_pass(2017, False)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss}
        )
        print(
            f"Epoch {epoch:02d}: train={train_loss:.5f}; val={val_loss:.5f}",
            flush=True,
        )
        if not np.isfinite(train_loss + val_loss):
            raise ValueError("Non-finite LSTM loss")
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 3:
                break
    if best_state is None:
        raise ValueError("No LSTM checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    scores = {}
    with torch.inference_mode():
        for year in (2017, 2018):
            scores[year] = np.concatenate(
                [
                    torch.sigmoid(model(x.to(device))).cpu().numpy()
                    for x, _, _ in loaders[year]
                ]
            )
    return scores, pd.DataFrame(history), best_state, str(device)


def run(
    handoff,
    features,
    destination,
    *,
    seq_len=60,
    train_stride=5,
    hidden=32,
    epochs=12,
    batch_size=256,
    seed=42,
    device="auto",
):
    """Run first end-to-end baseline; never train/choose thresholds on 2018."""
    import torch

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a fresh run directory: {destination}")
    frames, full, manifest, targets = load_inputs(handoff, features)
    lengths = {y: segment_lengths(f.index) for y, f in frames.items()}
    anchors = {
        y: window_anchors(lengths[y], seq_len, train_stride if y == 2016 else 1)
        for y in YEARS
    }
    if not all(len(a) for a in anchors.values()):
        raise ValueError("No contiguous LSTM windows in at least one year")
    selected, support = choose_heads(frames, targets, anchors)
    if not selected:
        raise ValueError("No forecasting head has enough development classes")
    destination.mkdir(parents=True)
    support.to_csv(destination / "target_support.csv", index=False)
    print("Window counts:", {y: len(a) for y, a in anchors.items()})
    print("Selected heads:", len(selected), "of", len(targets))
    observation = {
        y: f[list(CORE[:4])].to_numpy(dtype=float) for y, f in frames.items()
    }
    hmm = fit_hmm(observation[2016], lengths[2016], seed=seed)
    filtered = {y: infer(observation[y], lengths[y], hmm) for y in YEARS}
    for y in YEARS:
        pd.DataFrame(filtered[y], index=frames[y].index, columns=STATE_NAMES).to_csv(
            destination / f"hmm_{y}.csv", index_label="TIMESTAMP"
        )
    (destination / "hmm.json").write_text(json.dumps(hmm, indent=2, allow_nan=False))
    values, prep = prepare_arrays(frames, filtered)
    labels = {y: f[selected].to_numpy(dtype=np.float32) for y, f in frames.items()}
    scores, history, weights, actual_device = train_lstm(
        values,
        labels,
        anchors,
        seq_len=seq_len,
        hidden=hidden,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )
    history.to_csv(destination / "training_history.csv", index=False)
    torch.save(weights, destination / "lstm_state_dict.pt")
    rows, events, thresholds = [], [], {}
    exports = {y: {} for y in (2017, 2018)}
    for j, target in enumerate(selected):
        head = target.removesuffix("_target")
        val = labels[2017][anchors[2017], j]
        known = np.isfinite(val)
        tau = select_threshold(val[known], scores[2017][known, j])
        if tau is None:
            raise ValueError(f"No validation threshold: {head}")
        thresholds[head] = float(tau)
        for year in (2017, 2018):
            indices = anchors[year]
            y = labels[year][indices, j]
            p = scores[year][:, j]
            valid = np.isfinite(y)
            report = metrics(y[valid], p[valid], tau)
            n, pos = int(valid.sum()), int((y == 1).sum())
            denom = n + pos
            tn, fp = report.get("tn"), report.get("fp")
            report.update(
                always_positive_f1=2 * pos / denom if denom else None,
                false_alarm_rate=fp / (tn + fp) if tn is not None and tn + fp else None,
                positive_rate=pos / n if n else None,
            )
            rows.append(dict(head=head, year=year, **report))
            prediction = (p >= tau).astype(np.int8)
            exports[year][f"{head}_target"] = y
            exports[year][f"{head}_score"] = p
            exports[year][f"{head}_prediction"] = prediction
            if head.startswith("onset_"):
                _, horizon, fault = head.split("_", 2)
                col = (
                    "binary_target" if fault == "ANY_FAULT" else f"multi_{fault}_target"
                )
                status = full[year][col]
                alarms = pd.Series(
                    prediction.astype(float), index=frames[year].index[indices]
                ).where(valid)
                events.append(
                    dict(
                        head=head,
                        year=year,
                        **event_report(
                            status, full[year].Op_Mask, alarms, int(horizon)
                        ),
                    )
                )
    for year in (2017, 2018):
        pd.DataFrame(exports[year], index=frames[year].index[anchors[year]]).to_csv(
            destination / f"forecast_{year}.csv", index_label="TIMESTAMP"
        )
    report = pd.DataFrame(rows)
    event_table = pd.DataFrame(
        events,
        columns=[
            "head",
            "year",
            "confirmed_events",
            "detected_events",
            "early_detection_rate",
            "mean_lead_minutes",
            "median_lead_minutes",
        ],
    )
    report.to_csv(destination / "metrics.csv", index=False)
    event_table.to_csv(destination / "event_metrics.csv", index=False)
    (destination / "config.json").write_text(
        json.dumps(
            {
                "handoff": str(handoff),
                "feature_source": str(features),
                "upstream_config": manifest,
                "train_year": 2016,
                "validation_year": 2017,
                "test_year": 2018,
                "window_minutes": seq_len,
                "train_stride": train_stride,
                "windows": {str(y): len(a) for y, a in anchors.items()},
                "hidden": hidden,
                "epochs_max": epochs,
                "batch_size": batch_size,
                "seed": seed,
                "device": actual_device,
                "heads": selected,
                "thresholds": thresholds,
                "preprocessing": prep,
                "hmm": "three-state single diagonal Gaussian; forward filtering",
                "target_policy": (
                    "Stage 2 coverage-qualified within (t,t+h] occurrence/onset; "
                    "not exact-horizon state"
                ),
                "status": "developmental baseline; Stage 1 residuals remain in-sample",
            },
            indent=2,
            allow_nan=False,
        )
    )
    (destination / "COMPLETE").write_text(
        "PV-FF developmental baseline complete. Inspect target_support.csv."
    )
    return support, report, event_table, history
