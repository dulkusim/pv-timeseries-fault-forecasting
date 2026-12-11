"""Diagnostic-only coverage sweep; no model fitting or test-driven selection."""

import pandas as pd

from .classification import binary_target
from .config import TEST_YEAR, TRAIN_YEARS, VALIDATION_YEAR
from .fault_events import (
    fault_state,
    future_evidence,
    observed_events,
    qualified_target,
)
from .multilabel import targets


def analyze(frames, thresholds=(1.0, 0.95, 0.9, 0.8, 0.7), horizons=(60, 360, 1440)):
    rows, events, states = [], [], []
    for years in (TRAIN_YEARS, (VALIDATION_YEAR,), (TEST_YEAR,)):
        frame = pd.concat([frames[y] for y in years])
        op = frame["Op_Mask"]
        eligible = op.eq(1) & frame["prediction_available"].eq(True)
        truth = targets(frame)
        truth["ANY_FAULT"] = binary_target(frame)
        for fault in truth:
            s = truth[fault]
            event = observed_events(s, op).assign(fault=fault)
            events.append(event)
            state = fault_state(s, op)
            for year in years:
                mask = frame.index.year == year
                for k in (0, 1, 2):
                    states.append(
                        {
                            "year": year,
                            "fault": fault,
                            "state": k,
                            "count": int((mask & state.eq(k)).sum()),
                            "selected": int((mask & eligible & state.eq(k)).sum()),
                        }
                    )
            for h in horizons:
                evidence = future_evidence(s, op, h)
                for mode in ("occurrence", "onset"):
                    for cut in thresholds:
                        target = qualified_target(evidence, s, op, cut, mode)
                        for year in years:
                            anchor = (frame.index.year == year) & eligible
                            if mode == "onset":
                                anchor &= s.eq(0)
                            n = int(anchor.sum())
                            pos = int((anchor & target.eq(1)).sum())
                            neg = int((anchor & target.eq(0)).sum())
                            rows.append(
                                {
                                    "year": year,
                                    "fault": fault,
                                    "mode": mode,
                                    "horizon_min": h,
                                    "min_coverage": cut,
                                    "anchors": n,
                                    "positive": pos,
                                    "negative": neg,
                                    "unknown": n - pos - neg,
                                    "retained_rate": (pos + neg) / n if n else None,
                                    "positive_rate": pos / (pos + neg)
                                    if pos + neg
                                    else None,
                                    "always_positive_f1": 2 * pos / (2 * pos + neg)
                                    if pos + neg
                                    else None,
                                    "gap_anchors": int(
                                        (anchor & evidence["missing"].gt(0)).sum()
                                    ),
                                    "boundary_anchors": int(
                                        (anchor & ~evidence["full"]).sum()
                                    ),
                                    "mean_coverage": evidence.loc[
                                        anchor, "coverage"
                                    ].mean(),
                                }
                            )
    return (
        pd.DataFrame(rows),
        pd.concat(events, ignore_index=True),
        pd.DataFrame(states),
    )
