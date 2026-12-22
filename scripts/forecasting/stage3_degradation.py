"""Stage 3 PV-DA: energy-weighted temperature-corrected PR, STL, RS and RUL scenario."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = (2015, 2016, 2017, 2018)
ACTUAL = "InvPAC_kW_Avg"
EXPECTED = "P_expected_AC_kW"
DRIFT = (
    "POA_fused",
    "module_temp",
    "InvVDCin_Avg",
    "InvIDCin_Avg",
    "InvPDC_kW_Avg",
    ACTUAL,
)


def aggregate_year(frame, year, min_minutes=60, coverage=0.8):
    """Daily energy-weighted PR; invalid minutes and non-operating time excluded."""
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or not frame.index.is_monotonic_increasing
        or not frame.index.is_unique
        or not (frame.index.year == year).all()
    ):
        raise ValueError(f"Invalid annual index: {year}")
    if not 0 < coverage <= 1 or min_minutes < 1:
        raise ValueError("Invalid daily support policy")
    candidate = frame.Op_Mask.eq(1) & frame.PR_evaluable.eq(1)
    valid = (
        candidate
        & np.isfinite(frame[ACTUAL])
        & np.isfinite(frame[EXPECTED])
        & frame[ACTUAL].ge(0)
        & frame[EXPECTED].gt(0)
    )
    # Remove timezone while preserving the original local date for aggregation.
    dates = frame.index.tz_localize(None).normalize()
    day = (
        pd.DataFrame(
            {
                "eligible_minutes": candidate.to_numpy(dtype=int),
                "valid_minutes": valid.to_numpy(dtype=int),
                "actual_kwh": frame[ACTUAL].where(valid).to_numpy() / 60,
                "expected_kwh": frame[EXPECTED].where(valid).to_numpy() / 60,
            },
            index=dates,
        )
        .groupby(level=0)
        .sum(min_count=1)
    )
    grid = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    day = day.reindex(grid)
    day["coverage"] = day.valid_minutes / day.eligible_minutes.replace(0, np.nan)
    day["accepted"] = (
        day.valid_minutes.ge(min_minutes)
        & day.coverage.ge(coverage)
        & day.expected_kwh.gt(0)
    )
    day["pr"] = (day.actual_kwh / day.expected_kwh).where(day.accepted)
    actual = day.actual_kwh.where(day.accepted)
    expected = day.expected_kwh.where(day.accepted)
    # The rolling PR is recomputed across year boundaries in run().
    day["accepted_actual_kwh"] = actual
    day["accepted_expected_kwh"] = expected
    return day, valid


def monthly_pr(daily, min_days=10):
    monthly = (
        daily[["accepted_actual_kwh", "accepted_expected_kwh"]]
        .resample("MS")
        .sum(min_count=1)
    )
    monthly["valid_days"] = daily.accepted.astype(int).resample("MS").sum()
    monthly["pr"] = (monthly.accepted_actual_kwh / monthly.accepted_expected_kwh).where(
        monthly.valid_days.ge(min_days) & monthly.accepted_expected_kwh.gt(0)
    )
    return monthly


def correlation_matrix(frame, mask, min_rows=1000):
    data = frame.loc[mask, list(DRIFT)].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < min_rows:
        return None, len(data)
    corr = data.corr().to_numpy()
    return (corr if np.isfinite(corr).all() else None), len(data)


def fill_single_internal_gap(pr):
    """Only isolated internal missing months can be interpolated for STL."""
    values = pr.copy()
    missing = pr.isna()
    isolated = (
        missing
        & ~missing.shift(1, fill_value=True)
        & ~missing.shift(-1, fill_value=True)
    )
    values.loc[isolated] = (pr.shift(1) + pr.shift(-1)).loc[isolated] / 2
    if values.isna().any():
        gaps = values.index[values.isna()].strftime("%Y-%m").tolist()
        raise ValueError(f"STL cannot bridge unsupported monthly gaps: {gaps}")
    return values, isolated


def stl_fit(pr):
    from statsmodels.tsa.seasonal import STL

    if len(pr) < 24:
        raise ValueError("At least two years of monthly PR are needed for seasonal STL")
    series, interpolated = fill_single_internal_gap(pr)
    fitted = STL(series, period=12, robust=True).fit()
    return pd.DataFrame(
        {
            "observed_pr": pr,
            "stl_input_pr": series,
            "interpolated": interpolated,
            "trend_pr": fitted.trend,
            "seasonal_pr": fitted.seasonal,
            "residual_pr": fitted.resid,
        },
        index=pr.index,
    )


def fit_trend(decomposition, baseline, cutoff, threshold=0.8):
    """Linear RS slope with HAC interval and conditional threshold crossing."""
    import statsmodels.api as sm

    if baseline <= 0 or not 0 < threshold < 1:
        raise ValueError("Invalid RS reference or threshold")
    rs = decomposition.trend_pr / baseline
    t = np.arange(len(rs), dtype=float)
    # STL is fitted to the entire as-of history; no future beyond its cutoff.
    fit = sm.OLS(rs.to_numpy(), sm.add_constant(t)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3}
    )
    intercept, slope = [float(x) for x in fit.params]
    ci = np.asarray(fit.conf_int(alpha=0.05))[1] * 1200
    current = float(rs.iloc[-1])
    if current <= threshold:
        rul_months, rul_status = 0.0, "threshold_already_reached"
    elif slope < 0:
        rul_months = (current - threshold) / -slope
        rul_status = "conditional_linear_extrapolation"
    else:
        rul_months, rul_status = None, "no_declining_trend"
    summary = {
        "as_of_year": cutoff,
        "months": len(rs),
        "baseline_pr": float(baseline),
        "current_rs": current,
        "slope_rs_percent_per_year": slope * 1200,
        "degradation_percent_per_year": -slope * 1200,
        "slope_ci95_low_percent_per_year": float(ci[0]),
        "slope_ci95_high_percent_per_year": float(ci[1]),
        "trend_r2": float(fit.rsquared) if np.isfinite(fit.rsquared) else None,
        "rul_threshold_rs": threshold,
        "rul_months": rul_months,
        "rul_years": rul_months / 12 if rul_months is not None else None,
        "rul_status": rul_status,
    }
    return rs, intercept, slope, summary


def next_year_forecast(decomp, baseline, monthly, cutoff, intercept, slope):
    """Forecast normalized PR for the next year without future STL decomposition."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    future = monthly.loc[monthly.index.year == cutoff + 1, "pr"]
    if len(future) != 12:
        raise ValueError("Expected 12 months in the next evaluation year")
    seasonal = decomp.seasonal_pr.groupby(decomp.index.month).mean()
    t = np.arange(len(decomp), len(decomp) + len(future))
    trend = baseline * (intercept + slope * t)
    pred = trend + seasonal.reindex(future.index.month).to_numpy()
    result = pd.DataFrame(
        {
            "observed_pr": future,
            "predicted_pr": pred,
            "predicted_trend_pr": trend,
            "as_of_year": cutoff,
        },
        index=future.index,
    )
    valid = result.observed_pr.notna()
    a, b = result.loc[valid, "observed_pr"], result.loc[valid, "predicted_pr"]
    report = {
        "fit_through": cutoff,
        "evaluation_year": cutoff + 1,
        "months": int(valid.sum()),
        "mae_pr": float(mean_absolute_error(a, b)) if len(a) else None,
        "rmse_pr": float(np.sqrt(mean_squared_error(a, b))) if len(a) else None,
        "r2_pr": float(r2_score(a, b)) if len(a) > 1 and a.nunique() > 1 else None,
    }
    return result, report


def run(
    data_root,
    destination,
    *,
    site="canopy",
    threshold=0.8,
    min_minutes=60,
    coverage=0.8,
    min_days=10,
):
    """Describe 2015–18 degradation and perform separate as-of annual forecasts."""
    data_root, destination = Path(data_root), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a fresh run directory: {destination}")
    if site not in ("canopy", "ground"):
        raise ValueError("Unsupported site")
    columns = list(
        dict.fromkeys(
            [
                "TIMESTAMP",
                "Op_Mask",
                "PR_evaluable",
                ACTUAL,
                EXPECTED,
                *DRIFT,
            ]
        )
    )
    days, drift_rows = [], []
    reference = None
    for year in YEARS:
        path = data_root / f"{site}_{year}.csv"
        frame = pd.read_csv(
            path, usecols=columns, index_col="TIMESTAMP", parse_dates=True
        )
        day, mask = aggregate_year(frame, year, min_minutes, coverage)
        days.append(day)
        if year == 2015:
            reference, n = correlation_matrix(frame, mask)
            if reference is None:
                raise ValueError("2015 correlation baseline unavailable")
            print("Correlation baseline minutes:", n)
        for month in range(1, 13):
            corr, n = correlation_matrix(frame, mask & (frame.index.month == month))
            drift_rows.append(
                {
                    "month": pd.Timestamp(year, month, 1),
                    "complete_minutes": n,
                    "correlation_drift": (
                        float(np.linalg.norm(corr - reference, ord="fro"))
                        if corr is not None
                        else np.nan
                    ),
                }
            )
        print(f"{year}: {int(day.accepted.sum())}/{len(day)} accepted days")
    daily = pd.concat(days)
    daily["pr_rolling30"] = (
        daily.accepted_actual_kwh.rolling(30, min_periods=15).sum()
        / daily.accepted_expected_kwh.rolling(30, min_periods=15).sum()
    )
    monthly = monthly_pr(daily, min_days)
    # Baseline from 2015's STL trend estimated using only 2015–16 data.
    train = stl_fit(monthly.loc[monthly.index.year <= 2016, "pr"])
    baseline = float(train.loc[train.index.year == 2015, "trend_pr"].median())
    outputs, summaries, forecasts, errors = [], [], [], []
    for cutoff in (2016, 2017, 2018):
        decomp = (
            train.copy()
            if cutoff == 2016
            else stl_fit(monthly.loc[monthly.index.year <= cutoff, "pr"])
        )
        rs, intercept, slope, report = fit_trend(decomp, baseline, cutoff, threshold)
        decomp["reliability_score"] = rs
        decomp["as_of_year"] = cutoff
        summaries.append(report)
        outputs.append(decomp)
        if cutoff < 2018:
            forecast, error = next_year_forecast(
                decomp, baseline, monthly, cutoff, intercept, slope
            )
            forecasts.append(forecast)
            errors.append(error)
    history = pd.concat(outputs)
    drift = pd.DataFrame(drift_rows).set_index("month")
    retrospective = outputs[-1].join(monthly[["valid_days"]]).join(drift)
    summary = pd.DataFrame(summaries)
    forecast_metrics = pd.DataFrame(errors)
    destination.mkdir(parents=True)
    daily.to_csv(destination / "daily_pr.csv", index_label="date")
    monthly.to_csv(destination / "monthly_pr.csv", index_label="month")
    retrospective.to_csv(destination / "degradation_curve.csv", index_label="month")
    history.to_csv(destination / "as_of_curves.csv", index_label="month")
    drift.to_csv(destination / "correlation_drift.csv", index_label="month")
    pd.DataFrame(reference, index=DRIFT, columns=DRIFT).to_csv(
        destination / "correlation_baseline_2015.csv"
    )
    summary.to_csv(destination / "degradation_summary.csv", index=False)
    pd.concat(forecasts).to_csv(destination / "pr_forecasts.csv", index_label="month")
    forecast_metrics.to_csv(destination / "pr_forecast_metrics.csv", index=False)
    (destination / "config.json").write_text(
        json.dumps(
            {
                "data_root": str(data_root),
                "site": site,
                "years": YEARS,
                "daily_min_minutes": min_minutes,
                "daily_coverage": coverage,
                "monthly_min_days": min_days,
                "pr": (
                    "sum measured AC energy / sum temperature/irradiance-corrected "
                    "expected AC energy"
                ),
                "stl": (
                    "calendar monthly weighted PR, seasonal period 12, robust; "
                    "isolated missing months only"
                ),
                "baseline": "median 2015 trend from fit through 2016",
                "baseline_pr": baseline,
                "drift_signals": DRIFT,
                "drift_baseline": "2015 operating PR-evaluable complete cases",
                "rul_threshold": threshold,
                "rul_policy": (
                    "conditional linear RS threshold crossing; "
                    "not measured component life"
                ),
                "acute_faults": (
                    "retained in evaluable data; system performance proxy, "
                    "not isolated physical aging"
                ),
                "trend_ci": (
                    "approximate HAC on smoothed monthly trend; "
                    "not full decomposition uncertainty"
                ),
            },
            indent=2,
            allow_nan=False,
        )
    )
    (destination / "COMPLETE").write_text(
        "PV-DA developmental baseline complete; no observed end-of-life ground truth."
    )
    return retrospective, summary, forecast_metrics
