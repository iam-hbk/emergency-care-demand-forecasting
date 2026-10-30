"""Model inputs. Every feature in the row for month t is known before month t starts."""
import numpy as np
import pandas as pd

CALENDAR = ["month_sin", "month_cos", "days_in_month"]
SCALE_WINDOW = 12
# with 12 required, one missing month would remove that hospital for the next 12 months
SCALE_MIN_MONTHS = 9
SEQUENCE_GAP_LIMIT = 3


def _trailing_mean(groups, column: str) -> pd.Series:
    return groups[column].transform(lambda s: s.shift(1).rolling(SCALE_WINDOW, min_periods=SCALE_MIN_MONTHS).mean())


def add_features(panel: pd.DataFrame, targets: list[str], lags: list[int], indicators: list[str], window: int) -> pd.DataFrame:
    """Scale-free features, so one model can learn from hospitals of very different size.

    Each count is divided by its own mean over the 12 months before t (the "level",
    from at least 9 of them), and models predict target / level. Assumes a complete
    month grid per hospital, so shift(k) is always k months back.
    """
    d = panel.sort_values(["hospital", "month"]).reset_index(drop=True)
    g = d.groupby("hospital")
    for t in targets:
        d[f"{t}_level"] = _trailing_mean(g, t)
        d[f"{t}_scaled"] = d[t] / d[f"{t}_level"]
        for lag in lags:
            d[f"{t}_lag_{lag}"] = g[t].shift(lag) / d[f"{t}_level"]
    for c in indicators:
        d[f"{c}_lag_1"] = g[c].shift(1) if c == "occupancy" else g[c].shift(1) / _trailing_mean(g, c)
    d["month_sin"] = np.sin(2 * np.pi * d.month.dt.month / 12)
    d["month_cos"] = np.cos(2 * np.pi * d.month.dt.month / 12)
    d["days_in_month"] = d.days / 31
    windows = {}
    for t in targets:
        for c in sequence_columns(t, indicators):
            # a short reporting gap inside an LSTM window is bridged with the last value known at the time
            filled = d.groupby("hospital")[c].ffill(limit=SEQUENCE_GAP_LIMIT).groupby(d.hospital)
            for k in range(window):
                windows[f"{c}_back_{k}"] = filled.shift(k)
    return pd.concat([d, pd.DataFrame(windows)], axis=1)


def history(target: str, lags: list[int]) -> list[str]:
    return [f"{target}_lag_{lag}" for lag in lags] + CALENDAR


def indicator_columns(indicators: list[str]) -> list[str]:
    return [f"{c}_lag_1" for c in indicators]


def sequence_columns(target: str, indicators: list[str]) -> list[str]:
    return [f"{target}_lag_1"] + indicator_columns(indicators)


def sequence(target: str, indicators: list[str], window: int) -> list[str]:
    """LSTM input, oldest month first. Row t holds the lag-1 values of rows t-window+1 to t."""
    return [f"{c}_back_{k}" for k in reversed(range(window)) for c in sequence_columns(target, indicators)]


def usable_indicators(d: pd.DataFrame, target: str, indicators: list[str], from_year: int, max_missing: float) -> tuple[list[str], dict[str, float]]:
    """Keep an indicator only if requiring it loses at most max_missing of the rows the models could otherwise use."""
    rows = d[(d.month.dt.year >= from_year) & d[f"{target}_lag_12"].notna()]
    missing = {c: float(rows[f"{c}_lag_1"].isna().mean()) for c in indicators}
    return [c for c in indicators if missing[c] <= max_missing], missing


LABELS = {
    "patient_days_lag_1": "patient days",
    "consultations_lag_1": "outpatient consultations",
    "discharges_lag_1": "discharges",
    "beds_lag_1": "beds",
    "occupancy_lag_1": "bed occupancy",
    "month_sin": "month of year (sine)",
    "month_cos": "month of year (cosine)",
    "days_in_month": "days in month",
}


def label(feature: str) -> str:
    if feature in LABELS:
        return LABELS[feature]
    if "_lag_" in feature:
        series, lag = feature.rsplit("_lag_", 1)
        return f"{series.replace('_', ' ')}, {lag} month{'s' if lag != '1' else ''} before"
    return feature
