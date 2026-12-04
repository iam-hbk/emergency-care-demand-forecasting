"""Checks for the steps that would change results without raising an error."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edforecast import data, features as F
from edforecast.evaluate import Design, Method, baselines, block_bootstrap, score, seasonal_naive_scale, split
from edforecast.explain import Explained, Settings, lime_values, shap_values
from edforecast.models import Forecaster

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
TARGETS = ["emergency_cases", "all_attendances"]
INDICATORS = ["patient_days", "consultations", "discharges", "beds", "occupancy"]
LAGS = [1, 2, 3, 12]


@pytest.fixture(scope="module")
def panel():
    return data.build_panel(RAW, ROOT / "data/crosswalk.csv", "2025-12", 130)


def running_totals(monthly: list[float], start="2021-11") -> pd.DataFrame:
    months = pd.date_range(start, periods=len(monthly), freq="MS")
    df = pd.DataFrame({"hospital": "A", "month": months, "x": monthly})
    df["x"] = df.groupby(df.month.dt.year).x.cumsum()
    return df


def test_running_totals_become_monthly_counts_and_restart_in_january():
    monthly = data.ytd_to_monthly(running_totals([10, 20, 30, 40, 50]), ["x"]).x
    # November has no October to subtract
    assert monthly.isna().tolist() == [True, False, False, False, False]
    assert monthly[1:].tolist() == [20, 30, 40, 50]


def test_missing_month_is_not_merged_into_the_next():
    df = data.complete_grid(running_totals([10, 20, 30, 40, 50]).drop(index=3), "2022-03")
    assert data.ytd_to_monthly(df, ["x"]).x.isna().tolist() == [True, False, False, True, True]


def test_revised_or_stalled_running_total_becomes_missing():
    df = pd.DataFrame({"hospital": "A", "month": pd.date_range("2022-01", periods=5, freq="MS"), "x": [10.0, 20, 35, 35, 30]})
    # April stalls and May falls; March, beside the stall, goes with them, and January and February stay
    assert data.ytd_to_monthly(df, ["x"]).x.isna().tolist() == [False, False, True, True, True]


def test_month_that_absorbs_a_stalled_month_becomes_missing():
    # March is not updated and April carries both months: 10, 10, 0, 20, 10 after differencing
    df = pd.DataFrame({"hospital": "A", "month": pd.date_range("2022-01", periods=5, freq="MS"), "x": [10.0, 20, 20, 40, 50]})
    monthly = data.ytd_to_monthly(df, ["x"]).x
    assert monthly.isna().tolist() == [False, True, True, True, False]
    assert monthly.iloc[[0, 4]].tolist() == [10, 10]


def test_fault_in_december_leaves_the_next_january_alone():
    df = pd.DataFrame({"hospital": "A", "month": pd.date_range("2021-10", periods=5, freq="MS"), "x": [100.0, 110, 110, 12, 25]})
    # the running total restarts in January, so a stalled December says nothing about it
    assert data.ytd_to_monthly(df, ["x"]).x.isna().tolist() == [True, True, True, False, False]


def test_snapshot_matches_checksums():
    assert set(data.verify(RAW)) == {f"{n}.csv" for n in data.DATASETS}


def test_changed_file_fails_checksum(tmp_path):
    shutil.copytree(RAW, tmp_path / "raw")
    with open(tmp_path / "raw/emergency_by_type.csv", "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        data.verify(tmp_path / "raw")


def test_panel_has_35_hospitals_and_no_gaps_in_the_grid(panel):
    assert panel.hospital.nunique() == 35
    assert panel.groupby("hospital").month.count().eq(156).all()


def test_features_use_only_earlier_months(panel):
    """Scramble every value from the cut-off month on; features at the cut-off must not move."""
    cut = pd.Timestamp("2024-06-01")
    before = F.add_features(panel, TARGETS, LAGS, INDICATORS, 12)
    scrambled = panel.copy()
    later = scrambled.month >= cut
    rng = np.random.default_rng(0)
    for c in data.FLOWS + ["beds", "occupancy"]:
        scrambled.loc[later, c] *= rng.uniform(0.5, 1.5, later.sum())
    after = F.add_features(scrambled, TARGETS, LAGS, INDICATORS, 12)
    inputs = sorted({c for t in TARGETS for daily in (False, True)
                     for c in F.history(t, LAGS, daily) + F.indicator_columns(INDICATORS, daily) + F.sequence(t, INDICATORS, 12, daily)}
                    | {f"{t}{form}_level" for t in TARGETS for form in ("", "_daily")})
    at = before.month <= cut
    pd.testing.assert_frame_equal(before.loc[at, inputs], after.loc[at, inputs])


def test_training_rows_end_before_the_forecast_month(panel):
    d = F.add_features(panel, TARGETS, LAGS, INDICATORS, 12)
    design = Design("emergency_cases", LAGS, INDICATORS, 12, 1, 1, 24)
    month = pd.Timestamp("2023-05-01")
    train, test = split(d, month, design)
    assert train.month.max() < month and (test.month == month).all() and len(test) > 30


@pytest.mark.parametrize("family, params", [
    ("Random forest", {"max_depth": 4, "min_samples_leaf": 5, "max_features": 0.8}),
    ("Gradient boosting", {"learning_rate": 0.1, "max_iter": 50, "max_depth": 3, "min_samples_leaf": 20, "l2_regularization": 0.1}),
    ("LSTM", {"hidden": 8, "epochs": 20, "lr": 0.01, "weight_decay": 1e-4}),
])
def test_same_seed_same_forecast(panel, family, params):
    d = F.add_features(panel, TARGETS, LAGS, INDICATORS, 12)
    design = Design("emergency_cases", LAGS, INDICATORS, 12, 7, 1, 24)
    train, test = split(d, pd.Timestamp("2023-01-01"), design)
    inputs = design.inputs(Method(family, family))
    first, second = (Forecaster(family, params, inputs, design.target, 7).fit(train).predict(test) for _ in range(2))
    np.testing.assert_array_equal(first, second)


def test_mase_of_seasonal_naive_on_a_repeating_year_is_one():
    months = pd.date_range("2014-01", "2023-12", freq="MS")
    noise = np.tile(np.arange(12), len(months) // 12)
    panel = pd.DataFrame({"hospital": "A", "month": months, "y": 100 + noise + 5 * (months.year - 2014)})
    scale = seasonal_naive_scale(panel, "y", ("2015-01", "2022-12"))
    assert scale["A"] == pytest.approx(5)
    test = panel[panel.month.dt.year == 2023].assign(actual=lambda p: p.y)
    test["Same month last year"] = test.actual - 5
    test["Three-month mean"] = test.actual
    assert score(test, "Same month last year", scale, "Three-month mean")["MASE"] == pytest.approx(1)


def test_bootstrap_interval_is_zero_for_the_reference_itself():
    rng = np.random.default_rng(0)
    P = pd.DataFrame({"month": np.repeat(pd.date_range("2023-01", periods=24, freq="MS"), 3), "actual": rng.uniform(90, 110, 72)})
    P["Three-month mean"] = P.actual + rng.normal(0, 5, 72)
    ci = block_bootstrap(P, ["Three-month mean"], reps=50, block=3, seed=1, reference="Three-month mean").iloc[0]
    assert ci.MAE_minus_reference_low == ci.MAE_minus_reference_high == 0


def test_crosswalk_rejects_unknown_names(panel):
    portal = data.read_portal(RAW)
    wrong = pd.DataFrame({"hospital": ["X"], "name_from_2024": ["Not a hospital"]})
    with pytest.raises(ValueError, match="not in the portal"):
        data.apply_crosswalk(portal, wrong)


def test_day_adjusted_benchmark_carries_the_daily_rate_forward():
    test = pd.DataFrame({"month": [pd.Timestamp("2023-03-01")], "days": [31], "y_level": [1.0],
                         "y_lag_1": [2800.0], "y_lag_2": [3100.0], "y_lag_3": [3100.0], "y_lag_12": [3000.0]})
    b = baselines(test, "y").iloc[0]
    assert b["Last month"] == 2800
    assert b["Last month, day-adjusted"] == pytest.approx(3100)
    assert b["Three-month mean, day-adjusted"] == pytest.approx(3100)


def test_daily_rate_inputs_do_not_move_with_the_length_of_the_month():
    """A hospital that sees 100 patients every day has monthly totals that follow the calendar and daily-rate inputs that stay at 1."""
    months = pd.date_range("2020-01", "2023-12", freq="MS")
    panel = pd.DataFrame({"hospital": "A", "month": months, "days": months.days_in_month, "y": 100.0 * months.days_in_month})
    d = F.add_features(panel, ["y"], LAGS, [], 12).dropna(subset=["y_daily_lag_12"])
    np.testing.assert_allclose(d[["y_daily_lag_1", "y_daily_lag_12"]], 1)
    assert d.y_lag_1.std() > 0.01
    march = d[d.month == "2023-03-01"]
    model = Forecaster("Linear regression", {}, F.history("y", LAGS, daily=True), "y", 1, daily=True).fit(d[d.month < "2023-03-01"])
    assert model.predict(march)[0] == pytest.approx(3100)


EXPLAINED = [
    ("Linear regression", {}, False),
    ("Ridge regression", {"alpha": 1.0}, True),
    ("Poisson GLM", {"alpha": 0.01}, False),
    ("Gradient boosting", {"learning_rate": 0.1, "max_iter": 50, "max_depth": 3, "min_samples_leaf": 20, "l2_regularization": 0.1}, True),
    ("LSTM", {"hidden": 8, "epochs": 20, "lr": 0.01, "weight_decay": 1e-4}, False),
]


def explained(panel, family, params, daily):
    d = F.add_features(panel, TARGETS, LAGS, INDICATORS, 12)
    design = Design("emergency_cases", LAGS, INDICATORS, 12, 7, 1, 24)
    train, test = split(d, pd.Timestamp("2023-01-01"), design)
    inputs = design.inputs(Method(family, family, daily=daily))
    models = [Forecaster(family, params, inputs, design.target, 7 + k, daily=daily).fit(train) for k in range(2 if family == "LSTM" else 1)]
    return Explained(family, models), models, train, test


@pytest.mark.parametrize("family, params, daily", EXPLAINED)
def test_shap_values_add_up_to_the_forecast(panel, family, params, daily):
    e, models, train, test = explained(panel, family, params, daily)
    sh = shap_values(e, train, test, Settings(20, 3, 300), seed=11)
    total = sh.groupby("hospital", sort=False).shap.sum().to_numpy() + sh.base.iloc[0]
    forecast = np.mean([m.predict_scaled(test) for m in models], axis=0)
    np.testing.assert_allclose(total, forecast, atol=1e-5)


@pytest.mark.parametrize("family, params, daily", EXPLAINED[2:])
def test_same_seed_same_explanation(panel, family, params, daily):
    e, _, train, test = explained(panel, family, params, daily)
    rows = test.head(4)
    first, second = ((shap_values(e, train, rows, Settings(20, 3, 300), seed=11).shap.to_numpy(), lime_values(e, train, rows, Settings(20, 3, 300), seed=11)[0].effect.to_numpy()) for _ in range(2))
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_lime_recovers_a_linear_model(panel):
    """A linear model is its own local line, so LIME's effects must match its SHAP values."""
    e, _, train, test = explained(panel, "Linear regression", {}, False)
    rows = test.head(6)
    sh = shap_values(e, train, rows, Settings(20, 3, 2000), seed=11)
    lime, fit = lime_values(e, train, rows, Settings(20, 3, 2000), seed=11)
    assert np.corrcoef(sh.shap, lime.effect)[0, 1] > 0.99 and fit.r2.min() > 0.99
