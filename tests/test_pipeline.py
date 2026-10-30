"""Checks for the steps that would change results without raising an error."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edforecast import data, features as F
from edforecast.evaluate import Design, Method, block_bootstrap, score, seasonal_naive_scale, split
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
    df = pd.DataFrame({"hospital": "A", "month": pd.date_range("2022-01", periods=4, freq="MS"), "x": [10.0, 25, 25, 20]})
    assert data.ytd_to_monthly(df, ["x"]).x.isna().tolist() == [False, False, True, True]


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
    inputs = sorted({c for t in TARGETS for c in F.history(t, LAGS) + F.indicator_columns(INDICATORS) + F.sequence(t, INDICATORS, 12)} | {f"{t}_level" for t in TARGETS})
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
    assert score(test, "Same month last year", scale)["MASE"] == pytest.approx(1)


def test_bootstrap_interval_is_zero_for_the_reference_itself():
    rng = np.random.default_rng(0)
    P = pd.DataFrame({"month": np.repeat(pd.date_range("2023-01", periods=24, freq="MS"), 3), "actual": rng.uniform(90, 110, 72)})
    P["Three-month mean"] = P.actual + rng.normal(0, 5, 72)
    ci = block_bootstrap(P, ["Three-month mean"], reps=50, block=3, seed=1).iloc[0]
    assert ci.MAE_minus_reference_low == ci.MAE_minus_reference_high == 0


def test_crosswalk_rejects_unknown_names(panel):
    portal = data.read_portal(RAW)
    wrong = pd.DataFrame({"hospital": ["X"], "name_from_2024": ["Not a hospital"]})
    with pytest.raises(ValueError, match="not in the portal"):
        data.apply_crosswalk(portal, wrong)
