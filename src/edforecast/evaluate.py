"""Rolling-origin forecasts, error measures and the block bootstrap."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import features as F
from .explain import Explained, Settings, lime_values, shap_values
from .models import TREES, Forecaster

DAY_ADJUSTED = ["Last month, day-adjusted", "Three-month mean, day-adjusted"]
BASELINES = ["Last month", "Three-month mean", "Same month last year", *DAY_ADJUSTED]
DAILY = ", daily rate"


@dataclass(frozen=True)
class Method:
    name: str
    family: str
    history_only: bool = False
    local: bool = False
    without: str | None = None
    daily: bool = False

    @property
    def settings(self) -> str:
        """Whose tuned settings the method uses: daily-rate models are tuned on their own."""
        return f"{self.family}{DAILY}" if self.daily else self.family


def methods(indicators: list[str]) -> tuple[list[Method], list[Method]]:
    families = ("Linear regression", "Ridge regression", "Poisson GLM", "Random forest", "Gradient boosting", "LSTM")
    main = [Method(f, f) for f in families] + [Method(f + DAILY, f, daily=True) for f in families]
    main += [Method("Local linear regression", "Linear regression", local=True), Method("Local gradient boosting", "Gradient boosting", local=True)]
    ablation = []
    for family in ("Linear regression", "Random forest", "Gradient boosting"):
        ablation.append(Method(f"{family}, history only", family, history_only=True))
        ablation += [Method(f"{family}, without {F.LABELS[f'{c}_lag_1']}", family, without=c) for c in indicators]
    return main, ablation


@dataclass(frozen=True)
class Design:
    target: str
    lags: list[int]
    indicators: list[str]
    window: int
    seed: int
    lstm_seeds: int
    local_min_months: int

    def inputs(self, m: Method) -> list[str]:
        if m.family == "LSTM":
            return F.sequence(self.target, self.indicators, self.window, m.daily) + F.CALENDAR
        if m.history_only:
            return F.history(self.target, self.lags)
        kept = [c for c in self.indicators if c != m.without]
        return F.history(self.target, self.lags, m.daily) + F.indicator_columns(kept, m.daily)

    def required(self) -> list[str]:
        """Rows need every model's inputs, so all methods are trained and scored on the same hospital-months."""
        both = [c for daily in (False, True) for c in F.history(self.target, self.lags, daily) + F.indicator_columns(self.indicators, daily) + F.sequence(self.target, self.indicators, self.window, daily)]
        return list(dict.fromkeys(both)) + [self.target]


def split(d: pd.DataFrame, month: pd.Timestamp, design: Design) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = d.dropna(subset=design.required())
    return usable[usable.month < month], usable[usable.month == month]


def baselines(test: pd.DataFrame, target: str) -> pd.DataFrame:
    """Simple rules. The day-adjusted ones carry the daily rate forward, so a 31-day month is not forecast from a 28-day one as if equal."""
    level = test[f"{target}_level"]
    lag = {k: test[f"{target}_lag_{k}"] * level for k in (1, 2, 3, 12)}
    daily = {k: lag[k] / (test.month - pd.DateOffset(months=k)).dt.days_in_month for k in (1, 2, 3)}
    return pd.DataFrame({"Last month": lag[1], "Three-month mean": (lag[1] + lag[2] + lag[3]) / 3, "Same month last year": lag[12],
                         "Last month, day-adjusted": daily[1] * test.days,
                         "Three-month mean, day-adjusted": (daily[1] + daily[2] + daily[3]) / 3 * test.days})


def choose_reference(d: pd.DataFrame, design: Design, months: list[pd.Timestamp]) -> tuple[str, dict[str, float]]:
    """The benchmark every model is compared with: the simple rule with the lowest MAE in the development months.

    Chosen the same way as the model settings, so the evaluation years play no part in it.
    """
    test = pd.concat([split(d, m, design)[1] for m in months])
    mae = {name: float((b - test[design.target]).abs().mean()) for name, b in baselines(test, design.target).items()}
    return min(mae, key=mae.get), mae


def _local(m: Method, params: dict, inputs: list[str], train: pd.DataFrame, test: pd.DataFrame, design: Design) -> pd.Series:
    """One model per hospital, trained on that hospital's history only."""
    out = pd.Series(np.nan, index=test.index)
    for hospital, rows in test.groupby("hospital"):
        own = train[train.hospital == hospital]
        if len(own) >= design.local_min_months:
            out[rows.index] = Forecaster(m.family, params, inputs, design.target, design.seed).fit(own).predict(rows)
    return out


def _permutation(model: Forecaster, test: pd.DataFrame, rng: np.random.Generator, repeats: int = 5) -> dict[str, float]:
    """Rise in MAE (attendances) when one input is shuffled across hospitals in the forecast month."""
    actual = test[model.target].to_numpy()
    base = np.abs(model.predict(test) - actual).mean()
    rise = {}
    for c in model.features:
        shuffled = []
        for _ in range(repeats):
            rows = test.copy()
            rows[c] = rng.permutation(rows[c].to_numpy())
            shuffled.append(np.abs(model.predict(rows) - actual).mean())
        rise[c] = float(np.mean(shuffled) - base)
    return rise


def forecast_month(d: pd.DataFrame, month: pd.Timestamp, design: Design, params: dict, main: list[Method], ablation: list[Method], explain: Settings) -> dict:
    """Every method's forecast for one month, trained on all earlier months, with SHAP and LIME for each pooled model."""
    torch.set_num_threads(1)
    with threadpool_limits(1):
        train, test = split(d, month, design)
        t = design.target
        preds = test[["hospital", "month", t, f"{t}_level"]].rename(columns={t: "actual", f"{t}_level": "level"})
        preds = preds.join(baselines(test, t))
        shap_rows, lime_rows, lime_fits, importance, coefficients = [], [], [], [], []
        month_seed = design.seed + month.year * 12 + month.month
        rng = np.random.default_rng(month_seed)
        for m in main + ablation:
            inputs = design.inputs(m)
            p = params.get(m.settings, {})
            if m.local:
                preds[m.name] = _local(m, p, inputs, train, test, design)
                continue
            if m.family == "LSTM":
                fitted = [Forecaster("LSTM", p, inputs, t, design.seed + k, design.window, m.daily).fit(train) for k in range(design.lstm_seeds)]
                runs = [f.predict(test) for f in fitted]
                for k, r in enumerate(runs, 1):
                    preds[f"{m.name}, seed {k}"] = r
                preds[m.name] = np.mean(runs, axis=0)
            else:
                model = Forecaster(m.family, p, inputs, t, design.seed, daily=m.daily).fit(train)
                fitted = [model]
                preds[m.name] = model.predict(test)
                if m in main and m.family in TREES:
                    importance += [{"model": m.name, "month": month, "feature": c, "mae_rise": v} for c, v in _permutation(model, test, rng).items()]
                if m in main and m.family == "Linear regression":
                    coefficients += [{"model": m.name, "month": month, "feature": c, "coefficient": b} for c, b in zip(inputs, model.model.coef_)]
            if m in main:
                # explanations draw their random numbers from their own seed, so adding them leaves every forecast as it was
                e = Explained(m.name, fitted)
                shap_rows.append(shap_values(e, train, test, explain, month_seed))
                values, fit = lime_values(e, train, test, explain, month_seed)
                lime_rows.append(values)
                lime_fits.append(fit)
        return {"predictions": preds.reset_index(drop=True),
                "shap": pd.concat(shap_rows, ignore_index=True), "lime": pd.concat(lime_rows, ignore_index=True), "lime_fit": pd.concat(lime_fits, ignore_index=True),
                "importance": pd.DataFrame(importance), "coefficients": pd.DataFrame(coefficients)}


def score(P: pd.DataFrame, method: str, scale: pd.Series, reference: str, scale_before_pandemic: pd.Series | None = None) -> dict:
    """Error measures over the forecasts in P. scale is each hospital's in-sample seasonal naive MAE (for MASE).

    The pandemic years make the seasonal naive error large, which makes every MASE look small,
    so a second MASE uses a scale from the years before the pandemic.
    """
    e = P[method] - P.actual
    by_hospital = P.assign(ae=e.abs(), ref=(P[reference] - P.actual).abs()).groupby("hospital")[["ae", "ref"]].mean()
    return {"forecasts": int(e.notna().sum()),
            "MAE": e.abs().mean(),
            "RMSE": float(np.sqrt((e ** 2).mean())),
            "MAPE": 100 * (e.abs() / P.actual).mean(),
            "WAPE": 100 * e.abs().sum() / P.actual[e.notna()].sum(),
            "MASE": (e.abs() / P.hospital.map(scale)).mean(),
            "MASE_before_pandemic": (e.abs() / P.hospital.map(scale_before_pandemic)).mean() if scale_before_pandemic is not None else np.nan,
            "bias": e.mean(),
            "hospitals_better_than_reference": int((by_hospital.ae < by_hospital.ref).sum()),
            "hospitals": int(by_hospital.ae.notna().sum())}


def seasonal_naive_scale(panel: pd.DataFrame, target: str, months: tuple[str, str]) -> pd.Series:
    """Hyndman and Koehler (2006): mean |y_t - y_(t-12)| per hospital, over months before evaluation."""
    p = panel.sort_values(["hospital", "month"])
    error = (p[target] - p.groupby("hospital")[target].shift(12)).abs()
    inside = p.month.between(pd.Timestamp(months[0] + "-01"), pd.Timestamp(months[1] + "-01"))
    return error[inside].groupby(p.hospital[inside]).mean()


def block_bootstrap(P: pd.DataFrame, names: list[str], reps: int, block: int, seed: int, reference: str) -> pd.DataFrame:
    """95% intervals from resampling whole months in blocks, so all methods see the same resampled months."""
    months = np.sort(P.month.unique())
    n = len(months)
    rng = np.random.default_rng(seed)
    abs_err = {m: (P[m] - P.actual).abs() for m in names}
    month_sum = {m: abs_err[m].groupby(P.month).sum() for m in names}
    month_n = {m: abs_err[m].groupby(P.month).count() for m in names}
    month_actual = P.groupby("month").actual.sum()
    draws = {m: {"MAE": [], "WAPE": [], "MAE_minus_reference": []} for m in names}
    for _ in range(reps):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        pick = months[[(s + j) % n for s in starts for j in range(block)][:n]]
        ref = month_sum[reference][pick].sum() / month_n[reference][pick].sum()
        for m in names:
            mae = month_sum[m][pick].sum() / month_n[m][pick].sum()
            draws[m]["MAE"].append(mae)
            draws[m]["WAPE"].append(100 * month_sum[m][pick].sum() / month_actual[pick].sum())
            draws[m]["MAE_minus_reference"].append(mae - ref)
    rows = []
    for m in names:
        row = {"method": m}
        for k, v in draws[m].items():
            row[f"{k}_low"], row[f"{k}_high"] = np.percentile(v, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def like_for_like(P: pd.DataFrame, pairs: dict[str, str], reference: str) -> list[dict]:
    """A per-hospital model has no forecast for a hospital with too little history, so each one is
    compared with its pooled counterpart and the reference benchmark on the rows where it has a forecast."""
    rows = []
    for local, pooled in pairs.items():
        common = P[P[local].notna()]
        for m in (local, pooled, reference):
            e = (common[m] - common.actual).abs()
            rows.append({"per_hospital_model": local, "method": m, "forecasts": int(len(common)), "MAE": e.mean(), "WAPE": 100 * e.sum() / common.actual.sum()})
    return rows
