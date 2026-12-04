"""Explanations of each forecast: SHAP for every pooled model, and LIME on the same forecasts.

Every value is in the model's own units, the forecast as a share of the hospital's normal
level, so the explanations of different models and of the two methods can be compared.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from .models import TREES, Forecaster

WINDOW = "_window"


@dataclass(frozen=True)
class Settings:
    background: int      # training rows that stand for "an average forecast" in permutation SHAP
    permutations: int    # orderings of the inputs tried per forecast in permutation SHAP
    lime_samples: int    # sets of inputs LIME draws from the spread of the training data to fit its local line


class Explained:
    """One pooled model as a plain function of its input matrix. An LSTM is the mean of its seeds, as its forecast is."""

    def __init__(self, name: str, models: list[Forecaster]):
        self.name, self.models, self.first = name, models, models[0]
        self.family = self.first.family

    def matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        return self.first.inputs(rows)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([m.scaled_from(X) for m in self.models], axis=0)


def _long(e: Explained, test: pd.DataFrame, X: pd.DataFrame, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    n, k = X.shape
    out = pd.DataFrame({"hospital": np.repeat(test.hospital.to_numpy(), k), "month": np.repeat(test.month.to_numpy(), k), "model": e.name,
                        "feature": np.tile(X.columns, n), "value": X.to_numpy().ravel(), **{c: v.ravel() for c, v in columns.items()}})
    return _group_window(out, list(columns)) if e.family == "LSTM" else out


def _group_window(long: pd.DataFrame, additive: list[str]) -> pd.DataFrame:
    """An LSTM reads 12 months of each series. Their contributions are added, so the table has one row per series."""
    series = long.feature.str.replace(r"_lag_1_back_\d+$", WINDOW, regex=True)
    latest = long.feature.str.endswith("_back_0") | ~long.feature.str.contains("_back_")
    keys = ["hospital", "month", "model"]
    sums = long.assign(feature=series).groupby(keys + ["feature"], sort=False)[additive].sum()
    # the value shown beside a window is its most recent month
    value = long[latest].assign(feature=series[latest]).set_index(keys + ["feature"]).value
    return sums.join(value).reset_index()[keys + ["feature", "value"] + additive]


def _slopes(e: Explained) -> np.ndarray:
    """Slope of each input in the input's own units. Ridge is fitted on standardised inputs, so its slopes are converted back."""
    fitted = e.first.model
    if e.family == "Linear regression":
        return fitted.coef_
    return fitted[-1].coef_ / fitted[0].scale_


def shap_values(e: Explained, train: pd.DataFrame, test: pd.DataFrame, s: Settings, seed: int) -> pd.DataFrame:
    """SHAP value of every input for every forecast in the month. base + sum of the values = the scaled forecast.

    Tree models use TreeSHAP, which is exact for trees. For a linear model the SHAP value has a
    closed form: slope times the distance of the input from its training mean. The Poisson GLM
    and the LSTM have no exact method, so they use permutation SHAP against a sample of training rows.
    """
    X = e.matrix(test)
    if e.family in TREES:
        explainer = shap.TreeExplainer(e.first.model)
        values, base, how = explainer.shap_values(X), float(np.ravel(explainer.expected_value)[0]), "TreeSHAP"
    elif e.family in ("Linear regression", "Ridge regression"):
        mean = e.matrix(train).to_numpy().mean(axis=0)
        values, base, how = (X.to_numpy() - mean) * _slopes(e), float(e.predict(mean[None, :])[0]), "Linear SHAP"
    else:
        T = e.matrix(train).to_numpy()
        background = T[np.random.default_rng(seed).choice(len(T), size=min(s.background, len(T)), replace=False)]
        explainer = shap.explainers.Permutation(e.predict, shap.maskers.Independent(background, max_samples=len(background)), seed=seed)
        result = explainer(X.to_numpy(), max_evals=s.permutations * (2 * X.shape[1] + 1), silent=True)
        values, base, how = result.values, float(np.ravel(result.base_values)[0]), "Permutation SHAP"
    return _long(e, test, X, {"shap": np.asarray(values, dtype=float)}).assign(base=base, explainer=how)


def lime_values(e: Explained, train: pd.DataFrame, test: pd.DataFrame, s: Settings, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LIME for every forecast in the month: a weighted straight line fitted to the model around that forecast.

    weight is the slope per standard deviation of the input. effect = weight x the input's
    distance from its training mean in standard deviations, so intercept + sum of effects is
    LIME's own estimate of the forecast and an effect can be read beside a SHAP value.
    """
    X, T = e.matrix(test), e.matrix(train).to_numpy()
    explainer = LimeTabularExplainer(T, mode="regression", feature_names=list(X.columns), discretize_continuous=False, random_state=seed)
    k = X.shape[1]
    weights, fits = np.zeros(X.shape), []
    for i, x in enumerate(X.to_numpy()):
        local = explainer.explain_instance(x, e.predict, num_features=k, num_samples=s.lime_samples)
        for j, w in local.as_map()[1]:
            weights[i, j] = w
        fits.append({"intercept": float(local.intercept[1]), "lime_forecast": float(local.local_pred[0]), "r2": float(local.score)})
    z = (X.to_numpy() - explainer.scaler.mean_) / explainer.scaler.scale_
    long = _long(e, test, X, {"effect": weights * z, "weight": weights}).drop(columns="value")
    if e.family == "LSTM":
        long["weight"] = np.nan  # slopes of 12 separate months do not add up to one slope
    fit = pd.DataFrame(fits).assign(hospital=test.hospital.to_numpy(), month=test.month.to_numpy(), model=e.name, forecast=e.predict(X.to_numpy()))
    return long, fit[["hospital", "month", "model", "forecast", "lime_forecast", "intercept", "r2"]]


def summary(sh: pd.DataFrame, lime: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value and LIME effect of each input, per outcome and model, and each as a share of the model's total."""
    keys = ["target", "model", "feature"]
    out = sh.assign(v=sh.shap.abs()).groupby(keys, sort=False).v.mean().rename("mean_abs_shap").to_frame()
    out = out.join(lime.assign(v=lime.effect.abs()).groupby(keys, sort=False).v.mean().rename("mean_abs_lime")).reset_index()
    for c in ("shap", "lime"):
        total = out.groupby(["target", "model"])[f"mean_abs_{c}"].transform("sum")
        out[f"{c}_share"] = 100 * out[f"mean_abs_{c}"] / total
        out[f"{c}_rank"] = out.groupby(["target", "model"])[f"mean_abs_{c}"].rank(ascending=False, method="first").astype(int)
    return out


def agreement(sh: pd.DataFrame, lime: pd.DataFrame, fit: pd.DataFrame) -> pd.DataFrame:
    """How far SHAP and LIME tell the same story for each model.

    rank_correlation: Spearman correlation of the two rankings of inputs over all forecasts.
    forecast_correlation: median over forecasts of the correlation between SHAP values and LIME effects.
    same_top_input: share of forecasts where both methods name the same strongest input.
    top3_overlap: mean number of inputs shared by the two top-three lists of a forecast.
    lime_r2: median fit of LIME's local line, and lime_gap its median distance from the model's forecast.
    """
    keys = ["target", "model", "hospital", "month"]
    both = sh.merge(lime, on=keys + ["feature"])
    overall = summary(sh, lime)
    rows = []
    for (target, model), g in both.groupby(["target", "model"], sort=False):
        s = g.pivot(index=["hospital", "month"], columns="feature", values="shap")
        e = g.pivot(index=["hospital", "month"], columns="feature", values="effect")[s.columns]
        a, b = s.abs().to_numpy(), e.abs().to_numpy()
        top_a, top_b = np.argsort(-a, axis=1)[:, :3], np.argsort(-b, axis=1)[:, :3]
        o = overall[(overall.target == target) & (overall.model == model)]
        f = fit[(fit.target == target) & (fit.model == model)]
        rows.append({"target": target, "model": model, "forecasts": len(s), "inputs": s.shape[1],
                     "rank_correlation": o.mean_abs_shap.corr(o.mean_abs_lime, method="spearman"),
                     "forecast_correlation": float(np.nanmedian(s.T.corrwith(e.T))),
                     "same_top_input": 100 * float((top_a[:, 0] == top_b[:, 0]).mean()),
                     "top3_overlap": float(np.mean([len(set(x) & set(y)) for x, y in zip(top_a, top_b)])),
                     "lime_r2": f.r2.median(), "lime_gap": (f.lime_forecast - f.forecast).abs().median()})
    return pd.DataFrame(rows)
