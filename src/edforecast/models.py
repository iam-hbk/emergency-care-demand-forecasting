"""Model families, their search spaces and the LSTM."""
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .features import CALENDAR

TUNED = ["Ridge regression", "Poisson GLM", "Random forest", "Gradient boosting", "LSTM"]
FAMILIES = ["Linear regression", *TUNED]
TREES = ["Random forest", "Gradient boosting"]


def suggest(family: str, trial) -> dict:
    """Optuna search space for each family.

    The first full run (30 October 2026) chose values on the edge of the ridge, Poisson
    and tree-depth ranges, so those ranges were widened. Only the 2022 tuning log was used.
    """
    if family == "Ridge regression":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e5, log=True)}
    if family == "Poisson GLM":
        return {"alpha": trial.suggest_float("alpha", 1e-6, 100.0, log=True)}
    if family == "Random forest":
        return {"max_depth": trial.suggest_int("max_depth", 1, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 100),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
    if family == "Gradient boosting":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_iter": trial.suggest_int("max_iter", 50, 600),
                "max_depth": trial.suggest_int("max_depth", 1, 8),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 400),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True)}
    if family == "LSTM":
        return {"hidden": trial.suggest_int("hidden", 4, 64, log=True),
                "epochs": trial.suggest_int("epochs", 50, 400),
                "lr": trial.suggest_float("lr", 1e-3, 3e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
    return {}


def _estimator(family: str, params: dict, seed: int):
    if family == "Linear regression":
        return LinearRegression()
    if family == "Ridge regression":
        return make_pipeline(StandardScaler(), Ridge(**params))
    if family == "Poisson GLM":
        return make_pipeline(StandardScaler(), PoissonRegressor(**params, max_iter=1000))
    if family == "Random forest":
        return RandomForestRegressor(n_estimators=300, **params, random_state=seed, n_jobs=1)
    if family == "Gradient boosting":
        return HistGradientBoostingRegressor(**params, early_stopping=False, random_state=seed)
    raise ValueError(family)


class Forecaster:
    """One model for one outcome. Predicts counts for the rows it is given.

    Most families learn target / level and multiply back. The Poisson GLM is fitted
    on counts, with log(level) as an input, so its link stays a log of counts.
    With daily=True the level is the hospital's normal attendances per day times the
    days in the forecast month, so the model learns a daily rate and the length of
    the month is applied as arithmetic.
    """

    def __init__(self, family: str, params: dict, features: list[str], target: str, seed: int, window: int = 12, daily: bool = False):
        self.family, self.params, self.features, self.target, self.seed, self.window, self.daily = family, params, features, target, seed, window, daily

    def level(self, rows: pd.DataFrame) -> np.ndarray:
        if self.daily:
            return rows[f"{self.target}_daily_level"].to_numpy() * rows["days"].to_numpy()
        return rows[f"{self.target}_level"].to_numpy()

    def inputs(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[self.features]
        if self.family == "Poisson GLM":
            X = X.assign(log_level=np.log(self.level(rows)))
        return X

    def fit(self, rows: pd.DataFrame) -> "Forecaster":
        scaled = rows[self.target].to_numpy() / self.level(rows)
        if self.family == "LSTM":
            self.model = _fit_lstm(rows[self.features].to_numpy(np.float32), scaled.astype(np.float32), self.window, self.params, self.seed)
        elif self.family == "Poisson GLM":
            self.model = _estimator(self.family, self.params, self.seed).fit(self.inputs(rows), rows[self.target])
        else:
            self.model = _estimator(self.family, self.params, self.seed).fit(rows[self.features], scaled)
        return self

    def predict_scaled(self, rows: pd.DataFrame) -> np.ndarray:
        if self.family == "LSTM":
            return _predict_lstm(self.model, rows[self.features].to_numpy(np.float32), self.window)
        if self.family == "Poisson GLM":
            return self.model.predict(self.inputs(rows)) / self.level(rows)
        return self.model.predict(rows[self.features])

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.predict_scaled(rows) * self.level(rows)

    def scaled_from(self, X: np.ndarray) -> np.ndarray:
        """The scaled forecast from a plain matrix laid out like inputs(rows). SHAP and LIME call the model this way."""
        if self.family == "LSTM":
            return _predict_lstm(self.model, np.asarray(X, dtype=np.float32), self.window)
        if self.family == "Poisson GLM":
            # the last column is log(level), so dividing by its exponential turns the count into a share of the level
            return self.model.predict(pd.DataFrame(X, columns=[*self.features, "log_level"])) / np.exp(X[:, -1])
        return self.model.predict(pd.DataFrame(X, columns=self.features))


class _LSTMNet(nn.Module):
    def __init__(self, n_inputs: int, hidden: int, n_static: int):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden + n_static, 1)

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)


def _split(X: np.ndarray, window: int):
    """Columns are the window (oldest month first) followed by the calendar features."""
    n_static = len(CALENDAR)
    seq = X[:, :-n_static].reshape(len(X), window, -1)
    return torch.from_numpy(np.ascontiguousarray(seq)), torch.from_numpy(np.ascontiguousarray(X[:, -n_static:]))


def _fit_lstm(X: np.ndarray, y: np.ndarray, window: int, params: dict, seed: int) -> _LSTMNet:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    seq, static = _split(X, window)
    net = _LSTMNet(seq.shape[2], params["hidden"], static.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    target = torch.from_numpy(y)
    net.train()
    for _ in range(params["epochs"]):
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(seq, static), target)
        loss.backward()
        opt.step()
    return net.eval()


def _predict_lstm(net: _LSTMNet, X: np.ndarray, window: int) -> np.ndarray:
    with torch.no_grad():
        return net(*_split(X, window)).numpy().astype(float)
