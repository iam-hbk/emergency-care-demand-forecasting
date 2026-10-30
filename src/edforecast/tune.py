"""Hyperparameter search on the development year only."""
import numpy as np
import optuna
import pandas as pd
import torch
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from .evaluate import Design, Method, split
from .models import TUNED, Forecaster, suggest


def _month_errors(d: pd.DataFrame, month: pd.Timestamp, design: Design, family: str, params: dict) -> np.ndarray:
    torch.set_num_threads(1)
    with threadpool_limits(1):
        train, test = split(d, month, design)
        model = Forecaster(family, params, design.inputs(Method(family, family)), design.target, design.seed, design.window)
        return np.abs(model.fit(train).predict(test) - test[design.target].to_numpy())


def tune(d: pd.DataFrame, design: Design, months: list[pd.Timestamp], trials: dict[str, int], workers: int) -> tuple[dict, pd.DataFrame]:
    """Pick each family's settings by pooled MAE over one-month-ahead forecasts of the development months.

    Trials run one after another with a seeded sampler, so the same seed gives the same search.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    chosen, log = {"Linear regression": {}}, []
    with Parallel(n_jobs=workers) as pool:
        for family in TUNED:
            def objective(trial):
                params = suggest(family, trial)
                errors = pool(delayed(_month_errors)(d, m, design, family, params) for m in months)
                return float(np.concatenate(errors).mean())
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=design.seed))
            study.optimize(objective, n_trials=trials[family])
            chosen[family] = study.best_params
            log += [{"target": design.target, "family": family, "trial": t.number, "development_MAE": t.value, **t.params} for t in study.trials]
            print(f"  {design.target} {family}: MAE {study.best_value:.1f} with {study.best_params}", flush=True)
    return chosen, pd.DataFrame(log)
