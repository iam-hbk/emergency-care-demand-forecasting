"""Figures, drawn only from the files in a results folder."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .evaluate import BASELINES, REFERENCE
from .features import label

TITLES = {"emergency_cases": "Emergency cases (red, orange, yellow)", "all_attendances": "All attendances"}
COLOURS = {"baseline": "#9aa5b1", "glm": "#2f6f8f", "ml": "#7a5fb5", "lstm": "#d9734e", "local": "#c9a227"}
FAMILY_COLOURS = {"Linear regression": COLOURS["glm"], "Random forest": COLOURS["ml"], "Gradient boosting": "#b39ddb"}
MAIN = BASELINES + ["Linear regression", "Ridge regression", "Poisson GLM", "Random forest", "Gradient boosting", "LSTM", "Local linear regression", "Local gradient boosting"]


def group(method: str) -> str:
    if method in BASELINES:
        return "baseline"
    if method.startswith("Local"):
        return "local"
    if method == "LSTM":
        return "lstm"
    return "ml" if method in ("Random forest", "Gradient boosting") else "glm"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def accuracy(score: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (target, title) in zip(axes, TITLES.items()):
        s = score[(score.target == target) & (score.years == "2023-2025")].set_index("method").loc[MAIN[::-1]]
        ax.barh(s.index, s.WAPE, color=[COLOURS[group(m)] for m in s.index])
        ax.errorbar(s.WAPE, range(len(s)), xerr=[s.WAPE - s.WAPE_low, s.WAPE_high - s.WAPE], fmt="none", ecolor="black", lw=0.8, capsize=2)
        for i, (v, high) in enumerate(zip(s.WAPE, s.WAPE_high)):
            ax.text(high + 0.15, i, f"{v:.1f}%", va="center", fontsize=8)
        ax.set(title=title, xlabel="WAPE, % (95% block-bootstrap interval)")
    fig.suptitle("One-month-ahead forecast error, 35 hospitals, 2023 to 2025")
    _save(fig, path)


def by_year(score: pd.DataFrame, path: Path) -> None:
    pick = [REFERENCE, "Linear regression", "Random forest", "Gradient boosting", "LSTM"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (target, title) in zip(axes, TITLES.items()):
        s = score[(score.target == target) & (score.years != "2023-2025") & score.method.isin(pick)].pivot(index="years", columns="method", values="WAPE")[pick]
        s.plot.bar(ax=ax, rot=0, width=0.8, color=[FAMILY_COLOURS.get(m, COLOURS[group(m)]) for m in pick])
        ax.set(title=title, ylabel="WAPE, %", xlabel="")
        ax.legend(fontsize=8)
    _save(fig, path)


def per_hospital(per_h: pd.DataFrame, best: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (target, title) in zip(axes, TITLES.items()):
        w = per_h[per_h.target == target].pivot(index="hospital", columns="method", values="WAPE")
        ax.scatter(w[REFERENCE], w[best], s=22, color=COLOURS["ml"])
        top = 1.05 * w[[REFERENCE, best]].max().max()
        ax.plot([0, top], [0, top], "--", color="grey", lw=0.8)
        ax.set(xlim=(0, top), ylim=(0, top), title=f"{title}: one dot per hospital", xlabel=f"{REFERENCE} WAPE, %", ylabel=f"{best} WAPE, %")
        ax.text(0.97 * top, 0.04 * top, f"{(w[best] < w[REFERENCE]).sum()} of {len(w)} below the line", ha="right", fontsize=9)
    _save(fig, path)


def ablation(abl: pd.DataFrame, score: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (target, title) in zip(axes, TITLES.items()):
        full = score[(score.target == target) & (score.years == "2023-2025")].set_index("method").MAE
        a = abl[(abl.target == target) & (abl.years == "2023-2025")].copy()
        a["family"], a["variant"] = zip(*a.method.str.split(", ", n=1))
        a["change"] = a.MAE - a.family.map(full)
        table = a.pivot(index="variant", columns="family", values="change")
        table = table.loc[["history only"] + sorted(v for v in table.index if v != "history only")]
        table.plot.barh(ax=ax, color=[FAMILY_COLOURS[f] for f in table.columns], width=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=title, xlabel="change in MAE (attendances) against the model with all indicators", ylabel="")
        ax.invert_yaxis()
        ax.legend(fontsize=8)
    _save(fig, path)


def shap_matrix(sh: pd.DataFrame, target: str, model: str) -> tuple[np.ndarray, pd.DataFrame]:
    s = sh[(sh.target == target) & (sh.model == model)]
    values = s.pivot_table(index=["hospital", "month"], columns="feature", values="shap", sort=False)
    X = s.pivot_table(index=["hospital", "month"], columns="feature", values="value", sort=False)[values.columns]
    return values.to_numpy(), X.rename(columns=label)


def shap_summary(sh: pd.DataFrame, model: str, path: Path) -> None:
    fig = plt.figure(figsize=(16, 5.5))
    for i, (target, title) in enumerate(TITLES.items(), 1):
        values, X = shap_matrix(sh, target, model)
        plt.subplot(1, 2, i)
        shap.summary_plot(values, X, show=False, plot_size=None, color_bar=i == 2, max_display=12)
        plt.title(f"{title}: {model}", fontsize=11)
        plt.xlabel("SHAP value (share of the hospital's normal level)")
    _save(fig, path)


def example(forecasts: pd.DataFrame, best: str, hospital: str, path: Path) -> None:
    e = forecasts[forecasts.hospital == hospital].sort_values("month")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(e.month, e.actual, "o-", color="black", ms=3, label="Actual")
    ax.plot(e.month, e[REFERENCE], "--", color=COLOURS["baseline"], label=REFERENCE)
    ax.plot(e.month, e[best], color=COLOURS["ml"], label=best)
    ax.plot(e.month, e.LSTM, color=COLOURS["lstm"], lw=1, label="LSTM (mean of seeds)")
    ax.set(title=f"{hospital}: emergency cases, one month ahead", ylabel="attendances per month")
    ax.legend(fontsize=8)
    _save(fig, path)


def best_model(score: pd.DataFrame, target: str = "emergency_cases") -> str:
    s = score[(score.target == target) & (score.years == "2023-2025") & score.method.isin(MAIN)]
    return s.sort_values("MAE").method.iloc[0]


def draw(results: Path) -> None:
    out = results / "figures"
    out.mkdir(exist_ok=True)
    score = pd.read_csv(results / "scorecard.csv")
    best = best_model(score)
    forecasts = pd.read_csv(results / "forecasts_emergency_cases.csv", parse_dates=["month"])
    middle = forecasts.groupby("hospital").actual.median().sort_values().index[len(forecasts.hospital.unique()) // 2]
    accuracy(score, out / "1_accuracy.png")
    by_year(score, out / "2_by_year.png")
    per_hospital(pd.read_csv(results / "per_hospital.csv"), best, out / "3_per_hospital.png")
    ablation(pd.read_csv(results / "ablation.csv"), score, out / "4_ablation.png")
    sh = pd.read_csv(results / "shap_values.csv")
    for model in sh.model.unique():
        shap_summary(sh, model, out / f"5_shap_{model.lower().replace(' ', '_')}.png")
    example(forecasts, best, middle, out / "6_example_hospital.png")
    print(f"figures in {out}")
