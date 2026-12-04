"""Figures, drawn only from the files in a results folder."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .evaluate import BASELINES, DAILY
from .features import label

TITLES = {"emergency_cases": "Emergency cases (red, orange, yellow)", "all_attendances": "All attendances"}
COLOURS = {"baseline": "#9aa5b1", "glm": "#2f6f8f", "ml": "#7a5fb5", "lstm": "#d9734e", "local": "#c9a227"}
FAMILY_COLOURS = {"Linear regression": COLOURS["glm"], "Random forest": COLOURS["ml"], "Gradient boosting": "#b39ddb"}
POOLED = ["Linear regression", "Ridge regression", "Poisson GLM", "Random forest", "Gradient boosting", "LSTM"]
MAIN = BASELINES + POOLED + [m + DAILY for m in POOLED] + ["Local linear regression", "Local gradient boosting"]


def group(method: str) -> str:
    if method in BASELINES:
        return "baseline"
    if method.startswith("Local"):
        return "local"
    method = method.removesuffix(DAILY)
    if method == "LSTM":
        return "lstm"
    return "ml" if method in ("Random forest", "Gradient boosting") else "glm"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def accuracy(score: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
    for ax, (target, title) in zip(axes, TITLES.items()):
        s = score[(score.target == target) & (score.years == "2023-2025")].set_index("method").loc[MAIN[::-1]]
        ax.barh(s.index, s.WAPE, color=[COLOURS[group(m)] for m in s.index])
        ax.errorbar(s.WAPE, range(len(s)), xerr=[s.WAPE - s.WAPE_low, s.WAPE_high - s.WAPE], fmt="none", ecolor="black", lw=0.8, capsize=2)
        for i, (v, high) in enumerate(zip(s.WAPE, s.WAPE_high)):
            ax.text(high + 0.15, i, f"{v:.1f}%", va="center", fontsize=8)
        ax.set(title=title, xlabel="WAPE, % (95% block-bootstrap interval)")
    fig.suptitle("One-month-ahead forecast error, 35 hospitals, 2023 to 2025")
    _save(fig, path)


def by_year(score: pd.DataFrame, reference: dict[str, str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (target, title) in zip(axes, TITLES.items()):
        pick = [reference[target], "Linear regression", "Random forest", "Gradient boosting", "LSTM"]
        s = score[(score.target == target) & (score.years != "2023-2025") & score.method.isin(pick)].pivot(index="years", columns="method", values="WAPE")[pick]
        s.plot.bar(ax=ax, rot=0, width=0.8, color=[FAMILY_COLOURS.get(m, COLOURS[group(m)]) for m in pick])
        ax.set(title=title, ylabel="WAPE, %", xlabel="")
        ax.legend(fontsize=8)
    _save(fig, path)


def per_hospital(per_h: pd.DataFrame, best: str, reference: dict[str, str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (target, title) in zip(axes, TITLES.items()):
        ref = reference[target]
        w = per_h[per_h.target == target].pivot(index="hospital", columns="method", values="WAPE")
        ax.scatter(w[ref], w[best], s=22, color=COLOURS["ml"])
        top = 1.05 * w[[ref, best]].max().max()
        ax.plot([0, top], [0, top], "--", color="grey", lw=0.8)
        ax.set(xlim=(0, top), ylim=(0, top), title=f"{title}: one dot per hospital", xlabel=f"{ref} WAPE, %", ylabel=f"{best} WAPE, %")
        ax.text(0.97 * top, 0.04 * top, f"{(w[best] < w[ref]).sum()} of {len(w)} below the line", ha="right", fontsize=9)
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


def concept(feature: str, target: str) -> str:
    """One name for the same information across models: a tree sees four lags of demand, an LSTM sees a 12-month window."""
    if feature.startswith(target):
        return "past demand"
    if feature.startswith("month_"):
        return "month of year"
    return label(feature).split(",")[0].removesuffix(" (per day)")


def all_models(summary: pd.DataFrame, path: Path) -> None:
    """Share of each model's total mean |SHAP| that falls on each kind of input."""
    order = POOLED + [m + DAILY for m in POOLED]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    rows = None
    for ax, (target, title) in zip(axes, TITLES.items()):
        s = summary[summary.target == target]
        table = s.assign(input=[concept(f, target) for f in s.feature]).pivot_table(index="input", columns="model", values="shap_share", aggfunc="sum").reindex(columns=order).fillna(0)
        # the panels share one set of row labels, so both use the row order of the first
        rows = table.mean(axis=1).sort_values(ascending=False).index if rows is None else rows
        table = table.loc[rows]
        ax.imshow(table.to_numpy(), cmap="Purples", vmin=0, vmax=70, aspect="auto")
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 40 else "black")
        ax.set_xticks(range(len(order)), [m.replace(DAILY, "\n(daily rate)") for m in order], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(table)), table.index)
        ax.set_title(f"{title}: % of each model's mean |SHAP|", fontsize=10)
    _save(fig, path)


def shap_and_lime(agree: pd.DataFrame, path: Path) -> None:
    order = (POOLED + [m + DAILY for m in POOLED])[::-1]
    panels = [("forecast_correlation", "correlation of SHAP values with LIME effects (median forecast)", (0, 1.05)),
              ("lime_r2", "fit of LIME's local line to the model, R\u00b2 (median forecast)", (0, 1.05))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (column, xlabel, xlim) in zip(axes, panels):
        table = agree.pivot(index="model", columns="target", values=column).loc[order, list(TITLES)]
        table.columns = ["Emergency cases", "All attendances"]
        table.plot.barh(ax=ax, width=0.75, color=[COLOURS["ml"], COLOURS["baseline"]], legend=False)
        ax.set(xlabel=xlabel, ylabel="", xlim=xlim)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def example(forecasts: pd.DataFrame, best: str, hospital: str, reference: str, path: Path) -> None:
    e = forecasts[forecasts.hospital == hospital].sort_values("month")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(e.month, e.actual, "o-", color="black", ms=3, label="Actual")
    ax.plot(e.month, e[reference], "--", color=COLOURS["baseline"], label=reference)
    ax.plot(e.month, e[best], color=COLOURS["ml"], label=best)
    ax.plot(e.month, e.LSTM, color=COLOURS["lstm"], lw=1, label="LSTM (mean of seeds)")
    ax.set(title=f"{hospital}: emergency cases, one month ahead", ylabel="attendances per month")
    ax.legend(fontsize=8)
    _save(fig, path)


def best_model(score: pd.DataFrame, target: str = "emergency_cases") -> str:
    """The model (not a benchmark) with the lowest MAE."""
    s = score[(score.target == target) & (score.years == "2023-2025") & score.method.isin(MAIN) & ~score.method.isin(BASELINES)]
    return s.sort_values("MAE").method.iloc[0]


def draw(results: Path) -> None:
    out = results / "figures"
    out.mkdir(exist_ok=True)
    score = pd.read_csv(results / "scorecard.csv")
    reference = {t: r["reference_benchmark"] for t, r in json.loads((results / "run.json").read_text())["targets"].items()}
    best = best_model(score)
    forecasts = pd.read_csv(results / "forecasts_emergency_cases.csv", parse_dates=["month"])
    middle = forecasts.groupby("hospital").actual.median().sort_values().index[len(forecasts.hospital.unique()) // 2]
    accuracy(score, out / "1_accuracy.png")
    by_year(score, reference, out / "2_by_year.png")
    per_hospital(pd.read_csv(results / "per_hospital.csv"), best, reference, out / "3_per_hospital.png")
    ablation(pd.read_csv(results / "ablation.csv"), score, out / "4_ablation.png")
    sh = pd.read_csv(results / "shap_values.csv")
    for model in sh.model.unique():
        shap_summary(sh, model, out / f"5_shap_{model.lower().replace(',', '').replace(' ', '_')}.png")
    example(forecasts, best, middle, reference["emergency_cases"], out / "6_example_hospital.png")
    all_models(pd.read_csv(results / "explanation_summary.csv"), out / "7_shap_all_models.png")
    shap_and_lime(pd.read_csv(results / "explanation_agreement.csv"), out / "8_shap_and_lime.png")
    print(f"figures in {out}")
