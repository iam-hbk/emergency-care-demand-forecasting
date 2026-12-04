"""From the raw portal files to every table in results/."""
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from . import data, features as F
from . import explain
from .evaluate import BASELINES, DAILY, Design, block_bootstrap, choose_reference, forecast_month, like_for_like, methods, score, seasonal_naive_scale
from .models import TREES, TUNED
from .tune import tune

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["numpy", "pandas", "scikit-learn", "torch", "optuna", "shap", "lime", "matplotlib"]
# six significant figures keep the explanation files a size that git can hold
ROUNDED = "%.6g"


def month_starts(year: int, count: int = 12) -> list[pd.Timestamp]:
    return [pd.Timestamp(year=year, month=m, day=1) for m in range(1, count + 1)]


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "config.toml"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def code_digest() -> str:
    """Hash of the package source and config, comparable across clones and the public mirror."""
    files = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "config.toml"]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def quick_settings(cfg: dict) -> dict:
    """A few minutes end to end: checks the code paths, not the results."""
    cfg = json.loads(json.dumps(cfg))
    cfg["tuning"] = {"trials": 2, "trials_slow": 2}
    cfg["lstm"]["seeds"] = 1
    cfg["bootstrap"]["reps"] = 50
    cfg["explain"] = {"shap_background": 10, "shap_permutations": 2, "lime_samples": 200}
    cfg["quick_months"] = 2
    return cfg


def run(cfg: dict, out: Path) -> None:
    started, t0 = datetime.now(timezone.utc), time.time()
    code = {"git_commit": git_commit(), "code_sha256": code_digest()}
    out.mkdir(parents=True, exist_ok=True)
    raw = ROOT / cfg["data"]["raw_dir"]
    checksums = data.verify(raw)
    panel = data.build_panel(raw, ROOT / cfg["data"]["crosswalk"], cfg["data"]["last_month"], cfg["data"]["min_months_2013_2023"])
    panel.to_csv(out / "panel.csv", index=False)
    hospitals = pd.read_csv(ROOT / cfg["data"]["crosswalk"]).merge(data.continuity(panel), on="hospital")
    hospitals.to_csv(out / "hospitals.csv", index=False)
    print(f"panel: {panel.hospital.nunique()} hospitals, {len(panel)} hospital-months", flush=True)

    design_cfg, f_cfg = cfg["design"], cfg["features"]
    d = F.add_features(panel, design_cfg["targets"], f_cfg["target_lags"], f_cfg["indicators"], cfg["lstm"]["window"])
    n_months = cfg.get("quick_months", 12)
    dev_months = month_starts(design_cfg["development_year"], n_months)
    eval_months = [m for y in design_cfg["evaluation_years"] for m in month_starts(y, n_months)]
    trials = {f: cfg["tuning"]["trials_slow"] if f in ("Random forest", "LSTM") else cfg["tuning"]["trials"] for f in TUNED}
    workers = cfg["run"]["workers"]
    explain_cfg = explain.Settings(cfg["explain"]["shap_background"], cfg["explain"]["shap_permutations"], cfg["explain"]["lime_samples"])

    record = {"targets": {}}
    tables = {k: [] for k in ("scorecard", "intervals", "per_hospital", "ablation", "trials", "shap", "lime", "lime_fit", "importance", "coefficients", "local")}
    for target in design_cfg["targets"]:
        indicators, missing = F.usable_indicators(d, target, f_cfg["indicators"], design_cfg["development_year"], f_cfg["max_missing_share"])
        design = Design(target, f_cfg["target_lags"], indicators, cfg["lstm"]["window"], cfg["seed"], cfg["lstm"]["seeds"], design_cfg["local_min_months"])
        reference, benchmark_mae = choose_reference(d, design, dev_months)
        print(f"{target}: reference benchmark is '{reference}' (lowest MAE in {design_cfg['development_year']})", flush=True)
        print(f"{target}: tuning on {design_cfg['development_year']}", flush=True)
        main, ablation = methods(indicators)
        chosen, trial_log = tune(d, design, dev_months, trials, workers, [m for m in main if not m.local])
        tables["trials"].append(trial_log)

        print(f"{target}: forecasting {len(eval_months)} months", flush=True)
        parts = Parallel(n_jobs=workers)(delayed(forecast_month)(d, m, design, chosen, main, ablation, explain_cfg) for m in eval_months)
        P = pd.concat([p["predictions"] for p in parts], ignore_index=True)
        P.to_csv(out / f"forecasts_{target}.csv", index=False)
        for key in ("shap", "lime", "lime_fit", "importance", "coefficients"):
            tables[key].append(pd.concat([p[key] for p in parts], ignore_index=True).assign(target=target))

        scale = seasonal_naive_scale(panel, target, tuple(design_cfg["mase_scale_months"]))
        scale_before = seasonal_naive_scale(panel, target, tuple(design_cfg["mase_scale_months_before_pandemic"]))
        names = BASELINES + [m.name for m in main]
        lstm_runs = [c for c in P.columns if ", seed " in c]
        for period, rows in [("2023-2025", P)] + [(str(y), P[P.month.dt.year == y]) for y in design_cfg["evaluation_years"]]:
            for m in names + lstm_runs:
                tables["scorecard"].append({"target": target, "years": period, "method": m, **score(rows, m, scale, reference, scale_before)})
            for m in [a.name for a in ablation]:
                tables["ablation"].append({"target": target, "years": period, "method": m, **score(rows, m, scale, reference, scale_before)})
        ci = block_bootstrap(P, names, cfg["bootstrap"]["reps"], cfg["bootstrap"]["block_months"], cfg["seed"], reference).assign(target=target, years="2023-2025")
        tables["intervals"].append(ci)
        for (hospital, m), rows in P.melt(id_vars=["hospital", "month", "actual"], value_vars=names, var_name="method").groupby(["hospital", "method"]):
            e = rows.value - rows.actual
            tables["per_hospital"].append({"target": target, "hospital": hospital, "method": m, "MAE": e.abs().mean(), "WAPE": 100 * e.abs().sum() / rows.actual.sum(), "median_actual": rows.actual.median()})
        pairs = {m.name: m.family for m in main if m.local}
        tables["local"] += [{"target": target, **row} for row in like_for_like(P, pairs, reference)]
        record["targets"][target] = {"reference_benchmark": reference, "benchmark_development_MAE": benchmark_mae, "indicators": indicators, "indicator_missing_share": missing, "chosen": chosen,
                                     "training_rows_first_month": int(len(d[d.month < eval_months[0]].dropna(subset=design.required()))),
                                     "forecasts": int(len(P))}

    scorecard = pd.DataFrame(tables["scorecard"]).merge(pd.concat(tables["intervals"]), on=["target", "years", "method"], how="left")
    scorecard.to_csv(out / "scorecard.csv", index=False)
    pd.DataFrame(tables["ablation"]).to_csv(out / "ablation.csv", index=False)
    pd.DataFrame(tables["per_hospital"]).to_csv(out / "per_hospital.csv", index=False)
    pd.DataFrame(tables["local"]).to_csv(out / "per_hospital_models.csv", index=False)
    pd.concat(tables["trials"]).to_csv(out / "tuning_trials.csv", index=False)
    sh, lime, lime_fit = (pd.concat(tables[k], ignore_index=True) for k in ("shap", "lime", "lime_fit"))
    trees = sh.model.str.removesuffix(DAILY).isin(TREES)
    sh[trees].drop(columns="explainer").to_csv(out / "shap_values.csv", index=False)
    sh[~trees].to_csv(out / "shap_values_glm_lstm.csv", index=False, float_format=ROUNDED)
    lime.to_csv(out / "lime_values.csv", index=False, float_format=ROUNDED)
    lime_fit.to_csv(out / "lime_fit.csv", index=False, float_format=ROUNDED)
    explain.summary(sh, lime).to_csv(out / "explanation_summary.csv", index=False)
    explain.agreement(sh, lime, lime_fit).to_csv(out / "explanation_agreement.csv", index=False)
    pd.concat(tables["importance"]).to_csv(out / "permutation_importance.csv", index=False)
    pd.concat(tables["coefficients"]).to_csv(out / "linear_coefficients.csv", index=False)

    record.update({"config": cfg, "started": started.isoformat(timespec="seconds"), "runtime_minutes": round((time.time() - t0) / 60, 1),
                   **code, "python": platform.python_version(), "platform": platform.platform(),
                   "packages": {p: version(p) for p in PACKAGES}, "data_sha256": checksums, "data_portal": data.dataset_info(raw),
                   # a later run of the same code and data can be checked against these, file by file
                   "results_sha256": {f.name: data.sha256(f) for f in sorted(out.glob("*.csv"))}})
    (out / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    print(f"done in {record['runtime_minutes']} minutes", flush=True)
