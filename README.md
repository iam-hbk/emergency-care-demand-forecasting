# Forecasting emergency care demand from routine hospital data

One-month-ahead forecasts of emergency department demand for 35 Portuguese public hospitals, built from the open monthly indicators of the SNS Transparency Portal. Statistical, machine learning and deep learning models are compared with simple benchmarks, and the forecasts are explained with SHAP.

This is the code for objective 3 of a master's study at the University of Johannesburg (Centre for Applied Data Science): *Forecasting emergency care demand using routine health service data*. The study looks at how reproducible and explainable published forecasting models are. This repository applies the same checks to its own work: open data, open code, reported settings, naive benchmarks, a rolling-origin test and an explanation of every forecast. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the exact package versions in `uv.lock`.

```bash
git clone https://github.com/iam-hbk/emergency-care-demand-forecasting
cd emergency-care-demand-forecasting
uv sync
uv run edforecast verify     # the data files match their checksums
uv run pytest                # 14 tests, about 20 seconds
uv run edforecast run        # everything in results/, about 40 minutes on 6 cores
```

`uv run edforecast run --quick` goes through every step with two months per year and two tuning trials, in about 3 minutes. Use it to check a change before a full run. Its output goes to `results-quick/`, which git ignores.

The notebook [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) reads `results/` and explains the results. It fits no models, so it opens in seconds.

## What the pipeline does

| Step | Code | Output |
|---|---|---|
| Check the five portal files against `data/raw/SHA256SUMS` | `data.verify` | stops if any file changed |
| Turn the portal's year-to-date running totals into monthly counts | `data.ytd_to_monthly` | `results/panel.csv` |
| Join each hospital's names across the 2024 reorganisation | `data.apply_crosswalk`, `data/crosswalk.csv` | `results/hospitals.csv` |
| Build scale-free inputs from months before the forecast month | `features.add_features` | |
| Tune each model family on 2022 only (Optuna, seeded) | `tune.tune` | `results/tuning_trials.csv` |
| Forecast every month of 2023 to 2025 from all earlier months | `evaluate.forecast_month` | `results/forecasts_*.csv` |
| Score: MAE, RMSE, MAPE, WAPE, MASE, with block-bootstrap intervals | `evaluate.score`, `evaluate.block_bootstrap` | `results/scorecard.csv` |
| Remove each indicator in turn | `evaluate.methods` | `results/ablation.csv` |
| Explain the tree models: TreeSHAP and permutation importance | `evaluate._shap`, `evaluate._permutation` | `results/shap_values.csv` |
| Record versions, settings, data hashes and run time | `pipeline.run` | `results/run.json` |

## Design

| Choice | Value |
|---|---|
| Unit | hospital-month, 35 hospitals that report from January 2013 |
| Outcome | emergency cases: attendances triaged red, orange or yellow (Manchester Triage System). All attendances are reported as a second outcome |
| Horizon | one month ahead |
| Test | rolling origin: each month of 2023 to 2025 is forecast by models trained on all earlier months |
| Tuning | 2022 only, never the test years |
| Inputs | the outcome 1, 2, 3 and 12 months before, calendar, and last month's patient days, outpatient consultations, discharges, beds and bed occupancy |
| Benchmarks | last month, mean of the last three months, same month last year |
| Models | linear, ridge and Poisson regression; random forest; gradient boosting; LSTM (mean of 5 seeds); local linear and local gradient boosting (one model per hospital) |

Every setting is in [config.toml](config.toml). The search spaces are in `models.suggest`.

## Data

The data are the portal's CSV exports as downloaded on 29 September 2026, kept unchanged in `data/raw/`. The portal revises recent months, so a new download gives slightly different numbers. That is why the snapshot is part of the repository. `uv run edforecast download` fetches the current files and rewrites the checksums. See [data/README.md](data/README.md) for the sources, the cleaning rules and the terms of use.

Source: SPMS, Portal da Transparência do SNS, https://transparencia.sns.gov.pt. Reuse is allowed under Lei n.º 26/2016 if the source is cited and changes are identified. The changes are listed in `data/README.md`.

## Same numbers on another machine

Seeds are fixed, Optuna runs its trials one after another, and each forecast month is a separate task that does not depend on the number of workers. On the same platform and package versions a rerun gives the same files. On a different processor or operating system, floating-point details in PyTorch and scikit-learn can move the last digits. Compare `results/run.json` (`code_sha256`, `data_sha256`, `packages`) before comparing numbers.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Data: the portal's terms, above. To cite this work, see [CITATION.cff](CITATION.cff).
