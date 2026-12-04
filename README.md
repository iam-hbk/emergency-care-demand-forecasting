# Forecasting emergency care demand from routine hospital data

One-month-ahead forecasts of emergency department demand for 35 Portuguese public hospitals, built from the open monthly indicators of the SNS Transparency Portal. Statistical, machine learning and deep learning models are compared with simple benchmarks, and every forecast of every pooled model is explained with SHAP and with LIME.

This is the code for objective 3 of a master's study at the University of Johannesburg (Centre for Applied Data Science): *Forecasting emergency care demand using routine health service data*. The study looks at how reproducible and explainable published forecasting models are. This repository applies the same checks to its own work: open data, open code, reported settings, naive benchmarks, a rolling-origin test and an explanation of every forecast. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the exact package versions in `uv.lock`.

```bash
git clone https://github.com/iam-hbk/emergency-care-demand-forecasting
cd emergency-care-demand-forecasting
uv sync
uv run edforecast verify     # the data files match their checksums
uv run pytest                # 27 tests, about 25 seconds
uv run edforecast run        # everything in results/, 3 to 5 hours on 6 cores
```

Two full runs took about 3 and 4.5 hours on a laptop that was also in use. A repeat run on a busier laptop took much longer (see "Same numbers on another machine").

`uv run edforecast run --quick` goes through every step with two months per year and two tuning trials, in about 5 minutes. Use it to check a change before a full run. Its output goes to `results-quick/`, which git ignores.

The notebook [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) reads `results/` and explains the results. It fits no models, so it opens in seconds.

## What the pipeline does

| Step | Code | Output |
|---|---|---|
| Check the five portal files against `data/raw/SHA256SUMS` | `data.verify` | stops if any file changed |
| Turn the portal's year-to-date running totals into monthly counts. A month whose running total did not move or fell becomes missing, with the months on either side of it in the same year | `data.ytd_to_monthly` | `results/panel.csv` |
| Join each hospital's names across the 2024 reorganisation | `data.apply_crosswalk`, `data/crosswalk.csv` | `results/hospitals.csv` |
| Build scale-free inputs from months before the forecast month | `features.add_features` | |
| Tune each pooled model on 2022 only, in count form and in daily-rate form (Optuna, seeded) | `tune.tune` | `results/tuning_trials.csv` |
| Forecast every month of 2023 to 2025 from all earlier months | `evaluate.forecast_month` | `results/forecasts_*.csv` |
| Choose the reference benchmark: the simple rule with the lowest error on 2022 | `evaluate.choose_reference` | `results/run.json` |
| Score: MAE, RMSE, MAPE, WAPE, MASE on two scales, with block-bootstrap intervals against the reference benchmark | `evaluate.score`, `evaluate.block_bootstrap` | `results/scorecard.csv` |
| Compare each per-hospital model with its pooled version on the same hospital-months | `evaluate.like_for_like` | `results/per_hospital_models.csv` |
| Remove each indicator in turn | `evaluate.methods` | `results/ablation.csv` |
| Explain every forecast of the 12 pooled models with SHAP | `explain.shap_values` | `results/shap_values.csv` (tree models), `results/shap_values_glm_lstm.csv` |
| Explain the same forecasts with LIME | `explain.lime_values` | `results/lime_values.csv`, `results/lime_fit.csv` |
| Compare the two methods, model by model | `explain.summary`, `explain.agreement` | `results/explanation_summary.csv`, `results/explanation_agreement.csv` |
| Permutation importance for the tree models | `evaluate._permutation` | `results/permutation_importance.csv` |
| Record versions, settings, data hashes, run time and a checksum of every result file | `pipeline.run` | `results/run.json` |

## Design

| Choice | Value |
|---|---|
| Unit | hospital-month, 35 hospitals that report from January 2013 |
| Outcome | emergency cases: attendances triaged red, orange or yellow (Manchester Triage System). All attendances are reported as a second outcome |
| Horizon | one month ahead |
| Test | rolling origin: each month of 2023 to 2025 is forecast by models trained on all earlier months |
| Tuning | 2022 only. Model settings and the reference benchmark are never chosen on the test years |
| Missing values | not imputed. One exception: inside the 12-month window the LSTM reads, a gap of up to three months is filled with the last value known at the time |
| Inputs | the outcome 1, 2, 3 and 12 months before, calendar, and last month's patient days, outpatient consultations, discharges, beds and bed occupancy |
| Benchmarks | last month, mean of the last three months, same month last year. The first two also adjusted for the days in the month: the daily rate is carried forward and multiplied by the days in the forecast month |
| Reference benchmark | the benchmark with the lowest MAE on 2022. Every model is compared with it |
| MASE | scaled by the same-month-last-year error over 2014 to 2022, and again over 2014 to 2019, because the pandemic years inflate the first scale |
| Models | linear, ridge and Poisson regression; random forest; gradient boosting; LSTM (mean of 5 seeds); local linear and local gradient boosting (one model per hospital) |
| Model forms | each pooled model is fitted twice. In count form it forecasts the monthly count and gets the days in the month as an input. In daily-rate form (`, daily rate` in the results) every monthly total is divided by the days in its month, the model forecasts attendances per day, and the forecast is multiplied by the days in the forecast month |

Every setting is in [config.toml](config.toml). The search spaces are in `models.suggest`.

The day-adjusted benchmarks and the daily-rate form of each model were added after a first full run, so the test years had been seen by then. On 2022 alone, gradient boosting did not have the lowest error. The results call gradient boosting the model with the lowest observed error on the test years. For both outcomes the 95% interval for its difference from the reference benchmark includes zero. The limits are listed in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Explanations

Each of the 12 pooled models is explained twice, on the same 36 months of test forecasts. The per-hospital models and the ablation models are not explained.

| Model | SHAP method | Why |
|---|---|---|
| Random forest, gradient boosting | TreeSHAP | exact for trees |
| Linear and ridge regression | slope times the input's distance from its training mean | the exact SHAP value of a linear model |
| Poisson GLM, LSTM | permutation SHAP against 50 training rows, 10 orderings per forecast | no exact method exists for them. The seed is fixed |

SHAP values are in the model's own units: 0.03 moves the forecast by 3% of the hospital's normal level. For every forecast, the base value plus the sum of the SHAP values equals the forecast. A test checks this for each kind of model.

LIME fits a straight line to the model around one forecast. It draws 2,000 sets of inputs from the spread of the training data and gives the most weight to the sets closest to that forecast. `lime_values.csv` gives each input's effect on the same scale as a SHAP value. `lime_fit.csv` gives the fit of that line (R²) and LIME's own estimate of the forecast. A low R² means the line is a poor copy of the model at that point, and the LIME effects should be read with care.

The LSTM reads 12 months of each series. Its 12 contributions per series are added, so its tables have one row per series (`..._window`). The LSTM forecast is the mean of five seeds, and the explanation is of that mean.

## Data

The data are the portal's CSV exports as downloaded on 29 September 2026, kept unchanged in `data/raw/`. The portal revises recent months, so a new download gives slightly different numbers. That is why the snapshot is part of the repository. `uv run edforecast download` fetches the current files and rewrites the checksums. See [data/README.md](data/README.md) for the sources, the cleaning rules and the terms of use.

Source: SPMS, Portal da Transparência do SNS, https://transparencia.sns.gov.pt. Reuse is allowed under Lei n.º 26/2016 if the source is cited and changes are identified. The changes are listed in `data/README.md`.

## Same numbers on another machine

Seeds are fixed, including those of permutation SHAP and LIME. Optuna runs its trials one after another, and each forecast month is a separate task that does not depend on the number of workers. On the same platform and package versions a rerun gives the same files. On a different processor or operating system, floating-point details in PyTorch and scikit-learn can move the last digits. Compare `results/run.json` (`code_sha256`, `data_sha256`, `packages`) before comparing numbers.

`results/run.json` also holds the checksum of every result file, under `results_sha256`. A rerun writes its own `run.json`, so the two lists can be compared file by file. This was done once: the final code was run twice on the same machine, and all 17 result files were identical. The record of the second run is in `docs/repeat_run.json`. The first run took 270.7 minutes. The second took 927.4 minutes on a laptop that was not left undisturbed, so it is not a typical run time.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Data: the portal's terms, above. To cite this work, see [CITATION.cff](CITATION.cff).
