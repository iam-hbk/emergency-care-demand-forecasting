# Self-audit

The study audited 59 published forecasting studies of emergency care demand. 41 of them could be read in full. This repository is scored on the same checks. The last column shows how many of the 41 studies met each check.

| Check | This repository | Where | Studies meeting it |
|---|---|---|---|
| Data public | Yes. Open portal data, with the snapshot used kept in the repository | `data/raw/`, `data/README.md` | 8 of 41 |
| Code shared | Yes. All code, MIT licence | `src/edforecast/` | 11 of 41 |
| Model settings reported in full | Yes. Search spaces, every trial and the chosen values | `models.suggest`, `results/tuning_trials.csv`, `results/run.json` | 9 of 34 that fit ML or deep learning |
| Naive benchmark | Yes. Last month and three-month mean, each with and without an adjustment for the days in the month; same month last year | `evaluate.baselines` | 14 of 41 |
| Rolling-origin test | Yes. 36 monthly origins, each trained only on earlier months | `evaluate.split`, `tests/test_pipeline.py` | 12 of 41 |
| Explainability | Yes. SHAP and LIME for every forecast of all 12 pooled models, with a comparison of the two. Permutation importance, indicator ablation and linear coefficients as well | `results/shap_values.csv`, `results/shap_values_glm_lstm.csv`, `results/lime_values.csv`, `results/explanation_agreement.csv`, `results/permutation_importance.csv`, `results/ablation.csv` | 17 of 41 (SHAP: 8) |
| Public data, code and explainability together | Yes | | 3 of 41 |
| All five: data, code, explainability, naive benchmark, rolling origin | Yes | | 0 of 41 |

## Further steps, beyond the audit checks

| Practice | How |
|---|---|
| Inputs can be checked | SHA-256 checksums for every raw file; a run stops if one changed |
| One command | `uv run edforecast run` goes from raw files to every table and figure |
| Pinned environment | `uv.lock` pins every package; `results/run.json` records the versions used |
| Fixed randomness | One seed in `config.toml`; seeded Optuna sampler; five LSTM seeds reported one by one and as their mean; permutation SHAP and LIME seeded per forecast month |
| Explanations tested | Tests check that the SHAP values of each kind of model add up to its forecast, that a repeat gives the same values, and that LIME recovers the slopes of a linear model |
| Tuning kept apart from testing | Model settings and the reference benchmark are chosen on 2022 only. The day-adjusted benchmarks and the daily-rate form were added after a first full run (see Limits) |
| Leakage tested | A test scrambles all data from a cut-off month on and checks that no earlier input changes |
| Data changes documented | Every cleaning rule is written in `data/README.md`, with counts of rows affected |
| Uncertainty reported | 95% intervals from a paired block bootstrap over months |
| Run recorded | `results/run.json`: config, chosen settings, package versions, data hashes, code hash, git commit, run time, and a checksum of every result file (`results_sha256`) |
| Run repeated | The final code was run twice on the same machine. All 17 result files were identical, checked with `results_sha256`. The record of the second run is in `docs/repeat_run.json` |

## Limits

- **Reporting delay.** The inputs for month t are values from month t-1. The portal publishes about one month late and marks its last two months as provisional, so a real forecast made at the start of month t might not have the t-1 values yet. Results here are for a forecaster who has them.
- **Hardware.** Identical numbers are expected on the same platform and package versions. A repeat run of the final code on the same machine gave 17 identical result files (`docs/repeat_run.json`). Other processors may change the last digits (see README).
- **Snapshot.** The data are fixed at the 29 September 2026 download. Later downloads will differ where the portal revised past months.
- **Benchmarks and the calendar.** A monthly count changes with the length of the month. Models that receive the number of days as an input can look better than a plain last-month or moving-average benchmark for that reason alone. The reference benchmark here carries the daily rate forward, so a model has to add something beyond the calendar to beat it. Each pooled model is also fitted in a daily-rate form that handles the calendar in the same way. In that form gradient boosting has a lower error than the reference benchmark for emergency cases (WAPE 4.99% against 5.26%), and the lower error at 24 of 35 hospitals. The 95% interval for the MAE difference runs from 44 fewer to 6 more cases a month. It includes zero, so the two are not separated.
- **Stalled running totals.** A month whose running total did not move or fell is set to missing, together with the months on either side of it in the same year. One of those neighbours usually holds activity that belongs to another month. In 9 of the 11 such faults in emergency cases, a neighbouring month was about two to six times its usual size. The totals do not say which neighbour, so both are removed. For emergency cases the rule sets 30 hospital-months to missing (11 faults and 19 neighbours), 3 of them in the test years. No general outlier check is applied beyond this rule. After it, 5 of 4,986 reported hospital-months of emergency cases are more than 1.8 times the median of the surrounding 13 months. All five are before 2020, so they are in the training data only, and they were kept.
- **LSTM windows.** Missing values are not imputed, with one exception: inside the 12-month window the LSTM reads, a gap of up to three months is filled with the last value known at the time.
- **Additions after the first test results.** The day-adjusted benchmarks and the daily-rate form of each model were added after a first full run. The test years had been seen by then. On 2022 alone, gradient boosting did not have the lowest error. For emergency cases its 2022 MAE was 470 in daily-rate form, against 429 for the daily-rate LSTM. For all attendances it was 1,087 in count form, against 1,007 for daily-rate ridge regression. Gradient boosting is reported as the model with the lowest observed error on the test years. It is not reported as the best model, and no model is separated from the reference benchmark.
- **Triage coverage.** Among the 28 hospitals that report triage counts in nearly every month, the share of attendances with a triage colour rose from 83% in 2013 to 96% in 2025. The count of emergency cases depends on that coverage as well as on demand. All attendances do not, and are reported as a second outcome.
- **Hospital selection.** The rule uses reporting up to December 2023, which is inside the first test year. It looks only at whether a month was reported. One hospital that was renamed during 2023 is left out for this reason.
- **Form of the model.** The daily-rate form lowers the error of all six models for emergency cases and of five of six for all attendances. Gradient boosting for all attendances has the lower error in count form (WAPE 4.81% against 5.03%). For gradient boosting the 2022 development errors point the same way on both outcomes: daily rate for emergency cases (470 against 487) and count for all attendances (1,087 against 1,130). The scorecard reports both forms for every model and the choice is left to the reader.
- **Explanations.** SHAP is exact for the tree and linear models. For the Poisson GLM and the LSTM it is an estimate from 50 training rows and 10 orderings of the inputs. LIME's straight line fits the linear models, the Poisson GLM and the LSTM closely (median R² above 0.99) but the tree models loosely (0.61 to 0.92 over both outcomes), so LIME is a rougher guide for the trees. `results/lime_fit.csv` has the fit for every forecast. The per-hospital models are not explained.
- **Tuning.** Each search minimises the MAE in cases over all hospitals, so larger hospitals weigh more. The LSTM search uses one seed per trial.
