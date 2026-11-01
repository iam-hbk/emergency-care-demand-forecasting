# Self-audit

The study audited 60 published forecasting studies of emergency care demand. 41 of them could be read in full. This repository is scored on the same checks. The last column shows how many of the 41 studies met each check.

| Check | This repository | Where | Studies meeting it |
|---|---|---|---|
| Data public | Yes. Open portal data, with the snapshot used kept in the repository | `data/raw/`, `data/README.md` | 8 of 41 |
| Code shared | Yes. All code, MIT licence | `src/edforecast/` | 11 of 41 |
| Model settings reported in full | Yes. Search spaces, every trial and the chosen values | `models.suggest`, `results/tuning_trials.csv`, `results/run.json` | 9 of 34 that fit ML or deep learning |
| Naive benchmark | Yes. Last month, three-month mean, same month last year | `evaluate.baselines` | 14 of 41 |
| Rolling-origin test | Yes. 36 monthly origins, each trained only on earlier months | `evaluate.split`, `tests/test_pipeline.py` | 12 of 41 |
| Explainability | Yes. TreeSHAP for every forecast of both tree models, permutation importance, indicator ablation, linear coefficients | `results/shap_values.csv`, `results/permutation_importance.csv`, `results/ablation.csv` | 17 of 41 (SHAP: 8) |
| Public data, code and explainability together | Yes | | 3 of 41 |
| All five: data, code, explainability, naive benchmark, rolling origin | Yes | | 0 of 41 |

## Further steps, beyond the audit checks

| Practice | How |
|---|---|
| Inputs can be checked | SHA-256 checksums for every raw file; a run stops if one changed |
| One command | `uv run edforecast run` goes from raw files to every table and figure |
| Pinned environment | `uv.lock` pins every package; `results/run.json` records the versions used |
| Fixed randomness | One seed in `config.toml`; seeded Optuna sampler; five LSTM seeds reported one by one and as their mean |
| Tuning kept apart from testing | Settings chosen on 2022 only; the test years are never used for a choice |
| Leakage tested | A test scrambles all data from a cut-off month on and checks that no earlier input changes |
| Data changes documented | Every cleaning rule is written in `data/README.md`, with counts of rows affected |
| Uncertainty reported | 95% intervals from a paired block bootstrap over months |
| Run recorded | `results/run.json`: config, chosen settings, package versions, data hashes, code hash, git commit, run time |

## Limits

- **Reporting delay.** The inputs for month t are values from month t-1. The portal publishes about one month late and marks its last two months as provisional, so a real forecast made at the start of month t might not have the t-1 values yet. Results here are for a forecaster who has them.
- **Hardware.** Identical numbers are expected on the same platform and package versions. Other processors may change the last digits (see README).
- **Snapshot.** The data are fixed at the 29 September 2026 download. Later downloads will differ where the portal revised past months.
