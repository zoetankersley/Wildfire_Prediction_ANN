# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

A team class project on California wildfires (2016–2020, FPA FOD-Attributes data). The main task
is a **large-fire watch list**: a TensorFlow/Keras MLP gives each newly discovered fire a risk
score for reaching **1,000 acres**. At the end of each discovery day, the riskiest 10% of that day's
fires are flagged. The MLP is the main model because the course assignment is to build a neural
network. Logistic regression, random forest and gradient boosting are reference models, and they
currently score higher. Report that honestly; don't treat it as a bug to fix.

- **Main test (2020 daily replay):** train on fires discovered in 2016–2018, skip 2019 as a gap,
  score the fires discovered in 2020. The headline metric is **large fires caught out of 98** on the
  daily top-10% list. Also report PR-AUC (average precision), ROC-AUC and the random-picking
  reference (about 10.6 caught).
- **Feature groups for the watch list** (built in `forward_setup()` in `src/rank_forward.py` from
  lists in `src/data.py`): `location_season`, `terrain_land_cover`, `terrain_land_cover_stations`.
  Full-day weather, weather normals, satellite greenness and owner metadata are left out on purpose,
  because they may not be known when a fire is discovered.

**Earlier work (kept for reference, not the focus):** an MLP regressor on `log1p(FIRE_SIZE)`
(scored by held-out log RMSE) and an MLP size-class classifier on `TARGET` (A, B, C, D-E, F-G,
scored by macro F1 and balanced accuracy), with ablations over the `model1_weather`,
`model2_weather_veg` and `model3_all` groups on the saved regional split.

## Layout

```
src/
  data.py                    # Single source of truth: paths, feature groups, splits, preprocessing
  rank_forward.py            # 2020 daily replay setup and the daily top-10% review rule
  train_mlp_watchlist.py     # Main model: tune the watch-list MLP on earlier years, score 2020
  rank_forward_baselines.py  # Reference models (logistic, forest, gradient boosting) in the same replay
  rank_eval.py               # Out-of-fold ranking evaluation (region/year/random folds) with region bootstrap
  predictions.py / report.py # Save per-fire predictions and build the results report
  labels.py                  # Readable column names for plots and tables only
  evaluate.py                # Regression metrics (earlier work)
  models.py                  # Baseline classifiers (dummy, logistic, random forest)
  mlp.py / train_mlp.py      # Earlier work: MLP regressor and its runner
  mlp_classifier.py / train_mlp_classifier.py   # Earlier work: MLP size-class classifier and its runner
  train_baselines.py         # Earlier work: regression and classification baselines
  explain.py                 # Empty placeholder for explainability work
notebooks/
  data_cleaning -> data_splitting -> eda          # Build the data and explore it
  watchlist_results_summary.ipynb                 # All watch-list results in one place (reads results/)
  baseline_ranking_comparison.ipynb               # Reference models on the 2020 replay
  baseline_ranking_other_years.ipynb              # Reference models on other years and in cross-validation
  baseline_model_performance.ipynb / model_comparison.ipynb / results.ipynb   # Earlier regression/classification work
docs/                        # data_dictionary.md, saved region split, ranking plan and report, classifier JSON
results/                     # Result JSON (watch list and baselines) and summary_table.md
figures/                     # Figures shown in the README and presentation
.github/                     # Issue templates (feature, experiment, chore) and the PR template
data/                        # Git-ignored. Raw CSVs and cleaned Parquet files live here locally
```

## Setup and commands

Run everything from the repo root as modules (`python -m src.…`). The code uses relative imports.
Use one CPU thread (`OMP_NUM_THREADS=1`) so runs are reproducible.

```sh
python -m venv .venv && source .venv/bin/activate   # Python 3.13 works with TensorFlow on Apple Silicon
python -m pip install -r requirements.txt

# Watch list (main results)
OMP_NUM_THREADS=1 python -m src.train_mlp_watchlist      # MLP: tune, then score 2020 (about 6 min)
OMP_NUM_THREADS=1 python -m src.rank_forward_baselines   # reference models (about 30 s)
OMP_NUM_THREADS=1 python -m src.rank_forward             # gradient-boosting replay by feature group

# Earlier work
python -m src.train_baselines --output results/baselines.json
python -m src.train_mlp                  # saves mlp_results.json in the repo root
python -m src.train_mlp_classifier --output docs/mlp_classifier_results.json

# Quick check before a full run:
python -m src.train_mlp_watchlist --random-trials 0 --val-seeds 42 --seeds 42 43
```

There is no test suite or linter configured. To check a change, run the quick command above.

## Data

- Runners default to `data/clean_ca_2016_2020_audited.parquet` (`DATA_PATH` in `src/data.py`).
  It is built by `notebooks/data_cleaning.ipynb` from yearly raw CSVs named like
  `data/2020_FPA_FOD_cons.csv`. Data files are git-ignored (`data/`, `*.csv`, `*.parquet`).
  Never commit them.
- If the audited Parquet is missing, stop and tell the user. Do not point the runners at an older
  file such as `clean_ca_2016_2020.parquet` without asking, because results would no longer be
  comparable.
- `docs/data_dictionary.md` describes every column. Temperatures are in Kelvin. Land cover and
  EVT columns are one-hot (`LC_*`, `EVT_*`) and are picked up automatically by `feature_sets()`.

## Rules for experiments

These rules keep the MLP and reference-model numbers comparable. Do not change them silently.

1. **Never tune on 2020.** The watch-list MLP is tuned on rolling earlier-year folds
   (2016 → 2017, 2016–17 → 2018, 2016–18 → 2019) and scores 2020 once with the frozen setting.
   Reference models face exactly the same replay: same fires, same features, same daily rule.
2. **Don't leak information.** Fit imputers, scalers and class weights on training rows only.
   Never use `FIRE_SIZE`, `FIRE_SIZE_CLASS`, `TARGET`, containment dates or anything recorded after
   discovery as an input.
3. **Keep the saved regional split for earlier work.** `split(df, seed=42)` must match
   `docs/region_split_seed42.json` (`check_saved_split()`). Do not regenerate or edit that file
   unless the team asks.
4. **Load data the same way everywhere.** New runners go through `load_experiment()` (and
   `forward_setup()` for the watch list), so every result records the same rows, feature lists,
   data SHA-256 and split.
5. **Make runs reproducible.** Keep seeds explicit, keep
   `tf.config.experimental.enable_op_determinism()` and single-threaded TF, and record the config,
   git commit and package versions in the output JSON, as the existing runners do. Package versions
   are pinned in `requirements.txt`; change a pin only through its own issue.
6. **Report spread.** Give mean ± std over seeds, next to the random-picking (watch list) or dummy
   (earlier work) reference. With only 98 large fires in 2020, call gaps of a few fires "too close
   to call".
7. **Define features in one place.** Add or move features by editing the lists in `src/data.py`,
   not by hard-coding columns in runners or notebooks. Keep `docs/data_dictionary.md` in sync.

## Code style

- Keep code plain and readable for a student team. Use short functions with one-line docstrings,
  and comments that explain *why*. Avoid needless abstraction.
- Put shared logic in `src/` and import it in notebooks (`from src.data import load`) instead of
  copying it.
- Hyperparameters live in frozen dataclasses (`WatchlistConfig`, `MLPConfig`, `ClassifierConfig`).
  Add new knobs there with a default that keeps current behavior.
- Save figures used in the README or presentation to the top-level `figures/` folder, from code
  that is committed alongside them.
- Clear notebook outputs that contain huge tables, and avoid committing notebooks that need
  re-run data you don't have.

## Git workflow

- `main` is protected: every change goes through a PR with at least one approval from someone
  other than the author.
- **One issue, one PR.** Open the issue first with the matching template in `.github/ISSUE_TEMPLATE/`
  (feature, experiment or chore). Work on a branch named after the change, and keep PRs under
  about 300 changed lines.
- Fill in every section of `.github/pull_request_template.md`, including `Closes #<issue>`, the
  coding model and an agent-session summary. Only change what the issue asks for.
- Disclose AI use. End AI-assisted commit messages with a `Co-Authored-By:` line naming the model,
  and reference the issue in the commit subject (e.g. "(issue #36)").
- If you regenerate result JSON, commit it in the same PR as the code change that produced it,
  and note the data hash.
