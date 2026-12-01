# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

A team class project that predicts California wildfire size (2016–2020, FPA FOD-Attributes
data) with a TensorFlow/Keras MLP, compared against scikit-learn baselines. There are two tasks:

- **Regression:** predict `log1p(FIRE_SIZE)`. The main metric is held-out log RMSE.
- **Classification:** predict the `TARGET` size class (A, B, C, D-E, F-G, i.e. NWCG classes with
  D/E and F/G merged). The main metric is macro F1. Also report balanced accuracy. Plain accuracy
  is misleading because the classes are heavily imbalanced.

Both tasks run a feature ablation over the groups in `src/data.py`:
`model1_weather`, `model2_weather_veg` and `model3_all` (plus `model4_human`, which is defined
but not yet used by the runners).

## Layout

```
src/
  data.py                  # Single source of truth: paths, feature groups, splits, preprocessing
  labels.py                # Readable column names for plots and tables only
  evaluate.py              # Regression metrics (log space and acres)
  models.py                # Baseline classifiers (dummy, logistic, random forest)
  mlp.py / train_mlp.py    # Keras MLP regressor and its tuning/ablation runner
  mlp_classifier.py / train_mlp_classifier.py   # Keras MLP classifier and its runner
  train_baselines.py       # Regression and classification baselines
  explain.py               # Empty placeholder for explainability work
notebooks/                 # data_cleaning -> data_splitting -> eda -> baselines / model_comparison
docs/                      # data_dictionary.md, saved region split, MLP result JSON
results/                   # Baseline result JSON
figures/                   # EDA figures produced by notebooks/eda.ipynb
data/                      # Git-ignored. Raw CSVs and cleaned Parquet files live here locally
```

## Setup and commands

Run everything from the repo root as modules (`python -m src.…`). The code uses relative imports.

```sh
python -m venv .venv && source .venv/bin/activate   # Python 3.13 works with TensorFlow on Apple Silicon
python -m pip install -r requirements.txt

python -m src.train_baselines --output results/baselines.json
python -m src.train_mlp                  # saves mlp_results.json in the repo root
python -m src.train_mlp_classifier --output docs/mlp_classifier_results.json

# Quick check before a full run:
python -m src.train_mlp --random-trials 0 --seeds 42 --max-epochs 5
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

These rules keep the baseline and MLP numbers comparable. Do not change them silently.

1. **Use the regional split.** `split(df, seed=42)` holds out whole 0.5° grid blocks (`REGION`).
   `check_saved_split()` must match `docs/region_split_seed42.json`. Do not regenerate or edit
   that file unless the team asks. Other splits (`temporal_split`, `random_split`,
   `combined_split`, `cv_folds`) are for side comparisons only.
2. **Don't leak information.** Fit imputers, scalers and class weights on training rows only
   (`prepare_features`, `class_weights`). Tune and early-stop on validation data. Score test data
   only in the final multi-seed runs.
3. **Load data the same way everywhere.** New runners should go through `load_experiment()` and
   `experiment_features()`, so every result records the same rows, feature lists, data SHA-256
   and split.
4. **Make runs reproducible.** Keep seeds explicit, keep
   `tf.config.experimental.enable_op_determinism()` and single-threaded TF, and record the config,
   git commit and package versions in the output JSON, as the existing runners do.
5. **Report spread.** Give mean ± std over seeds, next to the dummy or mean-predictor reference.
6. **Define features in one place.** Add or move features by editing the lists in `src/data.py`,
   not by hard-coding columns in runners or notebooks. Keep `docs/data_dictionary.md` in sync.

## Code style

- Keep code plain and readable for a student team. Use short functions with one-line docstrings,
  and comments that explain *why*. Avoid needless abstraction.
- Put shared logic in `src/` and import it in notebooks (`from src.data import load`) instead of
  copying it.
- Hyperparameters live in frozen dataclasses (`MLPConfig`, `ClassifierConfig`). Add new knobs
  there with a default that keeps current behavior.
- Clear notebook outputs that contain huge tables, and avoid committing notebooks that need
  re-run data you don't have.

## Git workflow

- Several teammates share this repo. Work on a feature branch and open a PR into `main`.
  Don't push to `main` directly. Branches are often named after issues (e.g. `8-baseline-models`).
- Reference the GitHub issue in commits or PRs when there is one (e.g. "issue #9").
- If you regenerate result JSON, commit it in the same PR as the code change that produced it,
  and note the data hash.
