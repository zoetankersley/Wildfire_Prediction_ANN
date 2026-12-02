# Wildfire_Prediction_ANN

Yay!

## Large-fire watch list

On historical California fires, the original model caught 166 of the 320 fires
that reached 1,000 acres when it flagged 4,357 fires for review. Adding raw
features while leaving out owner raised the average to about 189 large fires
caught at the same review budget. See the
[ranking results](docs/large_fire_ranking_results.md) for the comparison and its limits.

Compare historical review budgets of 5%, 10%, and 20% using the saved results.

```sh
python -m src.review_budget --budget 10
```

## MLP regression and feature ablation

The MLP uses TensorFlow/Keras. From the repository root, use a Python
environment supported by TensorFlow (for example, Python 3.13 on Apple
Silicon) to install the dependencies and run the experiment:

```sh
python -m pip install -r requirements.txt
python -m src.train_mlp
```

Results are saved to `mlp_results.json` in the repository root by default. Pass `--output` to
save them somewhere else.

Useful flags: `--seeds 42 43 44` (training seeds), `--random-trials 20`
(random-search configs), `--max-epochs`, `--patience`. For a quick check use
`--random-trials 0 --seeds 42`.

Both runners default to `data/clean_ca_2016_2020_audited.parquet`. To build it,
place one raw CSV per year from 2016 through 2020 under `data/`, using names
such as `2020_FPA_FOD_cons.csv`, and run `notebooks/data_cleaning.ipynb`.
The notebook checks year coverage, unique fire IDs, and the saved regional
split before writing the new file. Each runner records the input SHA-256 and
feature lists. Use the same file for fresh baseline and MLP results.

### Method

- **Target:** `log1p(FIRE_SIZE)`. Acre-scale errors use inverse-transformed
  predictions clipped at zero.
- **Split:** the regional split from `split(df, seed=42)`, the same one saved in
  `docs/region_split_seed42.json`. Whole regions are held out. The runner checks
  its regions against that file and fails if they differ. Median imputation and
  scaling use training rows only.
- **Network:** input, two ReLU hidden layers (64, 32), one output. AdamW, MSE
  loss (Huber also tried), early stopping on validation log RMSE with the best
  epoch's weights restored.
- **Ablation:** Model 1 weather, Model 2 weather + vegetation, Model 3 weather +
  vegetation + geography.
- **Tuning:** done on Model 3 with the first seed, using validation data only.
  Nine named one-at-a-time variations (loss, width, depth, learning rate,
  batch size, dropout, weight decay, batch norm) plus a seeded random search over
  width, depth (1-4), learning rate, batch size, loss, dropout, weight decay and
  batch norm. The config with the lowest validation log RMSE is frozen.
- **Final runs:** Models 1-3 each train with the frozen config over several
  seeds. Held-out metrics are reported as mean and standard deviation.
- **Reference:** the JSON also holds the metrics of predicting the training mean,
  which any model must beat.
- **Reproducibility:** `mlp_results.json` stores seeds, every config, the
  data hash, git commit, package versions, feature lists, per-epoch histories
  and metrics. Runs use deterministic algorithms and one CPU thread.

### Regression results

The regression runner writes held-out log RMSE (mean ± std over seeds) for
each model and the mean-predictor reference to `mlp_results.json`.

## Baseline models

Use the same Parquet path for the baselines and the MLP to compare scores on
identical rows and features.

```sh
python -m src.train_baselines
```

The runner fits all baselines on the training split for each of the three MLP
feature groups and reports validation and held-out test scores.

- Regression uses the training mean, training median, linear regression, and
  random forest. Compare log RMSE with the MLP, using the same feature group.
- Classification uses the training majority class, logistic regression, and
  random forest. It reports accuracy, balanced accuracy, and macro F1.
  The default is the project's `TARGET` label, which merges D/E and F/G.
  Pass `--classification-target FIRE_SIZE_CLASS` for the seven NWCG classes.

Results print as JSON. Pass `--output` with a path to save them. The report
includes the input hash, regional split, and feature lists for comparison with
the MLP report.
