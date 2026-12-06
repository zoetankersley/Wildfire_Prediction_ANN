# Wildfire Prediction ANN: a large-fire watch list

Fewer than 1% of California wildfires reach 1,000 acres, but those fires cause most of the
burned area. A model that predicts "small" for every fire is very accurate and never finds a
large one. So this project asks a different question. Instead of *"how big will this fire get?"*,
we ask *"which new fires should we watch first?"*

Each model gives every newly discovered fire a risk score. At the end of each discovery day,
the riskiest 10% of that day's fires go on a **watch list**. We score a model by how many of the
fires that later reached 1,000 acres were on its list.

Our main model is a **neural network (MLP)** built with TensorFlow/Keras. Logistic regression,
random forest and gradient boosting serve as reference models. They see the same fires and
features and face the same test.

For a plain-language summary of the project, how it changed along the way and what we found,
see [REPORT.md](REPORT.md).

Data: the FPA FOD-Attributes wildfire records for California, 2016–2020 (43,561 fires). See
[References](#references) for the data sources.

## Headline result: 2020 daily replay

Every model trains on fires discovered in 2016–2018. 2019 is skipped as a gap. The model then
scores the 10,200 fires discovered in 2020, one day at a time. At the end of each day it flags
the top 10% of that day's fires, rounded up. That comes to 1,195 flags over the year (11.7%).
Of the 2020 fires, 98 eventually reached 1,000 acres.

All models use every feature group: location and season, terrain and land cover, and nearby
fire-station counts.

| Model | Large fires caught (of 98) | Share caught | About 1 in N flags is a large fire | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random picking (expected) | 10.6 | 11% | 112 | 0.010 | 0.500 |
| **Neural network (MLP)** | **26.7 ± 2.2** | **27%** | **45** | **0.031** | **0.772** |
| Logistic regression | 27.0 ± 0.0 | 28% | 44 | 0.027 | 0.769 |
| Gradient boosting | 30.2 ± 0.8 | 31% | 40 | 0.046 | 0.796 |
| Random forest | 34.7 ± 0.5 | 35% | 34 | 0.047 | 0.799 |

The ± is the standard deviation over training seeds: 10 seeds for the MLP, 3 for the other
models. It does not include sampling noise from having only 98 large fires. PR-AUC and ROC-AUC
rank all 2020 fires at once and ignore the daily rule. With no skill, PR-AUC equals the share of
large fires (about 0.010).

**What this shows**

- The MLP flags about 12% of fires and catches about 2.5 times as many large fires as random
  review at the same budget.
- On this test the MLP ties logistic regression. It catches fewer large fires than the two tree
  models, about 8 fewer than the random forest. Among the reference models, the random forest also
  led in most other test years and in cross-validation (see
  [baseline_ranking_other_years.ipynb](notebooks/baseline_ranking_other_years.ipynb)). The MLP has
  not been run on those checks yet.
- Terrain and land cover give the MLP its biggest gain, from about 15 to 25 large fires caught.
  Fire-station counts add about one more.

| Features (each row adds to the one above) | MLP | Logistic | Random forest | Gradient boosting |
|---|---:|---:|---:|---:|
| Location and season | 14.6 ± 2.9 | 15.0 | 29.7 ± 1.9 | 19.3 ± 1.2 |
| + terrain and land cover | 25.4 ± 2.2 | 21.0 | 27.7 ± 1.2 | 29.2 ± 0.6 |
| + nearby fire-station counts | 26.7 ± 2.2 | 27.0 | 34.7 ± 0.5 | 30.2 ± 0.8 |

Values are large fires caught out of 98 on the 2020 daily watch list.

**Limits**

- **One test year with few large fires.** 2020 was an extreme fire year. A gap of a few fires
  between models is too close to call.
- **Historical replay.** Each day uses every recorded discovery for that day. Some 2020 fires lie
  in regions that also appear in training. The landscape and fire-station data come from one
  snapshot, which still needs to be checked against what was known in 2020. Live use would need
  timestamped incoming reports.
- **Tuning differs.** The MLP was tuned on earlier years. The tree models use default settings.
- **Watch list, not a detector.** Most flagged fires stay small.

[watchlist_results_summary.ipynb](notebooks/watchlist_results_summary.ipynb) collects all of these
results in one place, with charts.

## The MLP watch-list model

Code: [src/train_mlp_watchlist.py](src/train_mlp_watchlist.py). Results:
[results/large_fire_ranking_mlp.json](results/large_fire_ranking_mlp.json).

- **Target:** a binary label, fire reached at least 1,000 acres. The network outputs a risk score
  used only to rank fires. Some candidate settings also learn the 10, 100 and 5,000-acre cutoffs
  as extra outputs, and still rank by the 1,000-acre output.
- **Inputs:** discovery location and season, terrain, land cover, and counts of nearby fire
  stations. Full-day weather, weather normals, satellite greenness and owner metadata are left
  out, because they may not be known when a fire is discovered.
- **Preprocessing:** median imputation and scaling, fitted on training fires only.
- **Tuning (never on 2020):** each setting trains on earlier years and is scored on the next year
  (2016 → 2017, 2016–17 → 2018, 2016–18 → 2019). Together these years hold about 176 large fires,
  compared with 34 in 2019 alone. We tried a starting setting plus 13 named one-at-a-time changes (class weights,
  epochs, width, depth, dropout, weight decay, quantile scaling, multi-cutoff outputs) plus 24
  seeded random settings. The setting with the best mean validation PR-AUC was frozen.
- **Selected setting:** one hidden layer of 64 ReLU units, dropout 0.2, weight decay 0.01,
  learning rate 3e-4, batch size 512, 20 epochs, balanced class weights, and a single 1,000-acre
  output.
- **Final runs:** the frozen setting trains on 2016–2018 with 10 seeds (42–51) for each feature
  group and scores 2020 once.

## Reproducing the results

Run everything from the repository root. Python 3.13 works with TensorFlow on Apple Silicon.

```sh
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

OMP_NUM_THREADS=1 python -m src.train_mlp_watchlist      # MLP: tune, then score 2020 (about 6 min)
OMP_NUM_THREADS=1 python -m src.rank_forward_baselines   # logistic, random forest, gradient boosting (about 30 s)
OMP_NUM_THREADS=1 python -m src.rank_forward             # gradient-boosting replay by feature group

# Quick check of the MLP runner:
python -m src.train_mlp_watchlist --random-trials 0 --val-seeds 42 --seeds 42 43
```

Then re-run [watchlist_results_summary.ipynb](notebooks/watchlist_results_summary.ipynb) to refresh
the tables and charts.

### Data

The runners read `data/clean_ca_2016_2020_audited.parquet`. To build it, download the five
yearly files `2016_FPA_FOD_cons.csv` through `2020_FPA_FOD_cons.csv` (about 0.9 GB in total) from
the [FPA FOD-Attributes Zenodo record](https://zenodo.org/records/8381129), put them under
`data/` with their names unchanged, and run [data_cleaning.ipynb](notebooks/data_cleaning.ipynb). The notebook checks year coverage, unique
fire IDs and the saved regional split before writing the file. Data files are git-ignored.
Every runner records the input file's SHA-256 and its feature lists, so results from different
runs can be checked against each other. [docs/data_dictionary.md](docs/data_dictionary.md)
describes each column.

## Repository guide

| Path | What it holds |
|---|---|
| [REPORT.md](REPORT.md) | Project write-up: goals, how the approach changed, and findings |
| [src/train_mlp_watchlist.py](src/train_mlp_watchlist.py) | Main model: tune and run the MLP watch list |
| [src/rank_forward.py](src/rank_forward.py) | The 2020 daily replay and the daily top-10% review rule |
| [src/rank_forward_baselines.py](src/rank_forward_baselines.py) | Reference models in the same replay |
| [src/rank_eval.py](src/rank_eval.py) | Out-of-fold ranking evaluation (region, year or random folds) with a region bootstrap |
| [src/data.py](src/data.py) | Paths, feature groups, splits and preprocessing |
| [notebooks/watchlist_results_summary.ipynb](notebooks/watchlist_results_summary.ipynb) | All watch-list results in one place |
| [notebooks/baseline_ranking_comparison.ipynb](notebooks/baseline_ranking_comparison.ipynb) | Reference models on the 2020 replay |
| [notebooks/baseline_ranking_other_years.ipynb](notebooks/baseline_ranking_other_years.ipynb) | Reference models on other test years and in cross-validation |
| [docs/large_fire_ranking_results.md](docs/large_fire_ranking_results.md) | Short report on the gradient-boosting replay |
| [docs/large_fire_ranking_plan.md](docs/large_fire_ranking_plan.md) | Original work plan and exploration numbers |
| [results/](results/) | Saved result JSON and the summary table |
| [notebooks/eda.ipynb](notebooks/eda.ipynb), [figures/](figures/) | Exploratory data analysis |

## Earlier work: size regression and size-class classification

The project began by predicting fire size directly. We dropped that framing because large fires
are so rare: accuracy and macro F1 reward models that get small fires right and say little about
finding large ones. The code and results are kept for reference.

- **Regression:** an MLP predicts `log1p(FIRE_SIZE)` on the saved regional split
  (`docs/region_split_seed42.json`), scored by held-out log RMSE.
  Run `python -m src.train_mlp` (writes `mlp_results.json`).
- **Classification:** an MLP predicts the size class (A, B, C, D-E, F-G), scored by macro F1 and
  balanced accuracy. Run
  `python -m src.train_mlp_classifier --output docs/mlp_classifier_results.json`.
- **Baselines for both tasks:** mean, median, linear regression and random forest for regression.
  Majority class, logistic regression and random forest for classification. Run
  `python -m src.train_baselines --output results/baselines.json`.
  [model_comparison.ipynb](notebooks/model_comparison.ipynb) compares them with the MLPs.
- **SHAP** We used SHAP analysis to try and remove some of the features that were leading to the most incorrect predictions of large fires, including features like slope. However, we did not add this to the repo as it changed the accuracy by very little. We would continue SHAP analysis in a future version of this project. 

These runs use three feature groups from `src/data.py`: weather, weather plus vegetation, and all
features. They record the data hash, split, config, git commit and package versions in their
output JSON.

## References

**Data**

- Pourmohamad, Y., Abatzoglou, J. T., Belval, E. J., et al. (2024). Physical, social, and
  biological attributes for improved understanding and prediction of wildfires: FPA FOD-Attributes
  dataset. *Earth System Science Data*, 16, 3045–3060. <https://doi.org/10.5194/essd-16-3045-2024>
- Pourmohamad, Y., et al. (2023). FPA FOD-Attributes dataset [Data set]. Zenodo.
  <https://doi.org/10.5281/zenodo.8381129>
- Short, K. C. (2022). *Spatial wildfire occurrence data for the United States, 1992–2020
  [FPA_FOD_20221014]* (6th ed.). Forest Service Research Data Archive.
  <https://doi.org/10.2737/RDS-2013-0009.6>
  (FPA FOD-Attributes builds on this database). If the Forest Service site blocks the request,
  the same edition is on Ag Data Commons:
  <https://agdatacommons.nal.usda.gov/articles/dataset/Spatial_wildfire_occurrence_data_for_the_United_States_1992-2011_FPA_FOD_20130422_1st_edition/27005818/6>

**Definitions**

- National Wildfire Coordinating Group. Size class of fire. *NWCG Glossary of Wildland Fire*
  (PMS 205). <https://www.nwcg.gov/publications/pms205/nwcg-glossary-of-wildland-fire-pms-205/size-class-of-fire>.
  Source of the A–G size classes and the 1,000-acre (class F) cutoff.

**Software**

- Abadi, M., et al. (2015). TensorFlow: Large-scale machine learning on heterogeneous systems.
  <https://www.tensorflow.org>
- Chollet, F., et al. (2015). Keras. <https://keras.io>
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
  Learning Research*, 12, 2825–2830.
