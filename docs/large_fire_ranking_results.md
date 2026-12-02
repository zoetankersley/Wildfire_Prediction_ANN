# Large-fire watch list results

## What we can share

> On 43,561 historical California fires, adding features such as vegetation,
> terrain, and nearby fire-station counts helped us catch **about 23 more
> fires that eventually reached 1,000 acres**, with the same number of fires
> flagged for review. We left the owner field out of this comparison.

| Review budget | Fires flagged | Large fires caught with original inputs | Large fires caught with added inputs | Additional large fires caught |
|---|---:|---:|---:|---:|
| Top 5% | 2,179 | 119 | ~138 | **~19** |
| Top 10% | 4,357 | 166 | ~189 | **~23** |

There were 320 fires that reached 1,000 acres. At the 10% budget, the richer model
caught 59.2% of them, compared with 51.9% for the original model. About one in 23
of the richer model’s flags reached 1,000 acres. Counts are averages across five
runs that held out whole regions. The ranges for the two models overlap, so
23 is an observed average from these runs. A live forecast still needs testing
with inputs available at the time each fire is scored.

## What “flag for review” means

Imagine 100 cards, one for each reported fire. You have time to look at 10
cards closely. The model puts the cards in order, starting with the fires
it thinks have the best chance of growing large. You mark the first 10
cards with a star. That star is a flag. It means “look at this one first.”

For this study we already knew how big the fires eventually got. We hid
those answers when the model scored each held-out region, then checked
how many stars landed on fires that reached 1,000 acres. The 43,561
historical fires act like one big deck. Taking the top 10% and rounding
up gives 4,357 review spots.

## What the result tells us

- **The extra inputs helped prioritize in this dataset.** The richer model
  caught about 23 more large fires at the same 10% budget. The historical
  model comparison is an average across five ways of holding out regions.
- **Review capacity still matters.** At that budget the richer model
  flagged about 189 large fires and about 4,168 fires below the cutoff.
  About 131 of the 320 large fires fell below the review line.
- **The strongest claim is about historical ranking.** The uncertainty
  ranges overlap, and some inputs summarize the whole discovery day.
  A live watch list would need inputs available when a fire is reported
  and a test that trains on earlier years and scores later ones.

Compare the three tested budgets from the repository root. This reads
the saved results and needs only Python.

```sh
python -m src.review_budget --budget 5
python -m src.review_budget --budget 10
python -m src.review_budget --budget 20
```

## Flagging budget

The primary model is histogram gradient boosting with the original model-3 features. The 10% budget is an illustrative operating point. Counts below average held-out watch lists across five repeats. Fractional counts come from averaging and can also arise when scores tie at a cutoff.

**Primary outcome ≥1,000 acres**

| Share flagged | Flags | Large fires caught | Catch | Precision | False alarms | Flags per large fire |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 2,179 | 119.0 | 37.2% (31.1–42.3%) | 5.5% (4.3–6.8%) | 2,060.0 | 18.3 |
| 10% | 4,357 | 166.0 | 51.9% (45.6–58.2%) | 3.8% (3.1–4.7%) | 4,191.0 | 26.2 |
| 20% | 8,713 | 223.8 | 69.9% (63.9–75.0%) | 2.6% (2.1–3.2%) | 8,489.2 | 38.9 |

**Secondary outcome ≥100 acres**

| Share flagged | Flags | Large fires caught | Catch | Precision | False alarms | Flags per large fire |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 2,179 | 229.0 | 25.1% (21.7–28.7%) | 10.5% (8.9–12.6%) | 1,950.0 | 9.5 |
| 10% | 4,357 | 374.2 | 41.1% (36.9–45.0%) | 8.6% (7.4–10.2%) | 3,982.8 | 11.6 |
| 20% | 8,713 | 549.2 | 60.3% (56.2–63.8%) | 6.3% (5.4–7.4%) | 8,163.8 | 15.9 |

![Mean cumulative gain for the ≥1,000-acre outcome](../figures/12_large_fire_ranking_gain.png)

Catch is the proportion of all large fires flagged. Precision is the proportion of flags that reached the target. Ranges are the 2.5th and 97.5th percentiles from 1,000 region bootstrap draws, with fitted predictions held fixed. The same regions are drawn across repeats before averaging metrics. These ranges describe sensitivity to the mix of regions in this dataset. They do not account for retraining variability or the range of future fire seasons.

## Regional model comparison

Every model uses the same outer folds for a given outcome. Scores are pooled across folds within each repeat, then metrics are averaged across the five repeats. The existing size-class MLP uses the F-G score for ≥1,000 acres and the sum of D-E and F-G for ≥100 acres. Those class groups matched the binary outcomes on every row. Histogram boosting is the reference model chosen in the plan. The random forest had a higher catch point estimate, with overlapping regional bootstrap ranges.

**Outcome ≥1,000 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Random scores | 0.007 (0.006–0.010) | 0.492 (0.476–0.507) | 9.7% (8.1–11.2%) | 0.7% (0.5–0.9%) |
| Logistic regression | 0.045 (0.035–0.062) | 0.816 (0.786–0.842) | 52.6% (45.1–58.9%) | 3.9% (3.1–4.7%) |
| Random forest | 0.049 (0.038–0.068) | 0.843 (0.816–0.868) | 54.5% (47.3–61.6%) | 4.0% (3.2–5.0%) |
| Histogram boosting | 0.047 (0.038–0.063) | 0.820 (0.791–0.846) | 51.9% (45.6–58.2%) | 3.8% (3.1–4.7%) |
| Existing size-class MLP | 0.027 (0.022–0.035) | 0.698 (0.673–0.723) | 37.7% (33.3–41.5%) | 2.8% (2.2–3.4%) |

**Outcome ≥100 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Random scores | 0.021 (0.018–0.025) | 0.501 (0.493–0.509) | 10.1% (9.3–11.0%) | 2.1% (1.8–2.6%) |
| Logistic regression | 0.076 (0.064–0.092) | 0.774 (0.753–0.792) | 39.0% (34.1–43.7%) | 8.1% (7.0–9.6%) |
| Random forest | 0.091 (0.077–0.113) | 0.789 (0.769–0.805) | 44.0% (39.5–47.8%) | 9.2% (7.9–10.7%) |
| Histogram boosting | 0.083 (0.071–0.103) | 0.776 (0.755–0.793) | 41.1% (36.9–45.0%) | 8.6% (7.4–10.2%) |
| Existing size-class MLP | 0.059 (0.050–0.072) | 0.698 (0.678–0.715) | 33.8% (30.7–36.7%) | 7.1% (5.9–8.3%) |

### Non-developed ignition locations

This subset uses zero values for all four developed-land indicators. The flagging percentages apply within the subset.

**Outcome ≥1,000 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Random scores | 0.017 (0.014–0.022) | 0.491 (0.470–0.511) | 9.6% (7.7–11.7%) | 1.6% (1.2–2.1%) |
| Logistic regression | 0.056 (0.042–0.079) | 0.742 (0.703–0.779) | 32.3% (26.1–38.3%) | 5.5% (4.2–6.8%) |
| Random forest | 0.058 (0.045–0.083) | 0.777 (0.745–0.807) | 35.1% (29.5–41.5%) | 6.0% (4.7–7.5%) |
| Histogram boosting | 0.057 (0.044–0.078) | 0.751 (0.714–0.785) | 36.4% (30.7–42.6%) | 6.2% (4.8–7.9%) |
| Existing size-class MLP | 0.037 (0.029–0.050) | 0.654 (0.623–0.686) | 26.6% (22.5–31.0%) | 4.6% (3.5–5.7%) |

**Outcome ≥100 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Random scores | 0.043 (0.038–0.050) | 0.501 (0.491–0.511) | 10.0% (8.9–11.2%) | 4.2% (3.5–5.0%) |
| Logistic regression | 0.092 (0.075–0.114) | 0.704 (0.672–0.732) | 26.6% (22.9–30.5%) | 11.1% (8.9–13.3%) |
| Random forest | 0.116 (0.094–0.147) | 0.745 (0.717–0.771) | 31.5% (26.4–36.0%) | 13.1% (10.7–15.7%) |
| Histogram boosting | 0.103 (0.084–0.131) | 0.715 (0.685–0.744) | 28.1% (23.6–32.6%) | 11.7% (9.3–14.3%) |
| Existing size-class MLP | 0.080 (0.068–0.097) | 0.665 (0.642–0.689) | 23.5% (20.5–26.7%) | 9.8% (8.0–11.7%) |

## Raw features and owner audit

**Outcome ≥1,000 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Model 3 | 0.047 (0.038–0.063) | 0.820 (0.791–0.846) | 51.9% (45.6–58.2%) | 3.8% (3.1–4.7%) |
| Model 3 + owner-known flag | 0.059 (0.046–0.082) | 0.850 (0.826–0.873) | 57.0% (51.0–62.9%) | 4.2% (3.4–5.2%) |
| Model 3 + owner identity | 0.076 (0.058–0.107) | 0.854 (0.829–0.875) | 60.7% (54.1–66.5%) | 4.5% (3.6–5.6%) |
| Model 3 + all retained raw columns | 0.099 (0.076–0.133) | 0.869 (0.847–0.889) | 63.4% (58.0–69.1%) | 4.7% (3.7–5.9%) |
| Model 3 + raw columns excluding owner | 0.073 (0.054–0.102) | 0.858 (0.831–0.879) | 59.2% (52.7–65.3%) | 4.3% (3.5–5.4%) |

**Outcome ≥100 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Model 3 | 0.083 (0.071–0.103) | 0.776 (0.755–0.793) | 41.1% (36.9–45.0%) | 8.6% (7.4–10.2%) |
| Model 3 + owner-known flag | 0.104 (0.087–0.130) | 0.788 (0.768–0.806) | 44.6% (40.5–48.5%) | 9.3% (7.9–11.0%) |
| Model 3 + owner identity | 0.132 (0.110–0.162) | 0.791 (0.770–0.809) | 46.1% (42.0–50.1%) | 9.6% (8.1–11.6%) |
| Model 3 + all retained raw columns | 0.172 (0.146–0.203) | 0.827 (0.809–0.842) | 52.1% (48.1–55.7%) | 10.9% (9.1–13.0%) |
| Model 3 + raw columns excluding owner | 0.133 (0.113–0.161) | 0.823 (0.805–0.840) | 50.1% (45.8–54.4%) | 10.5% (8.9–12.3%) |

Among the 10,632 fires with a recorded owner, 255 reached 1,000 acres (2.40%). Among the 32,929 fires without a recorded owner, 65 reached 1,000 acres (0.20%). The annual owner rates and category counts are in the [owner audit JSON](../results/large_fire_ranking_owner.json). Within the owner-known group, average precision for ≥1,000 acres was 0.069 (0.053–0.092) for model 3, 0.070 (0.053–0.097) for the flag-only model, and 0.091 (0.070–0.125) for the full owner model. Keep owner out of the headline model while assessing discovery-time availability.

The published FPA FOD schema describes owner as the owner or manager at the ignition point and notes that this field can be derived or obtained elsewhere. [FPA FOD data dictionary](https://www.fs.usda.gov/rm/pubs_journals/2014/rmrs_2014_short_k001.pdf#page=9)

Joining the source reporting agency by `FOD_ID` showed a large coverage
difference. An owner was present for 5.8% of the 34,901 `ST/C&L` records,
99.8% of the 5,752 `FS` records, and 99.2% of the 1,473 `BLM` records.
The presence of an owner is strongly related to who reported the fire.

### Hold out one year at a time

Each held-out year is scored by a model trained on the other years. The pooled results measure transfer across the five historical years. Some folds train on years later than their test year. The regional and year results are separate experiments. The raw feature groups came from exploration on the same dataset, so their gains warrant confirmation on independent data.

**Outcome ≥1,000 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Model 3 | 0.041 (0.032–0.058) | 0.825 (0.796–0.851) | 50.9% (44.1–58.1%) | 3.7% (3.0–4.7%) |
| Model 3 + owner identity | 0.073 (0.055–0.103) | 0.856 (0.829–0.880) | 60.0% (54.1–67.1%) | 4.4% (3.5–5.5%) |
| Model 3 + all retained raw columns | 0.100 (0.071–0.144) | 0.878 (0.854–0.898) | 62.8% (57.1–69.5%) | 4.6% (3.7–5.9%) |

**Outcome ≥100 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Model 3 | 0.080 (0.067–0.098) | 0.779 (0.757–0.797) | 38.9% (34.8–44.1%) | 8.1% (7.1–9.7%) |
| Model 3 + owner identity | 0.122 (0.099–0.151) | 0.799 (0.779–0.816) | 43.6% (40.1–48.2%) | 9.1% (7.8–11.1%) |
| Model 3 + all retained raw columns | 0.147 (0.121–0.176) | 0.820 (0.800–0.837) | 51.5% (46.8–55.7%) | 10.8% (9.2–12.5%) |

## Multi-threshold training

This table reports the completed neural network comparisons alongside the direct histogram-boosting reference. The single- and four-output neural networks use the same hidden layers, 20 training epochs, and binary loss per output. The four-output model sums the losses; both use the output corresponding to the evaluated outcome. Compare both AP and catch before judging whether the extra training targets help.

**Outcome ≥1,000 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Direct histogram boosting | 0.047 (0.038–0.063) | 0.820 (0.791–0.846) | 51.9% (45.6–58.2%) | 3.8% (3.1–4.7%) |
| Existing size-class MLP | 0.027 (0.022–0.035) | 0.698 (0.673–0.723) | 37.7% (33.3–41.5%) | 2.8% (2.2–3.4%) |
| Single-output MLP | 0.036 (0.028–0.050) | 0.769 (0.738–0.795) | 42.9% (37.3–48.4%) | 3.1% (2.6–3.9%) |
| Four-output MLP | 0.044 (0.035–0.059) | 0.817 (0.791–0.840) | 50.0% (44.3–55.0%) | 3.7% (3.0–4.5%) |

**Outcome ≥100 acres**

| Model | Average precision | ROC-AUC | Catch@10% | Precision@10% |
|---|---:|---:|---:|---:|
| Direct histogram boosting | 0.083 (0.071–0.103) | 0.776 (0.755–0.793) | 41.1% (36.9–45.0%) | 8.6% (7.4–10.2%) |
| Existing size-class MLP | 0.059 (0.050–0.072) | 0.698 (0.678–0.715) | 33.8% (30.7–36.7%) | 7.1% (5.9–8.3%) |
| Single-output MLP | 0.070 (0.060–0.086) | 0.744 (0.726–0.763) | 36.7% (33.4–40.5%) | 7.7% (6.6–9.1%) |
| Four-output MLP | 0.076 (0.065–0.093) | 0.767 (0.747–0.785) | 40.0% (36.0–44.0%) | 8.4% (7.2–9.9%) |

## Calibration and use

The year-holdout calibration experiment fits a sigmoid to inner out-of-fold scores on each outer training partition. The held-out years supply the score–outcome pairs for the reliability curve. The calibrated model caught 50.3% (43.9–57.5%) of ≥1,000-acre fires at a 10% flag rate. Ranking budgets above use the regional baseline scores.

![Calibration curve for the ≥1,000-acre outcome](../figures/13_large_fire_ranking_reliability.png)

The evaluated queue pools fires over all held-out folds. An operational queue would need a decision window, a capacity, and inputs available at the time of scoring. Several baseline weather inputs summarize the full discovery day, and the normals use observations through 2020. These features make the current results retrospective. A forward test with weather forecasts or observations available at scoring time would measure future performance. [FPA FOD-Attributes data paper](https://essd.copernicus.org/articles/16/3045/2024/)

## Reproduce the baseline

Run from the repository root with the audited parquet and installed requirements.

```sh
OMP_NUM_THREADS=1 python -m src.rank_eval --seeds 0 1 2 3 4 --bootstrap 1000 \
  --gain-curve figures/12_large_fire_ranking_gain.png
```

Rebuild the parquet with the cleaning notebook before running raw-feature experiments. Use `--features owner` or `--features raw` for feature comparisons, `--scheme year` for year holdouts, and `--owner-audit` for owner coverage by year. The [baseline JSON](../results/large_fire_ranking_baseline.json) and other ranking JSON files record the input SHA-256, repeat seeds, feature lists, and metric ranges. Some jobs started before the runner was committed. Their commit field identifies the Git revision recorded by the runner.

## Appendix

The original size-class benchmark is available in the [baseline results JSON](../results/baselines.json), with accuracy, balanced accuracy, and macro-F1.
