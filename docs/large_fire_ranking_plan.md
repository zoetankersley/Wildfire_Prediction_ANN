# Large-fire watch list: work plan

**Status:** implementation on `large-fire-ranking`. See the [experiment report](large_fire_ranking_results.md) for the reproduced results. Section 3 preserves the original exploratory reference numbers.
**Data:** `data/clean_ca_2016_2020_audited.parquet` (43,561 California fires, 2016–2020) and the raw `data/20XX_FPA_FOD_cons.csv` files.

---

## Implementation and review

Use one branch from `main` and one pull request, with five reviewable commits:

1. Reproduce the model-3 baseline and add the ranking metrics, regional bootstrap, and gain curve (Steps 1–2).
2. Compare the existing models on identical outer folds (Step 3).
3. Rebuild the input data with `FOD_ID`, evaluate the added features, and audit owner coverage (Steps 4–5).
4. Compare multi-threshold training and evaluate flag budgets and calibration (Steps 6–7).
5. Write the report and update the README (Step 9). Keep optional new data sources in a follow-up if pursued.

The regional and year evaluations hold out different things. Leave-one-year-out can train on years after the test year. A claim about future years or jointly new regions and years requires a separate forward or joint holdout. The existing saved regional split stays available for the original benchmark.

A bootstrap draw resamples the same regions across all repeats, then averages the repeat-level metrics. The interval describes variation from resampling regions with the fitted predictions held fixed. The reported ranges describe each model separately. A paired interval for the difference would answer whether an observed gain is reliable. Treat pooled scores as a retrospective watch list. To estimate a daily operational queue, evaluate the capacity rule within each day or other agreed decision window.

Check the availability of discovery-day weather and owner metadata at the intended scoring time before treating the watch list as operational. For example, full-day weather summaries can include observations after discovery. A gain among records with a known owner measures association and still leaves open when that owner was recorded.

The initial three-seed model-3 reproduction for ≥1,000 acres yielded AP 0.0487, ROC-AUC 0.8249, catch@5% 37.8%, catch@10% 52.7%, and catch@20% 71.3%. All are within the planned tolerance. Precision@10% was 3.87%, or about one ≥1,000-acre fire per 26 flags.

## 1. Goal in one paragraph

Fewer than 1% of our fires reach 1,000 acres (320 of 43,561), but they cause about 97% of the burned area. A model that always says "small" scores well on accuracy and never finds a large fire. We are changing the question from *"what size will this fire be?"* to *"which fires should we look at first?"* The product is a **risk score and a watch list**, judged by how many large fires land in the top few percent of the list.

**Target result we want to be able to say, with error bars:**
> "If we flag the riskiest 10% of fires, the list contains about X% of the fires that reach 1,000 acres, versus 10% by random chance. About 1 in Y flagged fires becomes large. Separate evaluations hold out entire regions and entire years."

## 2. Key facts (so you don't have to rediscover them)

- Large-fire counts: 1,000+ acres = 320 fires; 100+ acres = 911; 5,000+ acres = 143.
- The saved regional split has only 52 (validation) and 61 (test) fires of class F-G, so single-split scores are very noisy. A recall of 0.54 on 61 fires is about ±0.13 by chance alone.
- Year 2020 holds about 52% of all burned acres in the data, so a "test on 2020" result measures one extreme year.
- Existing code evaluates with accuracy, balanced accuracy and macro-F1 at argmax. These are poor measures for a rare-event watch list.

## 3. What the exploration found (reference numbers)

Setup for all rows: HistGradientBoosting (`max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced"`), `StratifiedGroupKFold(5, shuffle=True)` grouped by `REGION` and stratified on the ≥1000-acre label, averaged over seeds 0, 1, 2. Scores are pooled across folds. "Catch@10%" is the share of ≥1000-acre fires found in the top 10% of scores. AP means average precision (a recall-weighted mean of precision across score thresholds); the base rate is 0.007.

| Experiment (label: ≥1000 acres) | AP | AUC | Catch@5% | Catch@10% | Catch@20% |
|---|---|---|---|---|---|
| Current "model 3" features, region CV | 0.049 | 0.831 | 0.37 | 0.54 | 0.73 |
| Same, random-split CV (optimistic) | 0.054 | 0.847 | 0.37 | 0.59 | 0.77 |
| Same, leave-one-year-out | 0.041 | 0.825 | 0.32 | 0.51 | 0.73 |
| Random forest / logistic regression, region CV | 0.046 / 0.047 | 0.839 / 0.820 | 0.35 / 0.32 | 0.55 / 0.53 | 0.74 / 0.71 |
| Weather features only | 0.028 | 0.750 | 0.25 | 0.41 | 0.59 |
| Drop lat/lon | 0.044 | 0.832 | 0.37 | 0.54 | 0.72 |
| Add `OWNER_DESCR` only | 0.080 | 0.856 | 0.45 | 0.61 | 0.75 |
| Add ~20 numeric and 4 categorical raw columns | 0.101 | 0.870 | 0.49 | 0.64 | 0.78 |
| Same, leave-one-year-out | 0.100 | 0.878 | 0.50 | 0.63 | 0.80 |
| Train on ≥100 acres, score on ≥1000 | 0.041 | 0.836 | 0.33 | 0.51 | 0.71 |
| Average ranks of ≥10, ≥100, ≥1000 models | 0.047 | 0.852 | 0.36 | 0.56 | 0.75 |

Other findings:
- Adding `model4_human` features (Population, GAP_Prity, EPL_MOBILE) helped only slightly (AUC 0.831 → 0.839).
- Raw columns that added essentially nothing: road distance, GACC resource-stress counts, fuel and grass cover, ecoregion, ignition cause. `DISCOVERY_TIME` and fire-station counts gave small gains (AP about 0.059 and 0.050).
- **Owner field warning.** `OWNER_DESCR` is "MISSING/NOT SPECIFIED" for 76% of fires. Those have a 0.2% large-fire rate versus 2.4% for fires with an owner. A plain "owner is known" flag alone raised AUC from 0.831 to 0.853, which looks like a reporting artifact. Within fires that do have an owner, AP rose from 0.068 to 0.097 and AUC from 0.734 to 0.754 when the owner identity was added, so some real signal remains.
- Within fires that have a known owner, baseline AUC is only about 0.73. The pooled 0.83 is flattered by the easy split between "town fires" and "wildland fires." 31% of ≥1000-acre fires start on land classified as "developed."

## 4. Ground rules

1. No leakage. Never use `FIRE_SIZE`, `FIRE_SIZE_CLASS`, `TARGET`, containment dates, or anything recorded after discovery as an input. Fit imputers, scalers and any encoders on training folds only.
2. Do not tune on the data you report on. Fix hyperparameters in advance, or tune inside each training fold.
3. Report every result as a mean with an uncertainty range, using pooled out-of-fold predictions (Step 2).
4. The ≥1000-acre label is primary and ≥100 acres is secondary. State this in every table.
5. AI-assisted code needs peer review and an `[AI: Claude – scope]` note in the commit or PR, per the DMSi AI Governance standard. This data is public (FPA FOD), but do not paste credentials or internal data into any tool.

---

## 5. Steps

Effort labels: S = under half a day, M = about a day, L = several days.

### Step 1 (S): Reproduce the reference numbers

**Intent:** confirm you can get the same baseline before changing anything, so later gains are real.
**Directions:**
1. Create a new module `src/rank_eval.py` (or a notebook) that loads the parquet, builds the model-3 feature list via `feature_sets(df)["model3_all"]`, and defines the binary label `FIRE_SIZE >= 1000`.
2. Fit `HistGradientBoostingClassifier` with the settings in Section 3 using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` with `groups=df["REGION"]`, stratified on the label.
3. Collect out-of-fold scores for all 43,561 fires and compute AP, ROC-AUC and "catch@k" (share of positives within the top k% of scores) for k = 5, 10, 20.
**Expected result:** AP about 0.05, AUC about 0.83, catch@10% about 0.54, within roughly ±0.02 of the table.
**Done when:** your numbers match Section 3 or you can explain the gap.

### Step 2 (M): Build the evaluation harness

**Intent:** one honest scoreboard that every later experiment reuses. This replaces judging on a single 61-fire test split.
**Directions:**
1. Wrap Step 1 in a function `evaluate(model_factory, feature_columns, label_threshold, scheme)` where `scheme` is `"region"` (repeated `StratifiedGroupKFold`, at least 5 repeats), `"year"` (leave-one-year-out), or `"random"` (for comparison only).
2. Metrics: AP, ROC-AUC, catch@5/10/20%, lift (catch@k divided by k), and precision@k (share of flagged fires that are large).
3. Uncertainty: use a **cluster bootstrap**. Resample whole `REGION`s with replacement from the pooled out-of-fold scores (at least 1,000 resamples) and report the 2.5th and 97.5th percentiles. Resampling single fires would make the ranges too narrow.
4. Also report the same metrics on only the fires on non-developed land cover (`LC_21–24` all zero), since that is the harder question.
5. Add a plot: cumulative "gain curve" (x = share of fires flagged, y = share of large fires found) with the random-guess diagonal.
**Expected result:** a table plus gain curve for the baseline with ranges. Expect catch@10% to have a range of roughly ±0.05 to ±0.08.
**Done when:** `evaluate` runs end to end, is deterministic given seeds, and the output is saved as JSON next to the other results (include the data SHA-256, as the existing runners do).

### Step 3 (S): Put the existing models on the same scoreboard

**Intent:** know whether the MLP is actually better or worse than trees on the metric we care about.
**Directions:**
1. Run these through `evaluate`: dummy (random scores), logistic regression, random forest, HistGradientBoosting, and the existing MLP from `src/mlp_classifier.py`. Use the MLP's probabilities, for example the F-G class probability or the sum of the F and G class probabilities.
2. Use the same folds for every model.
**Expected result:** trees and logistic regression land near AUC 0.82–0.84. The MLP is untested, so record whatever it gets. The random-score model should give catch@10% close to 0.10.
**Done when:** one table compares all models with ranges.

### Step 4 (M): Bring back the useful raw columns

**Intent:** this was the biggest gain in exploration. The cleaned file kept 102 of 308 raw columns.
**Directions:**
1. In `notebooks/data_cleaning.ipynb`, keep `FOD_ID` in the output parquet. (The raw and cleaned rows currently line up by row order, but an ID is the safe way to join.)
2. Add these raw columns. Numeric: `No_FireStation_5.0km`, `No_FireStation_10.0km`, `No_FireStation_20.0km`, `DISCOVERY_TIME`, `rpms`, `rpms_1km`, `EVC`, `EVH`, `CheatGrass`, `ExoticAnnualGrass`, `Medusahead`, `PoaSecunda`, `TRI`, `TRI_1km`, `Aridity_index`, `Annual_etr`, `sph_Normal`, `srad_Normal`, `FRG`, `th`. Categorical: `Mang_Type`, `Des_Tp`, `GAP_Sts`, `OWNER_DESCR`.
3. Apply the notebook's existing rule that values `<= -999` become missing. Some columns arrive as text or lists and must be dropped or parsed: `EVH_1km`, `EVC_1km`, `MOD_EVI_12m`, `FRG_1km`. Drop columns that are more than 99% empty.
4. For tree models, pass the categorical columns as categories (for example `HistGradientBoostingClassifier(categorical_features=...)` after converting text to integer codes). Do this inside the training fold or with a fixed mapping that does not use target information.
5. Run `evaluate` with: (a) model 3 plus `OWNER_DESCR` only, (b) model 3 plus all columns above.
**Expected result:** (a) AP about 0.08, AUC about 0.86, catch@10% about 0.61; (b) AP about 0.10, AUC about 0.87, catch@10% about 0.64. Gains should also appear under leave-one-year-out.
**Done when:** both variants are in the scoreboard with ranges, and the cleaning notebook rebuilds the file reproducibly.

### Step 5 (M): Audit the owner field before relying on it

**Intent:** make sure the gain reflects fire risk and not how a report was filled out. If it is a reporting artifact, the model will fail on any new data source.
**Directions:**
1. Compute and report the large-fire rate by `OWNER_DESCR` category and by "owner known versus missing," per year.
2. Fit three versions: baseline, baseline plus an "owner known" flag only, baseline plus full owner. Report metrics separately on (i) all fires, (ii) owner-known fires, (iii) owner-missing fires.
3. Ask whoever knows the FPA FOD source (or read its documentation) how and when the owner field is entered, and whether fires reported by certain agencies leave it blank.
4. Decision rule: if full owner clearly beats the flag-only version *within owner-known fires*, keep it and say in the report that it carries a reporting caveat. If it does not, drop owner and report the smaller gain honestly.
**Expected result:** within owner-known fires, AP of about 0.068 (baseline) versus about 0.097 (full owner), with the flag-only version near baseline. That supports keeping owner with a caveat.
**Done when:** the decision and its evidence are written in a short paragraph for the final report.

### Step 6 (M): Use the "larger label" idea properly

**Intent:** get more training signal from the 911 fires that reach 100 acres without blurring the 1,000-acre target.
**Directions:**
1. Trees: train separate classifiers for ≥10, ≥100 and ≥1000 acres, convert each score to a rank (0–1) within the test fold, and average the ranks. Also try `{100, 300, 1000}`.
2. MLP: use a network with one sigmoid output per threshold (≥10, ≥100, ≥1000, ≥5000) and a summed binary cross-entropy loss. Choose the output used for the watch list in advance (the ≥1000 head, or the average of heads).
3. Evaluate on the **≥1000** label in every case. Also report the ≥100 label as secondary.
**Expected result:** a small gain at best (about AUC 0.85 versus 0.83 in exploration). Training on ≥100 alone should not beat training on ≥1000.
**Done when:** a table shows direct versus multi-threshold training. If there is no gain beyond the ranges, say so; a negative result is acceptable.

### Step 7 (S): Choose a flag rate and check calibration

**Intent:** turn a ranking into an actionable list with honest expectations.
**Directions:**
1. For k = 5%, 10%, 20%, report catch@k, precision@k, and "number of flagged fires per large fire found" (1 ÷ precision).
2. Fit isotonic or Platt calibration on out-of-fold scores from training folds only, and report a reliability plot. Do not use calibrated probabilities from `class_weight="balanced"` models without recalibrating, because the weights inflate them.
**Expected result:** about 1 flagged fire in 25 is large at the 10% cutoff (precision about 4%, versus a 0.7% base rate).
**Done when:** a table shows, per k, how many fires are flagged, how many large fires are caught, and the false-alarm cost.

### Step 8 (L, optional): New information beyond the dataset

**Intent:** the remaining ceiling is mostly information we don't have. These are the most promising additions. Treat each as exploratory.
**Directions (try one at a time, with the same scoreboard):**
- **Same-day nearby fires:** count other ignitions within about 50 km on the same day (lightning sieges). Be careful: only count fires that could be known at the time of the discovery (use `DISCOVERY_TIME` where available), or you introduce leakage.
- **Neighborhood land cover:** share of wildland within 1–5 km of the ignition point, because the ignition-point class is often "developed."
- **Antecedent drought:** 30- or 90-day precipitation and fuel-moisture history from gridMET, using only days before discovery.
**Expected result:** unknown. Keep a feature only if it improves AP and catch@10% beyond the bootstrap ranges and also helps under leave-one-year-out.

### Step 9 (S): Write the report

**Intent:** a result a non-technical reader can act on.
**Directions:**
1. Lead with one sentence in the form given in Section 1, with the real numbers and ranges.
2. Include: the gain curve, the Step 7 table, the model comparison from Step 3, and the feature gains from Steps 4 and 6.
3. State clearly: it is a watch list, not a detector; most flagged fires stay small; results are for California 2016–2020; the number of large fires is small, hence the ranges; and the owner caveat from Step 5.
4. Keep the old accuracy and macro-F1 numbers in an appendix only.
**Done when:** a reader who has never seen the code can say what the model does, how well, and what it cannot do.

---

## 6. Deliverables checklist

- [x] `src/rank_eval.py` with the evaluation harness and saved baseline JSON
- [ ] Scoreboard table with bootstrap ranges for Steps 3, 4, 6
- [x] Gain-curve figure
- [ ] Owner-field audit paragraph (Step 5)
- [x] Updated cleaning notebook that keeps `FOD_ID` and the added columns
- [ ] Final write-up (Step 9) and a README update replacing "Results: not yet recorded"
- [ ] Peer review and `[AI: Claude – scope]` notes on any AI-assisted code

## 7. Plain-language glossary

- **Large fire:** 1,000 acres or more. We also look at 100 acres or more as a secondary check.
- **Watch list:** the fires the model ranks as most likely to become large.
- **Catch@10%:** of all large fires, the share that appear in the top 10% of the list.
- **Lift:** how many times better than random picking. Catching 54% of large fires with 10% of the list is a lift of 5.4.
- **AP (average precision):** one number that rewards putting large fires near the top of the list. The "do-nothing" value equals the large-fire rate (0.007).
- **AUC:** the chance that a random large fire is ranked above a random small fire. 0.5 is a coin flip.
- **Held-out regions/years:** the model is tested on places or years it did not train on, so the score reflects new situations.
- **Cluster bootstrap:** repeatedly resampling whole regions to see how much the result would change by luck.
