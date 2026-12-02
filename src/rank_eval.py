"""Evaluate retrospective wildfire rankings using out-of-fold scores."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import (
    GroupShuffleSplit, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold,
    train_test_split,
)

from .data import (
    DATA_PATH, GROUP, RANKING_RAW_CATEGORICAL, RANKING_RAW_NUMERIC, TARGET,
    feature_sets, load_experiment,
)
from .models import linear_model, tree_model

BUDGETS = (5, 10, 20)
HIST_PARAMS = {
    "max_depth": 4,
    "learning_rate": 0.05,
    "max_iter": 200,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "class_weight": "balanced",
}


def folds(df, target, scheme, seed):
    """Yield outer training and test indices for one evaluation repeat."""
    if scheme == "year":
        return LeaveOneGroupOut().split(df, target, df["FIRE_YEAR"])
    if scheme == "region":
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        return cv.split(df, target, df[GROUP])
    if scheme == "random":
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(df, target)
    raise ValueError(f"Unknown split scheme: {scheme}")


class RankedOutcomes:
    """Index tied scores once so the bootstrap can reuse the same ranking."""

    def __init__(self, target, scores):
        _, bins = np.unique(-scores, return_inverse=True)
        self.bins = bins
        self.target = target
        self.n_bins = int(bins.max()) + 1

    def metrics(self, weights):
        total = np.bincount(self.bins, weights=weights, minlength=self.n_bins).cumsum()
        positive = np.bincount(
            self.bins, weights=weights * self.target, minlength=self.n_bins,
        ).cumsum()
        positives = positive[-1]
        negatives = total[-1] - positives
        if positives == 0 or negatives == 0:
            raise ValueError("Ranking metrics require both outcome classes.")
        increments = np.diff(positive, prepend=0)
        precision = np.divide(positive, total, out=np.zeros_like(total), where=total > 0)
        false_positives = total - positive
        metrics = {
            "average_precision": float(np.sum(increments * precision) / positives),
            "roc_auc": float(np.sum(
                np.diff(false_positives, prepend=0) * (positive - increments / 2),
            ) / (positives * negatives)),
        }
        for budget in BUDGETS:
            flagged = (int(total[-1]) * budget + 99) // 100
            cutoff = np.searchsorted(total, flagged)
            before = total[cutoff - 1] if cutoff else 0
            caught = positive[cutoff] - increments[cutoff]
            caught += (flagged - before) * increments[cutoff] / (total[cutoff] - before)
            catch = caught / positives
            metrics[f"catch_at_{budget}"] = float(catch)
            metrics[f"precision_at_{budget}"] = float(caught / flagged)
            metrics[f"flagged_at_{budget}"] = float(flagged)
            metrics[f"caught_at_{budget}"] = float(caught)
            metrics[f"false_alarms_at_{budget}"] = float(flagged - caught)
            metrics[f"lift_at_{budget}"] = float(catch / (flagged / total[-1]))
        return metrics


def log_odds(probability):
    """Convert clipped model scores to the input for sigmoid calibration."""
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability)).reshape(-1, 1)


def evaluate(df, model_factory, feature_columns, label_threshold, scheme, seeds, *, calibrate=False):
    """Fit on each outer training fold and return one pooled score vector per seed."""
    features = df.loc[:, feature_columns]
    target = df["FIRE_SIZE"].to_numpy() >= label_threshold
    predictions = []
    for seed in seeds:
        scores = np.full(len(df), np.nan)
        for fold, (train, test) in enumerate(folds(df, target, scheme, seed)):
            if np.unique(target[train]).size != 2:
                raise ValueError(f"Training fold has only one class at {label_threshold} acres.")
            model = model_factory(seed, fold)
            model.fit(features.iloc[train], target[train])
            outer_scores = model.predict_proba(features.iloc[test])[:, 1]
            if calibrate:
                inner_target, inner_scores = evaluate(
                    df.iloc[train], model_factory, feature_columns, label_threshold, scheme, [seed],
                )
                calibrator = LogisticRegression().fit(log_odds(inner_scores[0]), inner_target)
                outer_scores = calibrator.predict_proba(log_odds(outer_scores))[:, 1]
            scores[test] = outer_scores
        if not np.isfinite(scores).all():
            raise ValueError("Each row must receive a finite out-of-fold score.")
        predictions.append(scores)
    return target, np.asarray(predictions)


class RandomScores:
    """Seeded random ranking reference."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def fit(self, features, target):
        return self

    def predict_proba(self, features):
        scores = self.rng.random(len(features))
        return np.column_stack((1 - scores, scores))


class SizeClassRanking:
    """Rank fires with the existing multiclass Keras classifier."""

    def __init__(self, df, scheme, threshold, seed):
        self.df = df
        self.scheme = scheme
        self.threshold = threshold
        self.seed = seed
        self.transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

    def fit(self, features, target):
        from .mlp_classifier import (
            ClassifierConfig, encode_labels, fit_classifier, keras,
        )

        labels = self.df.loc[features.index, TARGET].to_numpy()
        classes = sorted(np.unique(labels))
        y = encode_labels(classes, labels)
        rows = np.arange(len(features))
        if self.scheme == "random":
            train, val = train_test_split(rows, test_size=0.2, stratify=y, random_state=self.seed)
        else:
            group_column = GROUP if self.scheme == "region" else "FIRE_YEAR"
            groups = self.df.loc[features.index, group_column]
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=self.seed)
            train, val = next(splitter.split(rows, y, groups))
        x_train = self.transform.fit_transform(features.iloc[train])
        x_val = self.transform.transform(features.iloc[val])
        keras.backend.clear_session()
        self.model, _, _ = fit_classifier(
            x_train, y[train], x_val, y[val], len(classes), ClassifierConfig(), self.seed,
        )
        relevant = ("F-G",) if self.threshold == 1000 else ("D-E", "F-G")
        self.columns = [classes.index(label) for label in relevant]
        return self

    def predict_proba(self, features):
        from .mlp_classifier import predict_proba

        scores = predict_proba(self.model, self.transform.transform(features))[:, self.columns].sum(axis=1)
        return np.column_stack((1 - scores, scores))


def raw_feature_columns(df, base, variant):
    """Select an explicit feature group for the raw-feature comparison."""
    if variant == "model3":
        return base
    if "OWNER_DESCR" not in df:
        raise ValueError("Rebuild the audited parquet with the updated cleaning notebook.")
    extra = {
        "owner": ["OWNER_DESCR"],
        "owner_known": ["owner_known"],
        "raw": [col for col in RANKING_RAW_NUMERIC + RANKING_RAW_CATEGORICAL if col in df],
        "raw_without_owner": [
            col for col in RANKING_RAW_NUMERIC + RANKING_RAW_CATEGORICAL
            if col in df and col != "OWNER_DESCR"
        ],
    }
    return base + extra[variant]


def hist_model(seed, columns):
    """Encode categories from training rows and mark them as nominal."""
    categories = [col for col in columns if col in RANKING_RAW_CATEGORICAL]
    if not categories:
        return HistGradientBoostingClassifier(**HIST_PARAMS, random_state=seed)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    transform = ColumnTransformer([("category", encoder, categories)], remainder="passthrough")
    return make_pipeline(
        transform,
        HistGradientBoostingClassifier(
            **HIST_PARAMS, random_state=seed,
            categorical_features=[i < len(categories) for i in range(len(columns))],
        ),
    )


class ThresholdEnsemble:
    """Average held-out fold ranks from independently trained threshold models."""

    def __init__(self, df, thresholds, seed, columns):
        self.acres = df["FIRE_SIZE"]
        self.models = [(threshold, hist_model(seed, columns)) for threshold in thresholds]

    def fit(self, features, target):
        for threshold, model in self.models:
            model.fit(features, self.acres.loc[features.index].ge(threshold))
        return self

    def predict_proba(self, features):
        ranks = [rankdata(model.predict_proba(features)[:, 1]) for _, model in self.models]
        scores = np.mean(ranks, axis=0) / (len(features) + 1)
        return np.column_stack((1 - scores, scores))


MULTITASK_THRESHOLDS = (10, 100, 1000, 5000)
MULTITASK_EPOCHS = 20


class ThresholdMLP:
    """Train a shared network with a separate logit for each acreage cutoff."""

    def __init__(self, df, threshold, seed, output_thresholds):
        self.acres = df["FIRE_SIZE"]
        self.output_thresholds = output_thresholds
        self.head = output_thresholds.index(threshold)
        self.seed = seed
        self.transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

    def fit(self, features, target):
        from .mlp_classifier import ClassifierConfig, build_classifier, keras, tf

        config = ClassifierConfig()
        inputs = self.transform.fit_transform(features)
        acres = self.acres.loc[features.index].to_numpy()
        labels = (acres[:, None] >= np.asarray(self.output_thresholds)).astype(np.float32)

        def threshold_loss(y_true, logits):
            return tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits), axis=1)

        keras.backend.clear_session()
        keras.utils.set_random_seed(self.seed)
        with tf.device("/CPU:0"):
            self.model = build_classifier(inputs.shape[1], len(self.output_thresholds), config)
            self.model.compile(optimizer=keras.optimizers.AdamW(config.learning_rate), loss=threshold_loss)
            self.model.fit(inputs, labels, epochs=MULTITASK_EPOCHS, batch_size=config.batch_size, verbose=0)
        return self

    def predict_proba(self, features):
        from .mlp_classifier import tf

        inputs = self.transform.transform(features)
        with tf.device("/CPU:0"):
            scores = tf.math.sigmoid(self.model(inputs, training=False)[:, self.head]).numpy()
        return np.column_stack((1 - scores, scores))


THRESHOLD_ENSEMBLES = {"ranks_10_100_1000": (10, 100, 1000), "ranks_100_300_1000": (100, 300, 1000)}


def model_factory(name, df, scheme, threshold, columns):
    """Return a model constructor with fold-local preprocessing."""
    if name in THRESHOLD_ENSEMBLES:
        return lambda seed, fold: ThresholdEnsemble(df, THRESHOLD_ENSEMBLES[name], seed, columns)
    return {
        "binary_mlp": lambda seed, fold: ThresholdMLP(df, threshold, seed, (threshold,)),
        "multi_mlp": lambda seed, fold: ThresholdMLP(df, threshold, seed, MULTITASK_THRESHOLDS),
        "mlp": lambda seed, fold: SizeClassRanking(df, scheme, threshold, seed),
        "hist": lambda seed, fold: hist_model(seed, columns),
        "random": lambda seed, fold: RandomScores(np.random.SeedSequence([seed, fold])),
        "logistic": lambda seed, fold: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            linear_model(seed)["logistic"],
        ),
        "forest": lambda seed, fold: make_pipeline(
            SimpleImputer(strategy="median"),
            tree_model(seed)["random_forest"].set_params(n_jobs=4),
        ),
    }[name]


def summarize(target, predictions, groups, seeds, resamples):
    """Use the same region draw for every repeat before averaging metrics."""
    rankings = [RankedOutcomes(target, scores) for scores in predictions]
    repeats = [ranking.metrics(np.ones(len(target))) for ranking in rankings]
    keys = list(repeats[0])
    mean = {key: float(np.mean([repeat[key] for repeat in repeats])) for key in keys}
    summary = {
        "rows": len(target),
        "positives": int(target.sum()),
        "base_rate": float(target.mean()),
        "mean": mean,
        "per_seed": dict(zip(seeds, repeats)),
    }
    if resamples:
        regions, cluster = np.unique(groups, return_inverse=True)
        n_regions = len(regions)
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(resamples):
            draw = rng.integers(n_regions, size=n_regions)
            weights = np.bincount(draw, minlength=n_regions)[cluster]
            if not weights[target].any() or not weights[~target].any():
                continue
            metrics = [ranking.metrics(weights) for ranking in rankings]
            samples.append([np.mean([metric[key] for metric in metrics]) for key in keys])
        if not samples:
            raise ValueError("No bootstrap resample contained both outcome classes.")
        intervals = np.percentile(samples, [2.5, 97.5], axis=0).T
        summary["region_bootstrap_95"] = dict(zip(keys, intervals.tolist()))
        summary["valid_bootstrap_resamples"] = len(samples)
    return summary


def save_gain_curve(path, curves):
    """Plot mean catch at each flag rate for the primary outcome."""
    from matplotlib.figure import Figure

    fig = Figure()
    ax = fig.subplots()
    for name, (target, predictions) in curves.items():
        gains = []
        for scores in predictions:
            order = np.argsort(-scores)
            sorted_scores = scores[order]
            ends = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(target)]
            caught = np.r_[0, target[order].cumsum()][ends] / target.sum()
            gains.append(np.interp(np.linspace(0, 1, 101), ends / len(target), caught))
        ax.plot(np.linspace(0, 100, 101), 100 * np.mean(gains, axis=0), label=name)
    ax.plot([0, 100], [0, 100], "--", color="gray", label="Random expectation")
    ax.set(xlabel="Fires flagged (%)", ylabel="Fires ≥1,000 acres caught (%)")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    """Run out-of-fold wildfire watch-list experiments."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/large_fire_ranking_baseline.json"))
    parser.add_argument("--scheme", choices=("region", "year", "random"), default="region")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--models", choices=("hist", "random", "logistic", "forest", "mlp", "binary_mlp", "multi_mlp", *THRESHOLD_ENSEMBLES),
                        nargs="+", default=["hist"])
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--gain-curve", type=Path)
    parser.add_argument("--features", choices=("model3", "owner", "owner_known", "raw", "raw_without_owner"),
                        default="model3")
    parser.add_argument("--owner-audit", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--reliability-plot", type=Path)
    args = parser.parse_args()
    if args.reliability_plot and not args.calibrate:
        parser.error("--reliability-plot requires --calibrate")
    if args.calibrate and args.models != ["hist"]:
        parser.error("--calibrate currently supports only --models hist")
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")

    if {"mlp", "binary_mlp", "multi_mlp"}.intersection(args.models):
        from .mlp_classifier import tf

        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.experimental.enable_op_determinism()

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    full, parts, provenance = load_experiment(args.data)
    df = full.loc[full.index.isin(pd.concat(parts).index)]
    features = raw_feature_columns(df, feature_sets(df)["model3_all"], args.features)
    cohorts = {"all": np.ones(len(df), dtype=bool)}
    if args.features != "model3" or args.owner_audit:
        if "OWNER_DESCR" not in df:
            parser.error("Rebuild the audited parquet with the updated cleaning notebook.")
        owner = df["OWNER_DESCR"].astype("string")
        known = (owner.notna() & ~owner.str.upper().isin(["MISSING/NOT SPECIFIED"])).to_numpy()
        df = df.assign(
            owner_known=known,
            OWNER_DESCR=owner.fillna("MISSING/NOT SPECIFIED").astype(object),
        )
        cohorts.update(owner_known=known, owner_missing=~known)
    for col in RANKING_RAW_CATEGORICAL:
        if col in features:
            df = df.assign(**{col: df[col].astype(object).where(df[col].notna(), np.nan)})
    if args.features != "model3" and args.models != ["hist"]:
        parser.error("Raw feature variants are currently supported only by --models hist.")
    seeds = args.seeds if args.scheme != "year" else args.seeds[:1]
    developed = [f"LC_{code}.0" for code in range(21, 25)]
    cohorts["non_developed"] = df[developed].eq(0).all(axis=1).to_numpy()
    groups = df[GROUP].to_numpy()
    results = {}
    curves = {}
    reliability = {}
    for threshold in (1000, 100):
        comparisons = {}
        for name in args.models:
            target, scores = evaluate(
                df, model_factory(name, df, args.scheme, threshold, features), features,
                threshold, args.scheme, seeds, calibrate=args.calibrate,
            )
            if args.calibrate:
                observed, predicted = calibration_curve(
                    np.tile(target, len(seeds)), scores.ravel(), n_bins=10, strategy="quantile",
                )
                reliability[str(threshold)] = {"observed": observed.tolist(), "predicted": predicted.tolist()}
            if threshold == 1000 and args.gain_curve:
                curves[name] = (target, scores)
            comparisons[name] = {
                cohort: summarize(target[mask], scores[:, mask], groups[mask], seeds, args.bootstrap)
                for cohort, mask in cohorts.items()
            }
            print(f"{threshold} acres, {name}: {comparisons[name]['all']['mean']}", flush=True)
        results[str(threshold)] = comparisons
    payload = {
        "data_sha256": provenance["data_sha256"],
        "rows": len(df),
        "git_commit": git_commit,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "scheme": args.scheme,
        "calibration": "nested sigmoid" if args.calibrate else None,
        "reliability": reliability,
        "seeds": seeds,
        "features": features,
        "models": args.models,
        "hist_parameters": HIST_PARAMS,
        "feature_variant": args.features,
        "threshold_ensembles": THRESHOLD_ENSEMBLES,
        "multitask": {"thresholds": MULTITASK_THRESHOLDS, "epochs": MULTITASK_EPOCHS},
        "bootstrap_resamples": args.bootstrap,
        "results_by_acre_threshold": results,
    }
    if args.owner_audit:
        owner_rows = df.assign(large_1000=df["FIRE_SIZE"].ge(1000), large_100=df["FIRE_SIZE"].ge(100))
        payload["owner_rates"] = {
            col: owner_rows.groupby(["FIRE_YEAR", col])[["large_1000", "large_100"]]
            .agg(["size", "sum", "mean"]).stack(level=0, future_stack=True)
            .reset_index().rename(columns={"level_2": "outcome", "size": "fires",
                                           "sum": "large_fires", "mean": "large_fire_rate"})
            .to_dict("records")
            for col in ("OWNER_DESCR", "owner_known")
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        pending = Path(directory) / args.output.name
        pending.write_text(json.dumps(payload, indent=2) + "\n")
        pending.replace(args.output)
    if args.reliability_plot:
        from matplotlib.figure import Figure

        fig = Figure()
        ax = fig.subplots()
        observed = reliability["1000"]["observed"]
        predicted = reliability["1000"]["predicted"]
        limit = max(observed + predicted)
        ax.plot(predicted, observed, "o-", label="Calibrated")
        ax.plot([0, limit], [0, limit], "--", label="Perfect calibration")
        ax.set(xlabel="Mean predicted probability", ylabel="Observed ≥1,000-acre fire rate")
        ax.legend()
        args.reliability_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.reliability_plot, dpi=160, bbox_inches="tight")
    if args.gain_curve:
        save_gain_curve(args.gain_curve, curves)


if __name__ == "__main__":
    main()
