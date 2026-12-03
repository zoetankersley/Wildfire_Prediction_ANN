"""Neural network (MLP) for the large-fire watch list, scored the same way as the tree models.

The task is the one in src/rank_forward.py: train on 2016-2018 fires, score the 2020 fires, and at
the end of each discovery day flag the riskiest 10%. Count how many fires that reached 1,000 acres
were flagged. Only the model changes, so the numbers sit next to the forest and boosting results.

Steps:
  1. Tune on earlier years, never on 2020. By default every setting is trained on years before a
     validation year and scored on that year: train 2016 -> validate 2017, train 2016-17 -> validate 2018,
     train 2016-18 -> validate 2019. That is about 176 large fires to judge on instead of the 34 in 2019
     alone, which makes the choice much less noisy. The setting with the best mean PR-AUC wins.
     Settings are a list of named one-at-a-time changes plus a seeded random search.
  2. Freeze that setting. Train it on 2016-2018 with several seeds for each feature set and score 2020
     once. Report the mean and spread over seeds, plus the score of the seed-averaged network.

    OMP_NUM_THREADS=1 python -m src.train_mlp_watchlist
    python -m src.train_mlp_watchlist --random-trials 0 --val-seeds 42 --seeds 42 43   # quick check
"""

import argparse
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import tensorflow as tf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from tensorflow import keras

from .data import DATA_PATH
from .mlp_classifier import ClassifierConfig, build_classifier
from .rank_eval import RankedOutcomes
from .rank_forward import LARGE_ACRES, daily_review, forward_setup
from .rank_forward_baselines import mean_std

# (validation year, training years). Training always comes strictly before the validation year.
ROLLING_FOLDS = ((2017, (2016,)), (2018, (2016, 2017)), (2019, (2016, 2017, 2018)))
SINGLE_FOLDS = ((2019, (2016, 2017, 2018)),)
FULL_FEATURES = "terrain_land_cover_stations"   # the feature set used for tuning
TUNING_METRIC = "average_precision"             # PR-AUC over all validation fires
MULTI_CUTOFFS = (10, 100, LARGE_ACRES, 5000)


@dataclass(frozen=True)
class WatchlistConfig:
    hidden_sizes: tuple[int, ...] = (64, 32)
    dropout: float = 0.0
    weight_decay: float = 0.0
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 0.001
    positive_weight: str = "sqrt"     # how much more a large fire counts: "none", "sqrt" or "balanced"
    cutoffs: tuple[int, ...] = (LARGE_ACRES,)   # one output per acreage cutoff; must include 1,000
    scaling: str = "standard"         # "standard" or "quantile" (squashes skewed columns into a bell shape)


def candidate_configs():
    """Named one-at-a-time changes around a sensible starting point."""
    base = WatchlistConfig()
    return {
        "base": base,
        "no_weights": replace(base, positive_weight="none"),
        "balanced_weights": replace(base, positive_weight="balanced"),
        "epochs_10": replace(base, epochs=10),
        "epochs_40": replace(base, epochs=40),
        "small": replace(base, hidden_sizes=(32,)),
        "wide": replace(base, hidden_sizes=(128, 64)),
        "deep": replace(base, hidden_sizes=(64, 32, 16)),
        "dropout": replace(base, dropout=0.2),
        "weight_decay": replace(base, weight_decay=0.01),
        "quantile": replace(base, scaling="quantile"),
        # One network that also learns "reached 10 / 100 / 5,000 acres", which gives it more to learn from
        # than the few huge fires alone. Only the 1,000-acre output is used to rank fires.
        "multi": replace(base, cutoffs=MULTI_CUTOFFS),
        "multi_dropout": replace(base, cutoffs=MULTI_CUTOFFS, dropout=0.2),
        "multi_quantile": replace(base, cutoffs=MULTI_CUTOFFS, scaling="quantile"),
    }


def random_configs(count, seed):
    """A seeded random search over the same knobs."""
    rng = random.Random(seed)
    configs = {}
    for i in range(count):
        configs[f"random_{i:02d}"] = WatchlistConfig(
            hidden_sizes=rng.choice(((32,), (64,), (64, 32), (128, 64), (128, 64, 32))),
            dropout=rng.choice((0.0, 0.1, 0.2, 0.3)),
            weight_decay=rng.choice((0.0, 1e-3, 1e-2, 1e-1)),
            epochs=rng.choice((5, 10, 15, 20, 30)),
            batch_size=rng.choice((128, 256, 512)),
            learning_rate=rng.choice((3e-4, 1e-3, 3e-3)),
            positive_weight=rng.choice(("none", "sqrt", "balanced")),
            cutoffs=MULTI_CUTOFFS if rng.random() < 0.5 else (LARGE_ACRES,),
            scaling=rng.choice(("standard", "quantile")),
        )
    return configs


class Preprocess:
    """Fill missing values with the training median, then scale. All statistics come from training fires only.

    'standard' centres and scales every column. 'quantile' turns each skewed column into a bell shape, which
    suits neural networks better; columns that are only ever 0 or 1 are left alone."""

    def __init__(self, scaling):
        if scaling not in ("standard", "quantile"):
            raise ValueError(f"Unknown scaling: {scaling}")
        self.scaling = scaling
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    def fit_transform(self, frame):
        filled = self.imputer.fit_transform(frame)
        if self.scaling == "standard":
            self.scaler = StandardScaler().fit(filled)
        else:
            self.numeric = np.array([np.unique(column).size > 2 for column in filled.T])
            self.scaler = QuantileTransformer(
                n_quantiles=min(1000, len(filled)), output_distribution="normal", random_state=0,
            )
            if self.numeric.any():
                self.scaler.fit(filled[:, self.numeric])
        return self._scale(filled)

    def transform(self, frame):
        return self._scale(self.imputer.transform(frame))

    def _scale(self, filled):
        if self.scaling == "standard":
            return self.scaler.transform(filled).astype("float32")
        out = filled.astype("float64")
        if self.numeric.any():
            out[:, self.numeric] = self.scaler.transform(filled[:, self.numeric])
        return out.astype("float32")


def positive_weights(labels, mode):
    """Weight for a large fire in the loss, one per output, from training labels only."""
    rate = np.clip(labels.mean(axis=0), 1e-6, 1.0)
    balanced = (1.0 - rate) / rate
    if mode == "none":
        return np.ones_like(rate)
    if mode == "balanced":
        return np.maximum(balanced, 1.0)
    if mode == "sqrt":
        return np.sqrt(np.maximum(balanced, 1.0))
    raise ValueError(f"Unknown positive_weight mode: {mode}")


def fit_scores(train, parts, columns, config, seed):
    """Train one network on `train` and return its 1,000-acre score for every fire in each of `parts`."""
    labels = (train["FIRE_SIZE"].to_numpy()[:, None] >= np.asarray(config.cutoffs)).astype("float32")
    head = config.cutoffs.index(LARGE_ACRES)
    preprocess = Preprocess(config.scaling)
    inputs = preprocess.fit_transform(train[columns])
    weight = tf.constant(positive_weights(labels, config.positive_weight), dtype=tf.float32)

    def loss(y_true, logits):
        return tf.reduce_sum(
            tf.nn.weighted_cross_entropy_with_logits(labels=y_true, logits=logits, pos_weight=weight), axis=1,
        )

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    with tf.device("/CPU:0"):
        network = ClassifierConfig(hidden_sizes=config.hidden_sizes, dropout=config.dropout)
        model = build_classifier(inputs.shape[1], len(config.cutoffs), network)
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=config.learning_rate, weight_decay=config.weight_decay),
            loss=loss,
        )
        model.fit(inputs, labels, epochs=config.epochs, batch_size=config.batch_size, shuffle=True,
                  verbose=0, callbacks=[keras.callbacks.TerminateOnNaN()])
        scores = [
            tf.math.sigmoid(model(preprocess.transform(part[columns]), training=False)[:, head]).numpy()
            for part in parts
        ]
    if not all(np.isfinite(s).all() for s in scores):
        raise FloatingPointError("The network produced non-finite scores; lower the learning rate.")
    return scores


def score_year(year, scores):
    """Pooled ranking metrics and the daily top-10% review for one year of fires."""
    target = year["FIRE_SIZE"].ge(LARGE_ACRES).to_numpy()
    return {
        "pooled": RankedOutcomes(target, scores).metrics(np.ones(len(year))),
        "daily": daily_review(target, scores, year["DISCOVERY_DOY"].to_numpy()),
    }


def make_folds(df, folds):
    """Split the data into (validation year, training fires, validation fires), checking each is usable."""
    result = []
    for year, train_years in folds:
        validation = df[df["FIRE_YEAR"].eq(year)]
        if validation["DISCOVERY_DOY"].isna().any():
            raise ValueError(f"The {year} fires must all have a discovery day.")
        if validation["FIRE_SIZE"].ge(LARGE_ACRES).sum() == 0:
            raise ValueError(f"No {year} fire reached {LARGE_ACRES:,} acres, so there is nothing to tune on.")
        result.append((year, df[df["FIRE_YEAR"].isin(train_years)], validation))
    return result


def tune(folds, columns, configs, seeds):
    """Score every setting on every validation fold. Returns trials and the best setting's name."""
    trials, best, best_score = {}, None, -1.0
    for label, config in configs.items():
        by_year = {}
        for year, train, validation in folds:
            runs = [score_year(validation, fit_scores(train, [validation], columns, config, seed)[0])
                    for seed in seeds]
            by_year[year] = {"pooled": mean_std(runs, "pooled"), "daily": mean_std(runs, "daily")}
        value = float(np.mean([f["pooled"][TUNING_METRIC]["mean"] for f in by_year.values()]))
        caught = float(np.mean([f["daily"]["caught"]["mean"] / int(v["FIRE_SIZE"].ge(LARGE_ACRES).sum())
                                for f, (_, _, v) in zip(by_year.values(), folds)]))
        trials[label] = {"config": asdict(config), "mean_validation_pr_auc": value,
                         "mean_share_caught": caught, "by_year": {str(y): f for y, f in by_year.items()}}
        years = "  ".join(f"{y}: {f['pooled'][TUNING_METRIC]['mean']:.4f}" for y, f in by_year.items())
        print(f"tuning {label:15} PR-AUC {value:.4f}  ({years})  share caught {caught:.1%}", flush=True)
        if value > best_score:
            best, best_score = label, value
    return trials, best


def final_runs(train, test, variants, config, seeds):
    """Train the frozen setting for every feature set and seed, and score the test year."""
    results = {}
    for variant, columns in variants.items():
        runs, all_scores = [], []
        for seed in seeds:
            scores = fit_scores(train, [test], columns, config, seed)[0]
            all_scores.append(scores)
            runs.append(score_year(test, scores))
        results[variant] = {
            "pooled": mean_std(runs, "pooled"),
            "daily": mean_std(runs, "daily"),
            "per_seed": dict(zip(map(str, seeds), runs)),
            # Average the networks' scores first, then review: usually steadier than any single seed.
            "seed_average": score_year(test, np.mean(all_scores, axis=0)),
        }
        caught = results[variant]["daily"]["caught"]
        print(f"final {variant:28} caught {caught['mean']:5.1f} ± {caught['std']:.1f}   "
              f"seed-average {results[variant]['seed_average']['daily']['caught']:.1f}", flush=True)
    return results


def print_reference(path, final):
    """Show Kate's tree results next to the MLP, if her file is there."""
    if not path.exists():
        return
    reference = json.loads(path.read_text())["models"]
    names = {"logistic": "logistic regression", "forest": "random forest", "hist": "gradient boosting"}
    print("\nLarge fires caught in the 2020 daily review (mean over seeds)")
    for variant in final:
        row = [f"MLP {final[variant]['daily']['caught']['mean']:5.1f}"]
        row += [f"{names[m]} {reference[m][variant]['daily']['caught']['mean']:5.1f}" for m in names if m in reference]
        print(f"  {variant:28} " + "   ".join(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/large_fire_ranking_mlp.json"))
    parser.add_argument("--validation", choices=("rolling", "2019"), default="rolling",
                        help="rolling = validate on 2017, 2018 and 2019 (default); 2019 = the 2019 fires only")
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[42, 43],
                        help="seeds used while tuning")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)),
                        help="seeds for the final test-year runs")
    parser.add_argument("--configs", nargs="+", choices=list(candidate_configs()), default=None,
                        help="only try these named settings (default: all)")
    parser.add_argument("--random-trials", type=int, default=24,
                        help="extra randomly drawn settings on top of the named ones (0 = none)")
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--reference", type=Path, default=Path("results/large_fire_ranking_baselines.json"))
    args = parser.parse_args()
    if args.random_trials < 0:
        parser.error("--random-trials must be 0 or more")

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()

    try:
        df, train, test, variants, provenance = forward_setup(args.data)
        folds = make_folds(df, ROLLING_FOLDS if args.validation == "rolling" else SINGLE_FOLDS)
    except ValueError as error:
        parser.error(str(error))

    configs = {name: config for name, config in candidate_configs().items()
               if args.configs is None or name in args.configs}
    configs.update(random_configs(args.random_trials, args.search_seed))
    n_large = sum(int(v["FIRE_SIZE"].ge(LARGE_ACRES).sum()) for _, _, v in folds)
    print(f"tuning {len(configs)} settings on {[y for y, _, _ in folds]} ({n_large} large fires to judge on), "
          f"{len(args.val_seeds)} seeds each", flush=True)
    trials, selected = tune(folds, variants[FULL_FEATURES], configs, args.val_seeds)

    print("\nBest five by mean validation PR-AUC (differences this small are mostly noise):")
    for label in sorted(trials, key=lambda k: -trials[k]["mean_validation_pr_auc"])[:5]:
        print(f"  {label:15} {trials[label]['mean_validation_pr_auc']:.4f}")
    print(f"selected {selected}: {trials[selected]['config']}\n", flush=True)

    final = final_runs(train, test, variants, configs[selected], args.seeds)
    print_reference(args.reference, final)

    payload = {
        "data_sha256": provenance["data_sha256"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {package: version(package)
                     for package in ("numpy", "pandas", "scikit-learn", "tensorflow", "keras")},
        "train_years": [2016, 2017, 2018],
        "validation_scheme": args.validation,
        "validation_folds": [{"year": y, "train_years": list(ty), "large_fires": int(v["FIRE_SIZE"].ge(LARGE_ACRES).sum())}
                             for (y, ty), (_, _, v) in zip(ROLLING_FOLDS if args.validation == "rolling" else SINGLE_FOLDS, folds)],
        "test_year": 2020,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_positives": int(test["FIRE_SIZE"].ge(LARGE_ACRES).sum()),
        "large_acres": LARGE_ACRES,
        "tuning_features": FULL_FEATURES,
        "tuning_metric": f"mean validation {TUNING_METRIC} over folds and seeds",
        "validation_seeds": args.val_seeds,
        "random_trials": args.random_trials,
        "search_seed": args.search_seed,
        "seeds": args.seeds,
        "selected_config": selected,
        "trials": trials,
        "features": variants,
        "models": {"mlp": final},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
