"""Run the Models 1-3 feature ablation for the size-class MLP classifier.

Same workflow as train_mlp.py, on the same regional split and features:
  1. Tune on Model 3 (richest features) with one seed: named variations of the
     baseline plus a seeded random search, scored by validation macro-F1.
  2. Freeze the config with the highest validation macro-F1.
  3. Train Models 1-3 with that config over several seeds and report mean/std.
Test predictions and metrics are computed only in step 3.
"""

import argparse
from dataclasses import asdict, replace
from importlib.metadata import version
import json
from pathlib import Path
import random

import numpy as np
import tensorflow as tf

from .data import DATA_PATH, MODEL_NAMES, TARGET, experiment_features, load_experiment
from .mlp_classifier import (
    ClassifierConfig, classification_metrics, encode_labels, fit_classifier, predict_classes,
)
from .train_mlp import git_commit

SCALAR_METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def candidate_configs(baseline, n_random, search_seed):
    """Named one-at-a-time variations, then a seeded random search."""
    named = {
        "baseline_balanced": baseline,
        "no_class_weights": replace(baseline, class_weight="none"),
        "sqrt_class_weights": replace(baseline, class_weight="sqrt"),
        "focal": replace(baseline, loss="focal"),
        "focal_sqrt_weights": replace(baseline, loss="focal", class_weight="sqrt"),
        "wider": replace(baseline, hidden_sizes=(128, 64)),
        "deeper": replace(baseline, hidden_sizes=(64, 32, 16)),
        "lower_learning_rate": replace(baseline, learning_rate=0.0003),
        "dropout": replace(baseline, dropout=0.15),
        "weight_decay": replace(baseline, weight_decay=0.001),
        "batch_norm": replace(baseline, batch_norm=True),
    }
    rng = random.Random(search_seed)
    for i in range(n_random):
        width, depth = rng.choice((32, 64, 128, 256)), rng.choice((1, 2, 3, 4))
        named[f"random_{i:02d}"] = replace(
            baseline,
            hidden_sizes=tuple(max(width // 2**d, 8) for d in range(depth)),
            learning_rate=10 ** rng.uniform(-4, -2.5),
            batch_size=rng.choice((64, 128, 256, 512)),
            loss=rng.choice(("ce", "focal")),
            class_weight=rng.choice(("none", "sqrt", "balanced")),
            dropout=rng.choice((0.0, 0.1, 0.2, 0.3, 0.5)),
            weight_decay=rng.choice((0.0, 1e-5, 1e-4, 1e-3, 1e-2)),
            batch_norm=rng.random() < 0.5,
        )
    return named


def summarize(runs):
    """Mean and sample std of each held-out metric over seeds."""
    def spread(values):
        values = np.asarray(values, dtype=float)
        std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(values.shape[1:])
        return values.mean(axis=0), std

    summary = {}
    for metric in SCALAR_METRICS:
        mean, std = spread([r["test"][metric] for r in runs])
        summary[metric] = {"mean": float(mean), "std": float(std)}
    mean, std = spread([r["test"]["per_class_recall"] for r in runs])
    summary["per_class_recall"] = {"mean": mean.tolist(), "std": std.tolist()}
    summary["confusion_matrix_mean"] = np.mean(
        [r["test"]["confusion_matrix"] for r in runs], axis=0
    ).tolist()
    return summary


def run_ablation(data_path, seeds, baseline, n_random):
    df, parts, metadata = load_experiment(data_path)
    if TARGET not in df:
        raise ValueError(f"Missing classification column: {TARGET}")
    if any(part[TARGET].isna().any() for part in parts):
        raise ValueError(f"Missing {TARGET} labels in the shared splits")

    classes = sorted(parts[0][TARGET].unique().tolist())
    n_classes = len(classes)
    y_train, y_val, y_test = (encode_labels(classes, part[TARGET]) for part in parts)
    groups, inputs = experiment_features(df, parts, MODEL_NAMES)

    # Reference: always predict the most common training class.
    majority = int(np.bincount(y_train, minlength=n_classes).argmax())
    reference = {
        "validation": classification_metrics(y_val, np.full(len(y_val), majority), n_classes),
    }
    print(f"majority-class ({classes[majority]}) "
          f"{reference['validation']['macro_f1']:.4f} validation macro-F1")

    def train_trial(name, config, seed, *, score_test=False):
        x_train, x_val, x_test = inputs[name]
        model, best_epoch, history = fit_classifier(
            x_train, y_train, x_val, y_val, n_classes, config, seed,
        )
        trial = {
            "seed": seed,
            "model": name,
            "config": asdict(config),
            "best_epoch": best_epoch,
            "validation": classification_metrics(y_val, predict_classes(model, x_val), n_classes),
        }
        if score_test:
            trial["test"] = classification_metrics(
                y_test, predict_classes(model, x_test), n_classes,
            )
        else:
            trial["history"] = history
        return trial

    # Step 1: tune on Model 3 using validation macro-F1 only.
    tuning_model, tuning_seed = MODEL_NAMES[-1], seeds[0]
    trials, selected, best_score = {}, None, -1.0
    for label, config in candidate_configs(baseline, n_random, tuning_seed).items():
        trial = train_trial(tuning_model, config, tuning_seed)
        trials[label] = trial
        score = trial["validation"]["macro_f1"]
        print(f"tuning {label:22} {score:.4f} validation macro-F1", flush=True)
        if score > best_score:
            selected, best_score = label, score
    chosen = ClassifierConfig(**{**trials[selected]["config"],
                                 "hidden_sizes": tuple(trials[selected]["config"]["hidden_sizes"])})
    print(f"selected {selected}")

    # Step 2/3: freeze the config, train every feature group on every seed.
    reference["test"] = classification_metrics(
        y_test, np.full(len(y_test), majority), n_classes,
    )
    ablation = {}
    for name in MODEL_NAMES:
        runs = [train_trial(name, chosen, seed, score_test=True) for seed in seeds]
        ablation[name] = {"runs": runs, "test_summary": summarize(runs)}
        s = ablation[name]["test_summary"]
        recall = ", ".join(
            f"{c} {r:.2f}" for c, r in zip(classes, s["per_class_recall"]["mean"])
        )
        print(f"{name} macro-F1 {s['macro_f1']['mean']:.4f} ± {s['macro_f1']['std']:.4f}, "
              f"balanced acc {s['balanced_accuracy']['mean']:.4f}, recall: {recall}", flush=True)

    return {
        **metadata,
        "git_commit": git_commit(),
        "training_seeds": seeds,
        "target": TARGET,
        "classes": classes,
        "features": {name: groups[name] for name in MODEL_NAMES},
        "versions": {
            package: version(package)
            for package in ("numpy", "pandas", "pyarrow", "scikit-learn", "tensorflow", "keras")
        },
        "majority_class_reference": {"class": classes[majority], **reference},
        "selected_config": selected,
        "tuning_model": tuning_model,
        "tuning_seed": tuning_seed,
        "tuning": trials,
        "ablation": ablation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("docs/mlp_classifier_results.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--random-trials", type=int, default=20,
                        help="random-search configs on top of the 11 named ones")
    parser.add_argument("--max-epochs", type=int, default=ClassifierConfig.max_epochs)
    parser.add_argument("--patience", type=int, default=ClassifierConfig.patience)
    args = parser.parse_args()
    if min(args.max_epochs, args.patience) < 1 or args.random_trials < 0:
        parser.error("--max-epochs and --patience must be positive; --random-trials >= 0")

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    baseline = ClassifierConfig(max_epochs=args.max_epochs, patience=args.patience)
    results = run_ablation(args.data, args.seeds, baseline, args.random_trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
