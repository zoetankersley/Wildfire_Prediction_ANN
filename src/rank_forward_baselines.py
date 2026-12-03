"""Put the baseline models through the same 2020 daily watch-list replay as the ranking model.

Every model trains on 2016–2018 fires, scores the 2020 fires, and flags its riskiest
10% each discovery day (see `rank_forward.daily_review`). Only the model changes, so
the counts of large fires caught are directly comparable.

    OMP_NUM_THREADS=1 python -m src.rank_forward_baselines
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from .data import DATA_PATH
from .rank_eval import HIST_PARAMS, RankedOutcomes, model_factory
from .rank_forward import LARGE_ACRES, daily_review, forward_setup

MODELS = ("logistic", "forest", "hist")
SEEDS = (42, 43, 44)   # 42 matches the single-seed run in results/large_fire_ranking_forward.json


def replay(model_name, df, train, test, columns, seed):
    """Fit one model on 2016–2018 and score the 2020 daily review."""
    y_train = train["FIRE_SIZE"].ge(LARGE_ACRES).to_numpy()
    y_test = test["FIRE_SIZE"].ge(LARGE_ACRES).to_numpy()
    # Imputers and scalers inside these pipelines are fit on the training fires only.
    model = model_factory(model_name, df, "year", LARGE_ACRES, columns)(seed, 0)
    model.fit(train[columns], y_train)
    scores = model.predict_proba(test[columns])[:, 1]
    return {
        "pooled": RankedOutcomes(y_test, scores).metrics(np.ones(len(test))),
        "daily": daily_review(y_test, scores, test["DISCOVERY_DOY"].to_numpy()),
    }


def mean_std(runs, section):
    """Mean and standard deviation over seeds for every metric in one section."""
    keys = runs[0][section]
    return {
        key: {
            "mean": float(np.mean([run[section][key] for run in runs])),
            "std": float(np.std([run[section][key] for run in runs])),
        }
        for key in keys
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/large_fire_ranking_baselines.json"))
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=("logistic", "forest", "hist", "binary_mlp"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    try:
        df, train, test, variants, provenance = forward_setup(args.data)
    except ValueError as error:
        parser.error(str(error))

    results = {}
    for model_name in args.models:
        results[model_name] = {}
        for variant, columns in variants.items():
            runs = [replay(model_name, df, train, test, columns, seed) for seed in args.seeds]
            results[model_name][variant] = {
                "pooled": mean_std(runs, "pooled"),
                "daily": mean_std(runs, "daily"),
                "per_seed": dict(zip(map(str, args.seeds), runs)),
            }
            caught = results[model_name][variant]["daily"]["caught"]
            print(f"{model_name:9s} {variant:28s} caught {caught['mean']:5.1f} ± {caught['std']:.1f}")

    payload = {
        "data_sha256": provenance["data_sha256"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "train_years": [2016, 2017, 2018],
        "test_year": 2020,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_positives": int(test["FIRE_SIZE"].ge(LARGE_ACRES).sum()),
        "large_acres": LARGE_ACRES,
        "seeds": args.seeds,
        "hist_parameters": HIST_PARAMS,
        "features": variants,
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
