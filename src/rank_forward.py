"""Backtest a daily wildfire watch list using a fixed model and earlier years."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from .data import (
    DATA_PATH, DISCOVERY_CONTEXT, DISCOVERY_STATION_COUNTS, GEOGRAPHY, SPLIT_SEED,
    feature_sets, load_experiment,
)
from .rank_eval import HIST_PARAMS, RankedOutcomes, hist_model


def daily_review(target, scores, days):
    """Review the highest 10% per day, rounding up and averaging boundary ties."""
    queue = pd.DataFrame({"day": days, "score": scores, "large": target})
    flagged = 0
    caught = 0.0
    random_caught = 0.0
    for _, day in queue.groupby("day"):
        budget = (len(day) + 9) // 10
        cutoff = day["score"].nlargest(budget).iloc[-1]
        above = day["score"].gt(cutoff)
        tied = day["score"].eq(cutoff)
        caught += day.loc[above, "large"].sum()
        caught += (budget - above.sum()) * day.loc[tied, "large"].mean()
        flagged += budget
        random_caught += budget * day["large"].mean()
    return {
        "days": int(queue["day"].nunique()),
        "flagged": flagged,
        "flagged_share": flagged / len(queue),
        "caught": float(caught),
        "random_expected_caught": float(random_caught),
        "catch": float(caught / target.sum()),
        "precision": float(caught / flagged),
    }


LARGE_ACRES = 1000


def forward_setup(data_path):
    """Return the 2016–2018 training fires, 2020 test fires, feature variants and provenance."""
    full, parts, provenance = load_experiment(data_path)
    df = full.loc[full.index.isin(pd.concat(parts).index)]
    train = df[df["FIRE_YEAR"].between(2016, 2018)]
    test = df[df["FIRE_YEAR"].eq(2020)]
    if test["DISCOVERY_DOY"].isna().any():
        raise ValueError("The 2020 test fires must all have a discovery day.")
    missing = [column for column in DISCOVERY_STATION_COUNTS if column not in df]
    if missing:
        raise ValueError("Rebuild the audited parquet with the updated cleaning notebook to include fire-station counts.")
    static = GEOGRAPHY + [
        col for col in feature_sets(df)["model3_all"] if col.startswith(("LC_", "EVT_"))
    ]
    variants = {
        "location_season": DISCOVERY_CONTEXT,
        "terrain_land_cover": list(dict.fromkeys(DISCOVERY_CONTEXT + static)),
        "terrain_land_cover_stations": list(dict.fromkeys(
            DISCOVERY_CONTEXT + static + DISCOVERY_STATION_COUNTS
        )),
    }
    return df, train, test, variants, provenance


def main():
    """Train on 2016–2018 and score the daily queues in 2020."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/large_fire_ranking_forward.json"))
    args = parser.parse_args()
    try:
        df, train, test, variants, provenance = forward_setup(args.data)
    except ValueError as error:
        parser.error(str(error))
    threshold = LARGE_ACRES
    y_train = train["FIRE_SIZE"].ge(threshold)
    y_test = test["FIRE_SIZE"].ge(threshold).to_numpy()
    comparisons = {}
    for name, columns in variants.items():
        model = hist_model(SPLIT_SEED, columns)
        model.fit(train[columns], y_train)
        scores = model.predict_proba(test[columns])[:, 1]
        comparisons[name] = {
            "features": columns,
            "pooled": RankedOutcomes(y_test, scores).metrics(np.ones(len(test))),
            "daily": daily_review(y_test, scores, test["DISCOVERY_DOY"].to_numpy()),
        }
    payload = {
        "data_sha256": provenance["data_sha256"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "train_years": [2016, 2017, 2018],
        "test_year": 2020,
        "train_rows": len(train),
        "train_positives": int(y_train.sum()),
        "test_rows": len(test),
        "test_positives": int(y_test.sum()),
        "large_acres": threshold,
        "seed": SPLIT_SEED,
        "hist_parameters": HIST_PARAMS,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
