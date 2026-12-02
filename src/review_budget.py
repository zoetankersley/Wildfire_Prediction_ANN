"""Compare two historical fire watch lists at a saved review budget."""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_summary(variant, acres):
    """Read the all-fires summary for one model and outcome."""
    path = RESULTS / f"large_fire_ranking_{variant}.json"
    data = json.loads(path.read_text())
    return data, data["results_by_acre_threshold"][str(acres)]["hist"]["all"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(5, 10, 20), default=10)
    parser.add_argument("--acres", type=int, choices=(100, 1000), default=1000)
    args = parser.parse_args()

    original_run, original = load_summary("baseline", args.acres)
    enriched_run, enriched = load_summary("raw_without_owner", args.acres)
    for field in ("rows", "scheme", "seeds"):
        if original_run[field] != enriched_run[field]:
            parser.error(f"The saved runs use different values for {field}.")
    budget = args.budget
    flag_key = f"flagged_at_{budget}"
    if original["positives"] != enriched["positives"] or original["mean"][flag_key] != enriched["mean"][flag_key]:
        parser.error("The saved runs use different review budgets or outcome counts.")
    flagged = int(original["mean"][flag_key])
    before = original["mean"][f"caught_at_{budget}"]
    after = enriched["mean"][f"caught_at_{budget}"]
    lo, hi = enriched["region_bootstrap_95"][f"catch_at_{budget}"]

    print(f"Historical California fires reaching {args.acres:,} acres")
    print(f"Review the top {budget}%: {flagged:,} of {original['rows']:,} fires")
    print(f"Reached the cutoff: {original['positives']:,} fires in the full dataset")
    print(f"On the original model's list: {before:,.1f} on average")
    print(f"On the richer model's list (excluding owner): {after:,.1f} on average")
    print(f"Change at the same budget: {after - before:+,.1f} large fires")
    print(f"Richer model's catch rate: {after / original['positives']:.1%} "
          f"(regional bootstrap range {lo:.1%}–{hi:.1%})")
    print(f"Flags below the acreage cutoff with the richer model: {flagged - after:,.1f} on average")


if __name__ == "__main__":
    main()
