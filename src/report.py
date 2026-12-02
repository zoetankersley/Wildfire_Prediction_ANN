"""Results in one place: summary table and figures for every saved experiment.

Reads the files written by `src.predictions.save_predictions` (docs/predictions/),
computes every metric itself with one shared implementation, and produces:

  * a summary table (PR-AUC with bootstrap CI, train/val/test gap, operating point,
    top-k lift)
  * precision-recall curves, a gain (lift) chart, a calibration plot, a train/val/test
    gap chart and a confusion matrix at the validation-chosen threshold.

Use it from a notebook (see notebooks/results.ipynb) or from the command line:

    python -m src.report                 # reads docs/predictions, writes docs/results_summary.md
                                         # and docs/figures/*.png
    python -m src.report --demo          # same, on made-up predictions (to check the plumbing)

Rules the numbers follow:
  * PR-AUC is scikit-learn's average precision. The no-skill value is the share of large fires.
  * The decision threshold is chosen on the VALIDATION split only, then applied to test.
  * Confidence intervals bootstrap the test fires (resample with replacement).
"""

import argparse
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "docs" / "predictions"
FIG_DIR = ROOT / "docs" / "figures"
SUMMARY_PATH = ROOT / "docs" / "results_summary.md"
LIFT_FRACTIONS = (0.01, 0.05, 0.10, 0.20)


# ---------------------------------------------------------------- loading

def load_predictions(pred_dir=PRED_DIR):
    """Return (predictions DataFrame for all experiments, {experiment: metadata dict})."""
    pred_dir = Path(pred_dir)
    files = sorted(pred_dir.glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(
            f"No prediction files in {pred_dir}. Run an experiment that calls "
            "save_predictions, or try `python -m src.report --demo`."
        )
    preds = pd.concat(
        [pd.read_csv(f, dtype={"fire_id": str, "region": str}, keep_default_na=False) for f in files],
        ignore_index=True,
    )
    import json
    meta = {}
    for f in sorted(pred_dir.glob("*.json")):
        info = json.loads(f.read_text())
        meta[info.get("experiment", f.stem)] = info
    return preds, meta


def _part(preds, experiment, split):
    part = preds[(preds["experiment"] == experiment) & (preds["split"] == split)]
    return part["y_true"].to_numpy(), part["y_prob"].to_numpy()


# ---------------------------------------------------------------- metrics

def pr_auc(y_true, y_prob):
    """Average precision. NaN if there are no large fires to find."""
    if len(y_true) == 0 or y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def bootstrap_ci(y_true, y_prob, n_boot=500, seed=0, alpha=0.05):
    """Percentile bootstrap interval for PR-AUC, resampling fires with replacement."""
    rng = np.random.default_rng(seed)
    n, values = len(y_true), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() > 0:
            values.append(average_precision_score(y_true[idx], y_prob[idx]))
    if not values:
        return float("nan"), float("nan")
    return (float(np.percentile(values, 100 * alpha / 2)),
            float(np.percentile(values, 100 * (1 - alpha / 2))))


def choose_threshold(y_true, y_prob, target_recall=None):
    """Pick the probability cutoff on validation data.

    Default: the cutoff with the best F1 for the large class. If `target_recall` is
    given (for example 0.5), use the highest cutoff that still catches that share of
    large fires.
    """
    if y_true.sum() == 0:
        return float("nan")
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]          # one entry per threshold
    if target_recall is not None:
        ok = np.where(recall >= target_recall)[0]
        return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def operating_point(y_true, y_prob, threshold):
    """Precision, recall and share of fires flagged at a given cutoff."""
    flagged = y_prob >= threshold
    caught = int((flagged & (y_true == 1)).sum())
    return {
        "precision": caught / flagged.sum() if flagged.sum() else float("nan"),
        "recall": caught / y_true.sum() if y_true.sum() else float("nan"),
        "flagged_share": float(flagged.mean()),
        "tp": caught,
        "fp": int(flagged.sum()) - caught,
        "fn": int(y_true.sum()) - caught,
        "tn": int((~flagged & (y_true == 0)).sum()),
    }


def top_k_capture(y_true, y_prob, fraction):
    """Share of all large fires found in the riskiest `fraction` of fires."""
    if y_true.sum() == 0:
        return float("nan")
    k = max(int(ceil(fraction * len(y_true))), 1)
    order = np.argsort(-y_prob, kind="stable")
    return float(y_true[order[:k]].sum() / y_true.sum())


def summary_table(preds, n_boot=500, target_recall=None, seed=0):
    """One row per experiment, best test PR-AUC first."""
    rows = []
    for name in preds["experiment"].unique():
        y_te, p_te = _part(preds, name, "test")
        y_va, p_va = _part(preds, name, "validation")
        y_tr, p_tr = _part(preds, name, "train")
        if len(y_te) == 0:
            continue
        lo, hi = bootstrap_ci(y_te, p_te, n_boot=n_boot, seed=seed)
        row = {
            "experiment": name,
            "n_test": len(y_te),
            "large_in_test": int(y_te.sum()),
            "base_rate": float(y_te.mean()),
            "pr_auc_test": pr_auc(y_te, p_te),
            "ci_low": lo,
            "ci_high": hi,
            "pr_auc_val": pr_auc(y_va, p_va),
            "pr_auc_train": pr_auc(y_tr, p_tr),
            "roc_auc_test": float(roc_auc_score(y_te, p_te)) if 0 < y_te.sum() < len(y_te) else float("nan"),
        }
        row["train_test_gap"] = row["pr_auc_train"] - row["pr_auc_test"]
        threshold = choose_threshold(y_va, p_va, target_recall) if len(y_va) else float("nan")
        row["threshold"] = threshold
        if not np.isnan(threshold):
            op = operating_point(y_te, p_te, threshold)
            row.update({"precision": op["precision"], "recall": op["recall"],
                        "flagged_share": op["flagged_share"]})
        for frac in LIFT_FRACTIONS:
            row[f"top{int(frac * 100)}pct_captures"] = top_k_capture(y_te, p_te, frac)
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values("pr_auc_test", ascending=False, ignore_index=True)


def to_markdown(table):
    """Readable markdown version of summary_table (no extra packages needed)."""
    def pct(x):
        return "n/a" if pd.isna(x) else f"{100 * x:.0f}%"

    def num(x, digits=3):
        return "n/a" if pd.isna(x) else f"{x:.{digits}f}"

    header = ["Experiment", "PR-AUC test (95% CI)", "PR-AUC val", "PR-AUC train", "Train-test gap",
              "Precision", "Recall", "Flagged", "Top 10% captures", "ROC-AUC"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join([
            r["experiment"],
            f"{num(r['pr_auc_test'])} ({num(r['ci_low'])}-{num(r['ci_high'])})",
            num(r["pr_auc_val"]), num(r["pr_auc_train"]), num(r["train_test_gap"]),
            pct(r.get("precision", np.nan)), pct(r.get("recall", np.nan)),
            pct(r.get("flagged_share", np.nan)), pct(r["top10pct_captures"]),
            num(r["roc_auc_test"]),
        ]) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures

def _axes(ax):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.8))
    return ax


def plot_pr_curves(preds, split="test", experiments=None, ax=None):
    """Precision vs. recall for every experiment, with the no-skill line."""
    ax = _axes(ax)
    names = experiments or list(preds["experiment"].unique())
    base = None
    for name in names:
        y, p = _part(preds, name, split)
        if len(y) == 0 or y.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y, p)
        ax.plot(recall, precision, label=f"{name} (PR-AUC {pr_auc(y, p):.3f})")
        base = y.mean()
    if base is not None:
        ax.axhline(base, color="grey", linestyle="--", label=f"no skill ({base:.3f})")
    ax.set_xlabel("Recall (share of large fires caught)")
    ax.set_ylabel("Precision (share of flags that are right)")
    ax.set_title(f"Precision-recall, {split} set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    return ax


def plot_gain(preds, split="test", experiments=None, ax=None):
    """Share of large fires found when reviewing the riskiest X% of fires."""
    ax = _axes(ax)
    for name in experiments or list(preds["experiment"].unique()):
        y, p = _part(preds, name, split)
        if len(y) == 0 or y.sum() == 0:
            continue
        order = np.argsort(-p, kind="stable")
        captured = np.cumsum(y[order]) / y.sum()
        reviewed = np.arange(1, len(y) + 1) / len(y)
        ax.plot(reviewed, captured, label=name)
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="random order")
    ax.set_xlabel("Share of fires reviewed (riskiest first)")
    ax.set_ylabel("Share of large fires found")
    ax.set_title(f"Gain chart, {split} set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    return ax


def plot_calibration(preds, split="test", experiments=None, n_bins=10, ax=None):
    """Predicted probability vs. how often fires in that bin really were large."""
    ax = _axes(ax)
    top = 0.0
    for name in experiments or list(preds["experiment"].unique()):
        y, p = _part(preds, name, split)
        if len(y) == 0:
            continue
        bins = pd.qcut(pd.Series(p), q=n_bins, duplicates="drop")
        grouped = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).mean()
        ax.plot(grouped["p"], grouped["y"], marker="o", label=name)
        top = max(top, grouped["p"].max(), grouped["y"].max())
    ax.plot([0, top], [0, top], color="grey", linestyle="--", label="perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed share of large fires")
    ax.set_title(f"Calibration, {split} set (equal-size bins)")
    ax.legend(fontsize=8)
    return ax


def plot_split_gap(table, ax=None):
    """Train vs. validation vs. test PR-AUC. A tall train bar next to short others means overfitting."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6.4, 1.3 * len(table) + 3), 4.8))
    x = np.arange(len(table))
    width = 0.27
    ax.bar(x - width, table["pr_auc_train"], width, label="train")
    ax.bar(x, table["pr_auc_val"], width, label="validation")
    ax.bar(x + width, table["pr_auc_test"], width, label="test")
    if len(table):
        ax.axhline(table["base_rate"].iloc[0], color="grey", linestyle="--", label="no skill (test)")
    ax.set_xticks(x)
    ax.set_xticklabels(table["experiment"], rotation=30, ha="right")
    ax.set_ylabel("PR-AUC")
    ax.set_title("PR-AUC by split (overfitting check)")
    ax.legend(fontsize=8)
    return ax


def plot_confusion(preds, experiment, target_recall=None, ax=None):
    """Counts of right and wrong flags on test, at the cutoff chosen on validation."""
    ax = _axes(ax)
    y_va, p_va = _part(preds, experiment, "validation")
    y_te, p_te = _part(preds, experiment, "test")
    threshold = choose_threshold(y_va, p_va, target_recall)
    op = operating_point(y_te, p_te, threshold)
    grid = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
    # Colour on a log scale so the few large fires stay visible next to thousands of small ones.
    shade = np.log1p(grid)
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=shade.max())
    for i in range(2):
        for j in range(2):
            colour = "white" if shade[i, j] > 0.6 * shade.max() else "black"
            ax.text(j, i, f"{grid[i, j]:,}", ha="center", va="center", fontsize=12, color=colour)
    ax.set_xticks([0, 1], ["not flagged", "flagged large"])
    ax.set_yticks([0, 1], ["actually small", "actually large"])
    ax.set_title(f"{experiment}: test fires at cutoff {threshold:.3f}\n"
                 f"precision {op['precision']:.0%}, recall {op['recall']:.0%}")
    return ax


def save_figure(fig, name, fig_dir=FIG_DIR):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


# ---------------------------------------------------------------- demo + command line

def make_demo_predictions(out_dir, seed=0, large_rate=0.03):
    """Made-up predictions for three pretend models, only to check that the report works.
    The 'overfit' model is much better on train than on test, on purpose."""
    from .predictions import save_predictions
    rng = np.random.default_rng(seed)
    sizes = {"train": 28000, "validation": 7500, "test": 8000}
    skills = {"demo_logistic": (0.9, 0.9), "demo_forest": (1.3, 1.1), "demo_overfit_mlp": (3.0, 1.0)}
    labels = {s: (rng.random(n) < large_rate).astype(int) for s, n in sizes.items()}
    for name, (train_skill, other_skill) in skills.items():
        parts = {}
        for split, n in sizes.items():
            skill = train_skill if split == "train" else other_skill
            score = skill * labels[split] + rng.normal(size=n)
            parts[split] = {"y_true": labels[split], "y_prob": 1 / (1 + np.exp(-(score - 3.6)))}
        save_predictions(name, parts, config={"note": "DEMO DATA, not real results"},
                         large_acres=50, out_dir=out_dir)


def build_report(pred_dir=PRED_DIR, fig_dir=FIG_DIR, summary_path=SUMMARY_PATH,
                 n_boot=500, target_recall=None, title="Results summary"):
    import matplotlib.pyplot as plt
    preds, meta = load_predictions(pred_dir)
    table = summary_table(preds, n_boot=n_boot, target_recall=target_recall)
    paths = []
    for name, plotter in (("pr_curves", plot_pr_curves), ("gain_curves", plot_gain),
                          ("calibration", plot_calibration)):
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        plotter(preds, ax=ax)
        paths.append(save_figure(fig, name, fig_dir))
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(max(6.4, 1.3 * len(table) + 3), 4.8))
    plot_split_gap(table, ax=ax)
    paths.append(save_figure(fig, "split_gap", fig_dir))
    plt.close(fig)
    best = table["experiment"].iloc[0]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    plot_confusion(preds, best, target_recall, ax=ax)
    paths.append(save_figure(fig, f"confusion_{best}", fig_dir))
    plt.close(fig)

    cutoffs = sorted({str(m.get("large_acres")) for m in meta.values() if m.get("large_acres") is not None})
    base = table["base_rate"].iloc[0]
    lines = [
        f"# {title}", "",
        f"Large fire cutoff (acres): {', '.join(cutoffs) or 'not recorded'}. "
        f"Test set: {int(table['n_test'].iloc[0]):,} fires, {int(table['large_in_test'].iloc[0])} large "
        f"({100 * base:.1f}%), so a model with no skill scores a PR-AUC of about {base:.3f}.", "",
        to_markdown(table), "",
        "Precision, recall and flagged share use the cutoff that maximises F1 on the validation split"
        + (f" (or recall >= {target_recall})" if target_recall else "")
        + ", applied to the test set. 'Top 10% captures' is the share of large fires found in the "
        "riskiest 10% of fires. Confidence intervals bootstrap the test fires.", "",
        "Figures: " + ", ".join(f"`{p.name}`" for p in paths) + f" (in `{Path(fig_dir).name}/`).", "",
    ]
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text("\n".join(lines))
    return table, paths


def main():
    import matplotlib
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--output", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--target-recall", type=float, default=None,
                        help="choose the cutoff that catches this share of large fires (default: best F1)")
    parser.add_argument("--demo", action="store_true",
                        help="write made-up predictions to docs/predictions_demo and report on them")
    args = parser.parse_args()
    if args.demo:
        args.pred_dir = ROOT / "docs" / "predictions_demo"
        args.fig_dir = ROOT / "docs" / "figures_demo"
        args.output = ROOT / "docs" / "results_summary_demo.md"
        make_demo_predictions(args.pred_dir)
    table, paths = build_report(args.pred_dir, args.fig_dir, args.output, args.n_boot,
                                args.target_recall, "Results summary (DEMO DATA)" if args.demo else "Results summary")
    print(to_markdown(table))
    print(f"\nWrote {args.output} and {len(paths)} figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
