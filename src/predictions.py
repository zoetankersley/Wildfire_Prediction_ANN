"""Save per-fire predictions in the one format that src/report.py reads.

Every experiment (MLP, random forest, anything else) should call `save_predictions`
at the end of its run. The report code then computes all metrics, curves and tables
itself from these files, so every model is scored by exactly the same code.

Example, at the end of a training script:

    from .predictions import save_predictions

    save_predictions(
        "mlp_v2",                                   # unique experiment name
        {
            "train":      {"y_true": y_train, "y_prob": p_train, "fire_id": ids_train, "region": reg_train},
            "validation": {"y_true": y_val,   "y_prob": p_val,   "fire_id": ids_val,   "region": reg_val},
            "test":       {"y_true": y_test,  "y_prob": p_test,  "fire_id": ids_test,  "region": reg_test},
        },
        config={"hidden_sizes": [64, 32], "class_weight": "sqrt", "seed": 42},
        large_acres=50,
    )

`y_true` is 1 for a large fire (FIRE_SIZE >= the cutoff) and 0 otherwise.
`y_prob` is the model's predicted probability that the fire is large (0 to 1).
`fire_id` and `region` are optional but make per-region analysis possible.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

PRED_DIR = Path(__file__).resolve().parent.parent / "docs" / "predictions"
SPLITS = ("train", "validation", "test")


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_predictions(experiment, parts, config=None, large_acres=None, out_dir=PRED_DIR):
    """Write docs/predictions/<experiment>.csv.gz (one row per fire per split) and
    <experiment>.json (config and bookkeeping). Re-using a name overwrites the old files."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", experiment):
        raise ValueError("experiment name may only contain letters, digits, '_', '-' and '.'")
    if "test" not in parts:
        raise ValueError("parts must include a 'test' split")

    frames, counts = [], {}
    for split, part in parts.items():
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; use one of {SPLITS}")
        y_true = np.asarray(part["y_true"]).astype(int)
        y_prob = np.asarray(part["y_prob"], dtype=float)
        if y_true.shape != y_prob.shape or y_true.ndim != 1:
            raise ValueError(f"{split}: y_true and y_prob must be 1-D and the same length")
        if not set(np.unique(y_true)) <= {0, 1}:
            raise ValueError(f"{split}: y_true must contain only 0 and 1")
        if not np.isfinite(y_prob).all() or y_prob.min() < 0 or y_prob.max() > 1:
            raise ValueError(f"{split}: y_prob must be finite probabilities between 0 and 1")
        n = len(y_true)
        frames.append(pd.DataFrame({
            "experiment": experiment,
            "split": split,
            "fire_id": np.asarray(part["fire_id"]).astype(str) if part.get("fire_id") is not None else "",
            "region": np.asarray(part["region"]).astype(str) if part.get("region") is not None else "",
            "y_true": y_true,
            "y_prob": y_prob,
        }))
        counts[split] = {"rows": n, "positives": int(y_true.sum())}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out_dir / f"{experiment}.csv.gz", index=False)
    meta = {
        "experiment": experiment,
        "large_acres": large_acres,
        "config": config or {},
        "counts": counts,
        "git_commit": _git_commit(),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / f"{experiment}.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return out_dir / f"{experiment}.csv.gz"
