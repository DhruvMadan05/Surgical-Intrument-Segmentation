"""Summarizes the validation ablation runs (see EXPERIMENTS.md).

Each run is a train_model.py call with --val-frames, which writes a log
CSV (epoch, mean_loss, val_iou, seconds) and a JSON of its settings next
to its checkpoint. This script reads every log in --log-dir and produces:
  - results/tables/experiments_validation.{md,csv}: settings, final,
    last-5-epoch mean and best validation IoU, and training time per run.
  - results/figures/experiments_validation.png: validation IoU per epoch.

Runs are identified by their log file name (e.g. E1_dice_aug.csv); the
settings are read from <config-dir>/<name>.json. train_model.py writes
that JSON next to the checkpoint; checkpoints are not committed, so the
JSONs are copied into the log directory, which is the default here.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

from segmentation import paths
from segmentation.plotting import (
    COLOR_ALT,
    COLOR_MODEL,
    TEXT_SECONDARY,
    apply_style,
)
from segmentation.reporting import write_tables


def read_run(log_path: Path, config_dir: Path) -> Dict:
    """Loads one run's per-epoch log and its settings JSON.

    Args:
        log_path: <name>.csv written by train_model.py --log.
        config_dir: Directory holding <name>.json; a missing JSON gives
            an empty config (shown as "?" in the table).
    """
    with open(log_path, newline="") as f:
        epochs = [
            {k: float(v) for k, v in row.items() if v != ""}
            for row in csv.DictReader(f)
        ]
    config_path = config_dir / f"{log_path.stem}.json"
    config = (
        json.loads(config_path.read_text()) if config_path.exists() else {}
    )
    return {"name": log_path.stem, "epochs": epochs, "config": config}


# Validation IoU moves by up to ~0.06 from one epoch to the next (the
# constant learning rate never settles), so the last epoch alone is a
# noisy summary. The mean over the last few epochs is reported next to it.
LAST_K = 5


def table_rows(runs: List[Dict]) -> List[list]:
    """One table row per run, in the order given."""
    rows = []
    for run in runs:
        val = [e["val_iou"] for e in run["epochs"]]
        best = max(range(len(val)), key=val.__getitem__)
        tail = val[-LAST_K:]
        cfg = run["config"]
        minutes = sum(e.get("seconds", 0) for e in run["epochs"]) / 60
        rows.append(
            [
                run["name"],
                cfg.get("loss", "?"),
                "yes" if cfg.get("augment") else "no",
                cfg.get("seed", "?"),
                f"{val[-1]:.4f}",
                f"{sum(tail) / len(tail):.4f} (min {min(tail):.4f})",
                f"{val[best]:.4f} (epoch {best + 1})",
                f"{run['epochs'][-1]['mean_loss']:.4f}",
                f"{minutes:.0f}",
            ]
        )
    return rows


def plot_runs(runs: List[Dict], out_path: Path) -> None:
    """Validation IoU per epoch: colour = loss, line style = augmentation.

    Lines are labelled at their right end as well as in the legend, so
    identity never depends on colour alone. Repeat runs with a seed other
    than 0 share their setting's colour and style but are drawn faded.
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for run in runs:
        cfg = run["config"]
        epochs = [int(e["epoch"]) for e in run["epochs"]]
        val = [e["val_iou"] for e in run["epochs"]]
        color = COLOR_ALT if cfg.get("loss") == "bce_dice" else COLOR_MODEL
        style = "-" if cfg.get("augment") else "--"
        repeat = cfg.get("seed", 0) != 0
        ax.plot(
            epochs,
            val,
            style,
            color=color,
            linewidth=1.5 if repeat else 2,
            alpha=0.45 if repeat else 1.0,
            label=run["name"],
        )
        ax.annotate(
            f"{run['name']}  {val[-1]:.3f}",
            (epochs[-1], val[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    # Early epochs are far below the rest; start the axis where the runs
    # become comparable so late-epoch differences stay visible.
    late = [e["val_iou"] for r in runs for e in r["epochs"][4:]]
    ax.set_ylim(min(late) - 0.01, max(late) + 0.01)
    # Extra room on the right is for the end-of-line labels.
    last_epoch = max(len(r["epochs"]) for r in runs)
    ax.set_xlim(right=last_epoch + 6)
    ax.set_xticks(range(0, last_epoch + 1, 5))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation IoU (frames 195-224, seq 1-8)")
    ax.set_title(
        "Validation IoU per epoch (solid = augmentation, "
        "blue = Dice, aqua = BCE + Dice)"
    )
    ax.legend(loc="lower right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Parses CLI arguments, writes the table and figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir", type=Path, default=paths.LOGS_DIR / "experiments"
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Where the run-settings JSONs are (default: --log-dir)",
    )
    parser.add_argument("--table-dir", type=Path, default=paths.TABLES_DIR)
    parser.add_argument(
        "--figure",
        type=Path,
        default=paths.FIGURES_DIR / "experiments_validation.png",
    )
    args = parser.parse_args()

    runs = [
        read_run(p, args.config_dir or args.log_dir)
        for p in sorted(args.log_dir.glob("*.csv"))
    ]
    if not runs:
        raise SystemExit(f"No run logs found in {args.log_dir}")

    write_tables(
        [
            "Run",
            "Loss",
            "Augmentation",
            "Seed",
            "Val IoU, last epoch",
            f"Val IoU, mean of last {LAST_K} epochs",
            "Best val IoU",
            "Final train loss",
            "Minutes",
        ],
        table_rows(runs),
        args.table_dir / "experiments_validation.md",
        args.table_dir / "experiments_validation.csv",
    )
    plot_runs(runs, args.figure)
    print((args.table_dir / "experiments_validation.md").read_text())
    print(f"Saved figure to {args.figure}")


if __name__ == "__main__":
    main()
