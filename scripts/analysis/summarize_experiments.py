"""Summarizes the validation ablation runs (see EXPERIMENTS.md).

Each run is a train_model.py call with --val-frames, which writes a log
CSV (epoch, mean_loss, val_iou, seconds) and a JSON of its settings next
to its checkpoint. This script reads every log in --log-dir and produces:
  - results/tables/experiments_validation.{md,csv}: settings, final,
    last-5-epoch mean and best validation IoU, and training time per run.
  - results/tables/experiments_by_setting.{md,csv}: the same, averaged
    over seeds for each (loss, augmentation) setting.
  - results/tables/experiments_test.{md,csv}: each run's test-set IoU, if
    evaluate_model.py results exist in --test-dir (reported only).
  - results/figures/experiments_validation.png: validation IoU per epoch,
    one panel per (loss, augmentation) setting.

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
from segmentation.dataset import HELD_OUT_SEQUENCES
from segmentation.reporting import (
    frame_weighted_mean,
    load_metrics,
    write_tables,
)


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


# Panel order for the 2x2 figure: (loss, augmentation) -> panel title.
SETTINGS = (
    (("dice", False), "Dice, no augmentation"),
    (("dice", True), "Dice + augmentation"),
    (("bce_dice", False), "BCE + Dice, no augmentation"),
    (("bce_dice", True), "BCE + Dice + augmentation"),
)
# Line style per seed within a panel (seed 0 and 1 differ by fading).
SEED_STYLES = ("-", "-", "--", ":")
# Light gray for the other settings' runs drawn behind each panel.
CONTEXT_GRAY = "#d4d3ce"


def _setting(run: Dict) -> tuple:
    """(loss, augment) of a run, the key used to assign it to a panel."""
    cfg = run["config"]
    return cfg.get("loss"), bool(cfg.get("augment"))


def setting_rows(runs: List[Dict]) -> List[list]:
    """One row per (loss, augmentation) setting, aggregated over seeds.

    Single runs are too noisy to compare settings (see LAST_K), so the
    mean over seeds is what EXPERIMENTS.md compares; the range shows the
    seed-to-seed spread next to it.
    """
    rows = []
    for key, title in SETTINGS:
        mine = [r for r in runs if _setting(r) == key]
        if not mine:
            continue
        last = [r["epochs"][-1]["val_iou"] for r in mine]
        tail = [
            sum(e["val_iou"] for e in r["epochs"][-LAST_K:])
            / len(r["epochs"][-LAST_K:])
            for r in mine
        ]
        rows.append(
            [
                title,
                len(mine),
                f"{sum(last) / len(last):.4f}",
                f"{min(last):.4f}-{max(last):.4f}",
                f"{sum(tail) / len(tail):.4f}",
            ]
        )
    return rows


def test_rows(runs: List[Dict], test_dir: Path) -> List[list]:
    """Test-set IoU of each run that has a test_<name>.json in test_dir.

    These scores are reported for completeness only; settings are chosen
    on validation. Sequence 7 gets its own column because it is where the
    runs differ most (ERROR_ANALYSIS.md).
    """
    rows = []
    for run in runs:
        path = test_dir / f"test_{run['name']}.json"
        if not path.exists():
            continue
        metrics = load_metrics(path)
        sequences = [int(n) for n in metrics["per_sequence"]]
        seen = [n for n in sequences if n not in HELD_OUT_SEQUENCES]
        rows.append(
            [
                run["name"],
                run["config"].get("seed", "?"),
                f"{frame_weighted_mean(metrics, sequences):.4f}",
                f"{frame_weighted_mean(metrics, HELD_OUT_SEQUENCES):.4f}",
                f"{frame_weighted_mean(metrics, seen):.4f}",
                f"{metrics['per_sequence']['7']['mean_iou']:.4f}",
            ]
        )
    return rows


def plot_runs(runs: List[Dict], out_path: Path) -> None:
    """Validation IoU per epoch, one panel per setting (small multiples).

    A single panel with every run was unreadable: the runs end within
    0.004 of each other, so end labels collided. Each panel instead draws
    its setting's runs in colour (blue = Dice, aqua = BCE + Dice; seed 0
    solid, other seeds lighter) over all other runs in light gray, and
    names the setting and each run's last-epoch value in its title, so
    identity never depends on colour alone. The y-axis is shared.
    """
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey=True)
    # Early epochs are far below the rest; start the axis where the runs
    # become comparable so late-epoch differences stay visible.
    late = [e["val_iou"] for r in runs for e in r["epochs"][4:]]
    for ax, (key, title) in zip(axes.flat, SETTINGS):
        mine = [r for r in runs if _setting(r) == key]
        for run in runs:
            if _setting(run) != key:
                ax.plot(
                    [int(e["epoch"]) for e in run["epochs"]],
                    [e["val_iou"] for e in run["epochs"]],
                    color=CONTEXT_GRAY,
                    linewidth=1,
                )
        color = COLOR_ALT if key[0] == "bce_dice" else COLOR_MODEL
        finals = []
        for run in sorted(mine, key=lambda r: r["config"].get("seed", 0)):
            seed = run["config"].get("seed", 0)
            val = [e["val_iou"] for e in run["epochs"]]
            ax.plot(
                [int(e["epoch"]) for e in run["epochs"]],
                val,
                color=color,
                linewidth=2,
                alpha=1.0 if seed == 0 else 0.5,
                # Repeats share the faded colour, so later seeds also get
                # a distinct dash pattern to stay distinguishable.
                linestyle=SEED_STYLES[seed % len(SEED_STYLES)],
                label=f"seed {seed}",
            )
            finals.append(f"seed {seed}: {val[-1]:.3f}")
        ax.set_title(
            f"{title}\nlast epoch " + ", ".join(finals),
            fontsize=10,
            loc="left",
        )
        if len(mine) > 1:
            ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.set_ylim(min(late) - 0.005, max(late) + 0.005)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation IoU")
    fig.suptitle(
        "Validation IoU per epoch (frames 195-224 of sequences 1-8); "
        "gray = the other settings",
        fontsize=11,
        color=TEXT_SECONDARY,
    )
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
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=paths.METRICS_DIR / "experiments",
        help="Where evaluate_model.py wrote test_<run>.json (optional)",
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
    # A run that is still on its first epoch has a header-only log.
    for run in runs:
        if not run["epochs"]:
            print(f"Skipping {run['name']}: no completed epochs yet")
    runs = [r for r in runs if r["epochs"]]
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
    write_tables(
        [
            "Setting",
            "Runs (seeds)",
            "Val IoU, last epoch, mean",
            "Range over seeds",
            f"Val IoU, mean of last {LAST_K} epochs, mean",
        ],
        setting_rows(runs),
        args.table_dir / "experiments_by_setting.md",
        args.table_dir / "experiments_by_setting.csv",
    )
    names = ["experiments_validation", "experiments_by_setting"]
    tests = test_rows(runs, args.test_dir)
    if tests:
        write_tables(
            [
                "Run",
                "Seed",
                "Test IoU, all 10",
                "Held-out 9-10",
                "Sequences 1-8",
                "Sequence 7",
            ],
            tests,
            args.table_dir / "experiments_test.md",
            args.table_dir / "experiments_test.csv",
        )
        names.append("experiments_test")
    plot_runs(runs, args.figure)
    for name in names:
        print((args.table_dir / f"{name}.md").read_text())
    print(f"Saved figure to {args.figure}")


if __name__ == "__main__":
    main()
