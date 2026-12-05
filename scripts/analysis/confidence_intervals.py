"""95% confidence intervals for the headline IoU numbers.

Uses the moving-block bootstrap in segmentation/stats.py, which resamples
runs of neighbouring frames within each sequence so that temporally
correlated frames are not counted as independent evidence. For contrast
the table also gives the width an ordinary frame-level (i.i.d.) bootstrap
would report.

Reads per-frame IoU from results/metrics/model_eval.json and
baseline_threshold.json (written with keep_per_frame=True), and optionally
results/metrics/inference_variants_test.csv for paired differences
between inference settings. Writes:
  - results/tables/confidence_intervals.{md,csv}: mean IoU with 95% CI
    for each method on all 10 sequences, held-out 9-10, and 1-8.
  - results/tables/paired_differences.{md,csv}: mean difference and 95%
    CI for U-Net minus baseline and, if available, each inference
    variant minus the reference variant. A CI that excludes 0 means the
    difference is unlikely to be resampling noise.

Caveat: the bootstrap covers frame-sampling noise only. It says nothing
about run-to-run training variation (a different seed gives a different
model), which needs repeated training runs.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from segmentation import paths
from segmentation.dataset import HELD_OUT_SEQUENCES
from segmentation.reporting import load_metrics, write_tables
from segmentation.stats import DEFAULT_BLOCK, confidence_interval

PerSequence = Dict[int, List[float]]

# Inference variants given a paired-difference row against "nearest". The
# variants CSV holds the full grid (threshold sweep etc.); only the options
# discussed in EXPERIMENTS.md are listed, to keep the table readable.
PAIRED_VARIANTS = (
    "bilinear",
    "bilinear+tta",
    "bilinear+min2000",
    "bilinear+border",
    "bilinear+border+min2000",
)

GROUPS = (
    ("All 10", lambda n: True),
    ("Held-out 9-10", lambda n: n in HELD_OUT_SEQUENCES),
    ("Sequences 1-8", lambda n: n not in HELD_OUT_SEQUENCES),
)


def per_frame_from_metrics(metrics: Dict) -> PerSequence:
    """Sequence -> per-frame IoU list from an evaluate_by_sequence JSON."""
    out = {}
    for n, entry in metrics["per_sequence"].items():
        if "per_frame_iou" not in entry:
            raise KeyError(
                "No per-frame scores in the metrics file; re-run the "
                "evaluation script (it now saves them)."
            )
        out[int(n)] = entry["per_frame_iou"]
    return out


def per_frame_from_variants(path: Path) -> Dict[str, PerSequence]:
    """Variant -> sequence -> per-frame IoU from a variants CSV."""
    out: Dict[str, PerSequence] = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["variant"]][int(r["sequence"])].append(float(r["iou"]))
    return out


def subset(values: PerSequence, keep) -> PerSequence:
    """Only the sequences for which keep(sequence) is True."""
    return {n: v for n, v in values.items() if keep(n)}


def difference(a: PerSequence, b: PerSequence) -> PerSequence:
    """Per-frame a - b (both must list the same frames in the same order)."""
    return {n: (np.asarray(a[n]) - np.asarray(b[n])).tolist() for n in a}


def ci_cell(values: PerSequence, block: int, signed: bool = False) -> str:
    """'mean [low, high]' for one group."""
    mean, low, high = confidence_interval(values, block=block)
    fmt = "{:+.3f}" if signed else "{:.3f}"
    return f"{fmt.format(mean)} [{fmt.format(low)}, {fmt.format(high)}]"


def main() -> None:
    """Parses CLI arguments and writes both tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=paths.MODEL_METRICS)
    parser.add_argument(
        "--baseline", type=Path, default=paths.BASELINE_METRICS
    )
    parser.add_argument(
        "--variants",
        type=Path,
        default=paths.METRICS_DIR / "inference_variants_test.csv",
    )
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--table-dir", type=Path, default=paths.TABLES_DIR)
    args = parser.parse_args()

    methods = {
        "Otsu baseline": per_frame_from_metrics(load_metrics(args.baseline)),
        "U-Net": per_frame_from_metrics(load_metrics(args.model)),
    }

    # --- Table 1: each method's IoU with its CI ---
    rows = []
    for name, values in methods.items():
        row = [name]
        for _, keep in GROUPS:
            row.append(ci_cell(subset(values, keep), args.block))
        _, lo1, hi1 = confidence_interval(values, block=1)
        _, lo, hi = confidence_interval(values, block=args.block)
        row.append(f"±{(hi - lo) / 2:.3f} vs ±{(hi1 - lo1) / 2:.3f}")
        rows.append(row)
    write_tables(
        ["Method"]
        + [f"IoU, {g} [95% CI]" for g, _ in GROUPS]
        + [f"Half-width, all 10: block {args.block} vs i.i.d."],
        rows,
        args.table_dir / "confidence_intervals.md",
        args.table_dir / "confidence_intervals.csv",
    )

    # --- Table 2: paired differences ---
    pairs = [
        (
            "U-Net - Otsu baseline",
            difference(methods["U-Net"], methods["Otsu baseline"]),
        )
    ]
    if args.variants.exists():
        variants = per_frame_from_variants(args.variants)
        reference = variants["nearest"]
        for name in PAIRED_VARIANTS:
            if name in variants:
                pairs.append(
                    (
                        f"{name} - nearest",
                        difference(variants[name], reference),
                    )
                )
    rows = []
    for name, diff in pairs:
        rows.append(
            [name]
            + [
                ci_cell(subset(diff, keep), args.block, signed=True)
                for _, keep in GROUPS
            ]
        )
    write_tables(
        ["Difference"] + [f"{g} [95% CI]" for g, _ in GROUPS],
        rows,
        args.table_dir / "paired_differences.md",
        args.table_dir / "paired_differences.csv",
    )

    for name in ("confidence_intervals", "paired_differences"):
        print((args.table_dir / f"{name}.md").read_text())


if __name__ == "__main__":
    main()
