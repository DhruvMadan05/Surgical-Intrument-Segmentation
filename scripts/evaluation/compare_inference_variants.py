"""Compares inference settings for one checkpoint without retraining.

The network always runs at 320x256; what happens after that is a choice.
This script scores several choices on the same frames:
  - upsampling: "nearest" (threshold at 320x256, then enlarge each pixel
    to a 4x4 block; the original behaviour) vs "bilinear" (interpolate
    the probabilities to 1280x1024, then threshold).
  - flip test-time augmentation (TTA): average the prediction for the
    frame and its horizontal mirror.
  - threshold: 0.3-0.7 instead of 0.5.
  - post-processing (segmentation.postprocess): remove small regions,
    keep only regions touching the image border.

Each frame is run through the network once (twice with TTA); every
variant is derived from those probabilities, so the comparison is cheap
and exactly paired.

Choose settings on the validation split (--split val, with a checkpoint
trained with the same --val-frames, so those frames are unseen), then
confirm on the test split. Picking settings on the test split would make
the test score optimistic.

Outputs (NAME = --name, default "<split>"):
  - results/metrics/inference_variants_NAME.json: per-variant summary.
  - results/metrics/inference_variants_NAME.csv: per-frame IoU per
    variant (long format).
  - results/tables/inference_variants_NAME.{md,csv}: summary table.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from segmentation import paths
from segmentation.crop import crop_camera_view
from segmentation.dataset import (
    HELD_OUT_SEQUENCES,
    InstrumentSegDataset,
    all_sequences_test_pairs,
    split_validation,
    train_pairs,
)
from segmentation.metrics import iou
from segmentation.model import (
    frame_to_tensor,
    get_device,
    load_model,
    predict_probabilities,
    probabilities_to_mask,
)
from segmentation.postprocess import (
    keep_border_connected,
    remove_small_components,
)
from segmentation.reporting import write_tables

# Region-size cut-offs for remove_small_components, in pixels at
# 1280x1024 (1,310,720 px). 2,000 px is 0.15% of the frame, about a
# 45x45 px square: far smaller than any instrument in view, but larger
# than most of the spurious blobs seen in the error analysis.
MIN_AREAS = (500, 2000, 5000)
THRESHOLDS = (0.3, 0.4, 0.6, 0.7)

# The variant every other one is compared against.
REFERENCE = "nearest"

# Variant name -> function(maps) -> boolean mask, where `maps` holds the
# precomputed full-resolution probabilities ("plain", "tta") and the
# original-style nearest-upsampled mask ("nearest").
Maps = Dict[str, np.ndarray]
Variant = Callable[[Maps], np.ndarray]


def build_variants() -> Dict[str, Variant]:
    """The inference variants to score, in table order."""
    variants: Dict[str, Variant] = {
        "nearest": lambda m: m["nearest"],
        "bilinear": lambda m: m["plain"] > 0.5,
        "bilinear+tta": lambda m: m["tta"] > 0.5,
    }
    for t in THRESHOLDS:
        variants[f"bilinear+tta@{t}"] = lambda m, t=t: m["tta"] > t
    for area in MIN_AREAS:
        variants[f"bilinear+tta+min{area}"] = (
            lambda m, area=area: remove_small_components(m["tta"] > 0.5, area)
        )
    variants["bilinear+tta+border"] = lambda m: keep_border_connected(
        m["tta"] > 0.5
    )
    variants["bilinear+tta+border+min2000"] = lambda m: (
        remove_small_components(keep_border_connected(m["tta"] > 0.5), 2000)
    )
    return variants


def frames_for_split(
    split: str, dataset_root: Path, val_frames: int
) -> List[Tuple[int, Path, Path]]:
    """(sequence, frame path, mask path) for every frame in the split."""
    if split == "test":
        by_seq = all_sequences_test_pairs(dataset_root)
        return [(n, f, m) for n in sorted(by_seq) for f, m in by_seq[n]]
    _, val = split_validation(train_pairs(dataset_root), val_frames)
    return [(int(f.parent.parent.name.split("_")[-1]), f, m) for f, m in val]


def probability_maps(model, device, frame_path: Path) -> Maps:
    """Full-resolution probability maps (plain and TTA) for one frame."""
    full, tensor = frame_to_tensor(
        frame_path, InstrumentSegDataset.DEFAULT_SIZE
    )
    width, height = full.size
    maps: Maps = {}
    for name, tta in (("plain", False), ("tta", True)):
        probs = predict_probabilities(model, tensor, device, tta=tta)
        if name == "plain":
            maps["nearest"] = probabilities_to_mask(
                probs, full.size, upsample="nearest"
            )
        up = F.interpolate(
            probs, size=(height, width), mode="bilinear", align_corners=False
        )
        maps[name] = up.squeeze().cpu().numpy()
    return maps


def summarize(
    rows: List[Dict], variants: List[str], split: str
) -> Tuple[Dict, List[list]]:
    """Per-variant summary dict and table rows from per-frame rows."""
    ref = np.array([r[REFERENCE] for r in rows])
    held_out = np.array([r["sequence"] in HELD_OUT_SEQUENCES for r in rows])
    empty = np.array([r["gt_empty"] for r in rows])
    summary: Dict[str, Dict] = {}
    table = []
    for v in variants:
        scores = np.array([r[v] for r in rows])
        per_seq = {
            str(n): float(np.mean([r[v] for r in rows if r["sequence"] == n]))
            for n in sorted({r["sequence"] for r in rows})
        }
        entry = {
            "pooled_iou": float(scores.mean()),
            "delta_vs_reference": float(scores.mean() - ref.mean()),
            "frames_better": int((scores > ref + 1e-9).sum()),
            "frames_worse": int((scores < ref - 1e-9).sum()),
            "per_sequence_iou": per_seq,
            "empty_frames": int(empty.sum()),
            "false_alarms_on_empty": int((empty & (scores < 1.0)).sum()),
        }
        if split == "test":
            entry["held_out_iou"] = float(scores[held_out].mean())
        summary[v] = entry
        row = [
            v,
            f"{entry['pooled_iou']:.4f}",
            f"{entry['delta_vs_reference']:+.4f}",
            entry["frames_better"],
            entry["frames_worse"],
        ]
        if split == "test":
            row.append(f"{entry['held_out_iou']:.4f}")
        else:
            row.append(
                f"{entry['false_alarms_on_empty']} / {entry['empty_frames']}"
            )
        table.append(row)
    return summary, table


def main() -> None:
    """Parses CLI arguments, scores every variant, writes outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path, default=paths.DATASET_ROOT
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=paths.DEFAULT_CHECKPOINT
    )
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument(
        "--val-frames",
        type=int,
        default=30,
        help="Validation frames per sequence (must match training)",
    )
    parser.add_argument("--name", default=None, help="Output name suffix")
    parser.add_argument("--metrics-dir", type=Path, default=paths.METRICS_DIR)
    parser.add_argument("--table-dir", type=Path, default=paths.TABLES_DIR)
    args = parser.parse_args()
    name = args.name or args.split

    device = get_device()
    model = load_model(args.checkpoint, device)
    variants = build_variants()
    frames = frames_for_split(args.split, args.dataset_root, args.val_frames)
    print(f"Scoring {len(variants)} variants on {len(frames)} frames")

    rows: List[Dict] = []
    for seq, frame_path, mask_path in tqdm(frames, unit="frame"):
        gt = (
            np.array(crop_camera_view(Image.open(mask_path).convert("L")))
            > 127
        )
        maps = probability_maps(model, device, frame_path)
        row = {
            "sequence": seq,
            "frame": frame_path.name,
            "gt_empty": not gt.any(),
        }
        for v, fn in variants.items():
            row[v] = iou(fn(maps), gt)
        rows.append(row)

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_dir / f"inference_variants_{name}.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "frame", "variant", "iou"])
        for r in rows:
            for v in variants:
                writer.writerow([r["sequence"], r["frame"], v, f"{r[v]:.6f}"])

    summary, table = summarize(rows, list(variants), args.split)
    out = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "num_frames": len(rows),
        "reference_variant": REFERENCE,
        "variants": summary,
    }
    (args.metrics_dir / f"inference_variants_{name}.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )

    last = (
        "IoU, held-out 9-10"
        if args.split == "test"
        else "False alarms on empty frames"
    )
    write_tables(
        [
            "Variant",
            "Mean IoU",
            f"Change vs {REFERENCE}",
            "Frames better",
            "Frames worse",
            last,
        ],
        table,
        args.table_dir / f"inference_variants_{name}.md",
        args.table_dir / f"inference_variants_{name}.csv",
    )
    print((args.table_dir / f"inference_variants_{name}.md").read_text())


if __name__ == "__main__":
    main()
