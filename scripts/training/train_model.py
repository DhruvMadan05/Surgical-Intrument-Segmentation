"""Fine-tunes a U-Net (ResNet34 encoder) for binary instrument segmentation.

Trains on the standard EndoVis 2017 train split (instrument_dataset_1..8,
first 225 frames per sequence). The default loss is soft Dice, which
optimizes mask overlap directly and is robust to the instrument /
background class imbalance; `--loss bce_dice` adds per-pixel binary
cross-entropy. Saves a checkpoint (plus a JSON of the settings next to
it), a per-epoch log, and sanity-check overlays on a few training frames.

Options for experiments (see EXPERIMENTS.md):
  --val-frames N   hold out the last N training frames of each sequence
                   and log validation IoU every epoch, so settings can be
                   compared without touching the test set.
  --augment        random flip / affine / colour jitter
                   (segmentation.augment.TrainAugment).
  --loss           dice (default) or bce_dice.

Test-set evaluation is done separately by
scripts/evaluation/evaluate_model.py. Plot the log with
scripts/analysis/plot_training_loss.py.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from segmentation import paths
from segmentation.augment import TrainAugment
from segmentation.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    InstrumentSegDataset,
    split_validation,
    train_pairs,
)
from segmentation.model import build_unet, get_device

LOSSES = ("dice", "bce_dice")


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch (incl. DataLoader shuffling).

    GPU kernels (MPS/CUDA) can still be nondeterministic, so two runs with
    the same seed are close but not guaranteed bit-identical.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Soft Dice loss from raw (pre-sigmoid) logits."""
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    loss = 1 - (2 * intersection + eps) / (union + eps)
    return loss.mean()


def compute_loss(
    name: str, logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Training loss by name: soft Dice, or BCE + soft Dice."""
    loss = dice_loss(logits, targets)
    if name == "bce_dice":
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets
        )
    return loss


def batch_iou(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
) -> List[float]:
    """Per-image foreground IoU at network resolution (both empty = 1)."""
    pred = (torch.sigmoid(logits) > threshold).flatten(1)
    gt = targets.flatten(1) > 0.5
    inter = (pred & gt).sum(dim=1).float()
    union = (pred | gt).sum(dim=1).float()
    ious = torch.where(union > 0, inter / union.clamp(min=1), 1.0)
    return ious.cpu().tolist()


def validation_iou(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> float:
    """Mean per-frame IoU over a validation loader."""
    model.eval()
    ious: List[float] = []
    with torch.no_grad():
        for images, masks in loader:
            ious.extend(batch_iou(model(images.to(device)), masks.to(device)))
    model.train()
    return float(np.mean(ious))


def save_sanity_overlays(
    model: torch.nn.Module,
    dataset: InstrumentSegDataset,
    device: torch.device,
    out_dir: Path,
    num_examples: int = 6,
) -> None:
    """Saves input/ground-truth/prediction overlays for a few frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for i in range(min(num_examples, len(dataset))):
            image, mask = dataset[i]
            logits = model(image.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits) > 0.5).float()
            pred = pred.cpu().squeeze().numpy()

            denorm = image.numpy().transpose(1, 2, 0)
            denorm = np.clip(denorm * IMAGENET_STD + IMAGENET_MEAN, 0, 1)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(denorm)
            axes[0].set_title("input")
            axes[1].imshow(mask.squeeze().numpy(), cmap="gray")
            axes[1].set_title("ground truth")
            axes[2].imshow(pred, cmap="gray")
            axes[2].set_title("prediction")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"train_frame_{i}.png")
            plt.close(fig)
    model.train()


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path, default=paths.DATASET_ROOT
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=LOSSES, default="dice")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Random flip, affine and colour jitter on training frames",
    )
    parser.add_argument(
        "--val-frames",
        type=int,
        default=0,
        help=(
            "Hold out the last N training frames of each sequence as a "
            "validation set and log its IoU every epoch (0 = no "
            "validation; train on every training frame)"
        ),
    )
    parser.add_argument(
        "--cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decode and resize all frames once and keep them in memory",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Train on only the first N frames, for a quick overfit "
            "sanity check of the training loop"
        ),
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=paths.DEFAULT_CHECKPOINT
    )
    parser.add_argument("--log", type=Path, default=paths.TRAIN_LOG)
    parser.add_argument(
        "--overlays-dir",
        type=Path,
        default=paths.OVERLAYS_DIR / "sanity_train",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Checkpoint to load weights from before training, so a run "
            "interrupted partway through can continue instead of "
            "restarting from scratch"
        ),
    )
    parser.add_argument(
        "--start-epoch",
        type=int,
        default=1,
        help=(
            "Epoch number to resume at (e.g. 13 after an interrupted "
            "run that logged through epoch 12). Training runs through "
            "--epochs inclusive. The log is appended to, not "
            "overwritten, when this is > 1."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for weight init of the decoder and data shuffling",
    )
    return parser.parse_args()


def main() -> None:
    """Parses CLI arguments and runs the training loop."""
    args = parse_args()
    seed_everything(args.seed)

    # --- Data: train split is frames not in each sequence's test set,
    # optionally minus a validation tail per sequence ---
    device = get_device()
    print(f"Using device: {device}")

    fit_pairs, val_pairs = split_validation(
        train_pairs(args.dataset_root), args.val_frames
    )
    if args.limit:
        fit_pairs = fit_pairs[: args.limit]
    print(
        f"Training on {len(fit_pairs)} frames, validating on "
        f"{len(val_pairs)}"
    )

    augment = TrainAugment() if args.augment else None
    dataset = InstrumentSegDataset(
        fit_pairs, cache=args.cache, augment=augment
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    val_loader: Optional[DataLoader] = None
    if val_pairs:
        val_loader = DataLoader(
            InstrumentSegDataset(val_pairs, cache=args.cache),
            batch_size=args.batch_size,
        )

    # --- Model: ImageNet-pretrained encoder, unless resuming a checkpoint
    # (whose weights replace every parameter anyway) ---
    model = build_unet(pretrained_encoder=args.resume is None).to(device)
    if args.resume is not None:
        print(f"Resuming weights from {args.resume}")
        model.load_state_dict(torch.load(args.resume, map_location=device))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- Record the settings next to the checkpoint ---
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Paths are stored repo-relative (see paths.portable) so the JSON can
    # be committed next to the run's log.
    config = {
        k: paths.portable(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }
    config.update(
        num_train_frames=len(fit_pairs), num_val_frames=len(val_pairs)
    )
    args.checkpoint.with_suffix(".json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    # --- Training loop; the CSV log is appended to when resuming ---
    log_mode = "a" if args.start_epoch > 1 else "w"
    with open(args.log, log_mode, newline="") as log_file:
        writer = csv.writer(log_file)
        if args.start_epoch == 1:
            writer.writerow(["epoch", "mean_loss", "val_iou", "seconds"])

        for epoch in range(args.start_epoch, args.epochs + 1):
            model.train()
            epoch_losses = []
            epoch_start = time.time()

            progress = tqdm(
                loader,
                desc=f"Epoch {epoch}/{args.epochs}",
                unit="batch",
                leave=False,
            )
            for images, masks in progress:
                images = images.to(device)
                masks = masks.to(device)

                optimizer.zero_grad()
                logits = model(images)
                loss = compute_loss(args.loss, logits, masks)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
                progress.set_postfix(loss=f"{loss.item():.4f}")

            mean_loss = float(np.mean(epoch_losses))
            val_iou = (
                validation_iou(model, val_loader, device)
                if val_loader is not None
                else None
            )
            elapsed = time.time() - epoch_start
            val_text = (
                f", val IoU = {val_iou:.4f}" if val_iou is not None else ""
            )
            print(
                f"Epoch {epoch}/{args.epochs}: mean {args.loss} loss "
                f"= {mean_loss:.4f}{val_text} ({elapsed:.1f}s)"
            )
            writer.writerow(
                [
                    epoch,
                    mean_loss,
                    "" if val_iou is None else val_iou,
                    round(elapsed, 1),
                ]
            )
            log_file.flush()

            # Saved every epoch (not just at the end) so an interrupted
            # run can resume from the last completed epoch instead of
            # losing all progress.
            torch.save(model.state_dict(), args.checkpoint)

    print(f"Saved checkpoint to {args.checkpoint}")

    # --- Qualitative sanity check on (unaugmented) training frames ---
    save_sanity_overlays(
        model,
        InstrumentSegDataset(fit_pairs[:6]),
        device,
        args.overlays_dir,
    )
    print(f"Saved sanity overlays to {args.overlays_dir}")


if __name__ == "__main__":
    main()
