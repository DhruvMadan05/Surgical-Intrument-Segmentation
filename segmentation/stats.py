"""Confidence intervals for per-frame scores that are correlated in time.

Neighbouring video frames are nearly identical, so the 1,200 test frames
are far fewer than 1,200 independent samples (ERROR_ANALYSIS.md: the 44
bad frames are about a dozen events). Resampling single frames (the
ordinary bootstrap) would treat them as independent and give intervals
that are too narrow.

The moving-block bootstrap used here resamples contiguous runs of
`block` frames within each sequence, which keeps short-range correlation
inside each resampled block. Each sequence keeps its frame count, so the
resampled statistic is the same frame-weighted ("pooled") mean the
challenge reports.
"""

from typing import Dict, Sequence, Tuple

import numpy as np

# Default block length in frames. Failure episodes in the error analysis
# last up to ~17 frames; 20 covers them while still giving each 75-frame
# sequence several blocks.
DEFAULT_BLOCK = 20


def block_bootstrap_means(
    values_by_sequence: Dict[int, Sequence[float]],
    block: int = DEFAULT_BLOCK,
    num_samples: int = 5000,
    seed: int = 0,
) -> np.ndarray:
    """Bootstrap distribution of the pooled (frame-weighted) mean.

    Args:
        values_by_sequence: Sequence number -> per-frame values in frame
            order (e.g. IoU, or a per-frame difference between methods).
        block: Block length in frames; 1 gives the ordinary (i.i.d.)
            bootstrap. Clipped to each sequence's length.
        num_samples: Number of bootstrap resamples.
        seed: Seed for the random number generator.

    Returns:
        Array of `num_samples` resampled pooled means.
    """
    rng = np.random.default_rng(seed)
    totals = np.zeros(num_samples)
    count = 0
    for values in values_by_sequence.values():
        x = np.asarray(values, dtype=float)
        n = len(x)
        b = max(1, min(block, n))
        num_blocks = int(np.ceil(n / b))
        # Every possible block start; each resample draws num_blocks of
        # them, concatenates the blocks and trims to n frames.
        starts = rng.integers(0, n - b + 1, size=(num_samples, num_blocks))
        idx = (starts[:, :, None] + np.arange(b)).reshape(num_samples, -1)
        totals += x[idx[:, :n]].sum(axis=1)
        count += n
    return totals / count


def confidence_interval(
    values_by_sequence: Dict[int, Sequence[float]],
    level: float = 0.95,
    **kwargs,
) -> Tuple[float, float, float]:
    """Pooled mean and its percentile bootstrap confidence interval.

    Args:
        values_by_sequence: See block_bootstrap_means().
        level: Confidence level, e.g. 0.95.
        **kwargs: Passed to block_bootstrap_means() (block, num_samples,
            seed).

    Returns:
        (pooled mean, lower bound, upper bound).
    """
    all_values = np.concatenate(
        [np.asarray(v, float) for v in values_by_sequence.values()]
    )
    samples = block_bootstrap_means(values_by_sequence, **kwargs)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(all_values.mean()), float(low), float(high)
