# Error analysis

Why and where the final U-Net (ResNet34, Dice loss, trained on all 1,800
training frames with the corrected masks) fails on the 1,200 official test
frames (sequences 1-8: frames 225-299; sequences 9-10: all 300 frames).
Inference uses bilinear upsampling at threshold 0.5 with no TTA and no
post-processing (chosen on validation, see [EXPERIMENTS.md](EXPERIMENTS.md)).

Pooled IoU is **0.905** (95% block-bootstrap CI 0.890-0.911) and the median
per frame is 0.931.

Everything here comes from per-frame results computed by
`scripts/evaluation/per_frame_errors.py` and summarized by
`scripts/analysis/error_analysis.py` (see [Reproduce](#reproduce)). Where a
statement is my reading of an image rather than something measured, it says
so.

## Summary

1. **Most frames are good; the shortfall is spread out.** 1,074 of 1,200
   frames (89.5%) score 0.85 or higher. The 42 frames below 0.7 (3.5%)
   account for 16.6% of the total IoU shortfall; the other ~83% comes from
   ordinary frames that are slightly off.
2. **About half of all error pixels are edge slips.** 51% of error pixels
   lie within 5 px of the true boundary. In a typical frame the errors are a
   thin outline around each instrument.
3. **The model under-segments more than it over-segments.** 62% of error
   pixels are missed instrument (false negatives) and 38% are false
   positives.
4. **Gross failures are a few temporal episodes, not random frames.** The
   42 bad frames come from about seven events: a missed white instrument
   shaft (sequence 7), dark or grey non-instrument regions predicted as
   instrument (sequences 2 and 10, and seq 10's shrunken-picture frames),
   unlabelled serrated jaws (sequence 6), and small slivers at the edge.
5. **Biggest single event:** sequence 7, frames 256-283 (21 frames below
   0.7, 1.75% of the test set) cost 9.9% of the total shortfall. Without
   them pooled IoU would be 0.913.
6. **That event depends heavily on the training run.** Across the eight
   ablation models (same data, different loss, augmentation or seed),
   sequence 7 test IoU ranges from 0.753 to 0.838 while sequences 3, 6 and
   8 move by less than 0.01. So the sequence 7 score of any one model is
   partly luck.

![IoU distribution](results/figures/error_analysis/iou_distribution.png)

## 1. Typical frames: edge precision

On an ordinary frame the model is rarely wrong about *what* is an
instrument. It is wrong about exactly where the edge is.

- Across all test frames, 51% of error pixels are within 5 px of the true
  boundary (22% false positive, 29% false negative). Another 15% are
  5-20 px away. The remaining 33% are "gross" errors, more than 20 px from
  the other mask.
- Sequence 4 is the clearest case: mean IoU 0.951, minimum 0.925, and 94%
  of its error pixels are within 5 px of the edge. Sequences 3 and 8 are
  close behind (0.945 and 0.947; 78% and 76% edge-slip share).
- Bilinear upsampling of the probabilities, instead of thresholding at
  320x256 and enlarging each pixel to a 4x4 block, improves 1,196 of 1,200
  frames. It only adds +0.0013 IoU, because it smooths the staircase edge
  rather than moving it.

A plausible reason these frames plateau near 0.95 is label precision. The
ground truth is hand-drawn polygons, and the challenge paper reports one
annotator per image with one expert review. It also reports that blur
during fast motion makes edges ambiguous and that holes in instruments were
never annotated. The best challenge teams also top out around 0.95 on
datasets 3 and 4. I did not measure label noise, so treat this as a likely
explanation, not a finding.

![Error types per sequence](results/figures/error_analysis/error_types.png)

## 2. Failure modes

Per-sequence summary. False-positive share is the share of error pixels
that are false positives. Boundary share and gross share are the error
pixels within 5 px and more than 20 px of the other mask:

| Sequence | Mean IoU | Median IoU | Min IoU | Frames < 0.7 | False-positive share | Boundary share | Gross share |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.877 | 0.878 | 0.798 | 0 | 65% | 71% | 6% |
| 2 | 0.860 | 0.889 | 0.573 | 7 | 60% | 56% | 25% |
| 3 | 0.945 | 0.953 | 0.863 | 0 | 59% | 78% | 2% |
| 4 | 0.951 | 0.952 | 0.925 | 0 | 67% | 94% | 1% |
| 5 | 0.906 | 0.927 | 0.718 | 0 | 43% | 58% | 16% |
| 6 | 0.918 | 0.937 | 0.545 | 2 | 60% | 61% | 25% |
| 7 | 0.787 | 0.895 | 0.298 | 21 | 9% | 15% | 74% |
| 8 | 0.947 | 0.950 | 0.877 | 0 | 36% | 76% | 5% |
| 9 | 0.897 | 0.907 | 0.656 | 2 | 51% | 60% | 21% |
| 10 | 0.923 | 0.939 | 0.498 | 10 | 35% | 63% | 22% |
| All | 0.905 | 0.931 | 0.298 | 42 | 38% | 51% | 33% |

![Worst frames](results/figures/error_analysis/worst_frames.png)

The figure shows the worst frame of the six sequences with the lowest
minimum IoU, plus a typical frame at the bottom (orange = false positive, blue = false
negative).

### A. A large, bright instrument shaft is missed (sequence 7)

The worst frames in the test set are all in sequence 7. Frames 267-283 are
a darker stretch of video, which looks spliced in: frames 266 and 284 show
the same scene and score 0.73 and 0.94. In that stretch a large,
overexposed white instrument shaft close to the camera covers 29-44% of
the view. The model finds the small grasper next to it and only part of
the shaft:

| Frames | Instrument area (ground truth) | Predicted area | IoU |
|---|---:|---:|---:|
| 256-258 | 19-43% | 10-30% | 0.45-0.63 |
| 267-278 | ~29% (near-static) | ~13.5% | 0.44-0.46 |
| 279-283 | 22-44% | 8-25% | 0.30-0.54 |
| 284-299 | ~9% | ~9% | 0.93-0.98 |

Almost all of the error is gross false negatives (sequence 7: 9% of error
pixels are false positives, 74% are gross). I checked the official masks
for this stretch by overlaying them on the frames, and they mark the white
shaft correctly, so this is a model failure, not a labelling one.

The white shaft is unusual for this data. The table below uses the share of
ground-truth instrument pixels that are near-white (brightness > 200,
saturation < 60):

| Near-white share of instrument pixels | Test frames | % of test frames | Mean test IoU | % of training frames |
|---|---:|---:|---:|---:|
| < 0.1 | 930 | 77.5% | 0.913 | 77.3% |
| 0.1-0.2 | 178 | 14.8% | 0.917 | 16.7% |
| 0.2-0.3 | 41 | 3.4% | 0.904 | 4.7% |
| 0.3-0.4 | 28 | 2.3% | 0.848 | 0.7% |
| 0.4-0.5 | 18 | 1.5% | 0.564 | 0.2% |
| >= 0.5 | 5 | 0.4% | 0.534 | 0.5% |

Frames where 40% or more of the instrument is near-white average IoU of
about 0.56, versus about 0.91 below 0.3. Such frames are rare in training:
about 1.4% of sampled training frames reach 0.3 or above (every 4th
training frame was measured). So the failures coincide with an appearance
the model saw little of.

Caveats:
- This is an association, not proof. The pattern is almost entirely
  sequence 7, and other fairly white frames in that sequence are segmented
  well, so size, closeness to the camera and the dark exposure probably
  matter too.
- The miss varies strongly between training runs (sequence 7 IoU
  0.753-0.838 across eight ablation models, see EXPERIMENTS.md).
  Brightness and colour augmentation did not reliably fix it: the two
  augmented seed-0 models score 0.820 and 0.773, and the four augmented
  models overall (0.773-0.820) sit inside the range of the four without
  augmentation (0.753-0.838).

### B. Non-instrument regions predicted as instrument

The model's false positives are mostly whole regions, not outlines. Looking
at the frames, they fall into three groups (my interpretation of the
images):

- **Shrunken-picture frames (sequence 10).** In frames 21-28 and 226 the
  picture is smaller than usual, with a grey and dark margin down the left
  side, which looks like a zoom or display transition. The ground-truth
  instrument area drops accordingly (19% to 12% of the frame between
  frames 20 and 21). The model labels parts of the margin as instrument
  (60,000-107,000 spurious pixels per frame) and, in frame 21, a dark
  object at the bottom right. These 9 frames are 9 of sequence 10's 10
  frames below 0.7.
- **Structures along the bottom edge (sequence 2).** Frames 242-251 (7
  frames below 0.7, worst 0.57): a long strip of tissue and shadow along
  the bottom of the view is predicted as instrument next to the two real
  instruments.
- **Tools that are visible but not labelled (sequence 6).** Frames 292-293
  (IoU 0.54 / 0.62): two long serrated white jaws are predicted, but the
  ground truth marks only the two other instruments. They look like real
  tools, so this may be a labelling or definition choice rather than a
  model mistake. The challenge labels only da Vinci instruments; anything
  else, including the ultrasound probe, is background. I cannot tell from
  the images alone.

Gross errors on the held-out sequences are mostly of this kind: 2 frames
in sequence 9 and 9 in sequence 10 have more than 20,000 gross
false-positive pixels, versus 0 and 1 frames with that many gross missed
pixels.

### C. Tiny or low-contrast slivers of instrument

When only a sliver of instrument is visible, a handful of pixels decides
the score:
- Sequence 10, frame 57: the ground truth covers 0.6% of the frame, a tip
  at the top edge, and the model gets half of it (IoU 0.50).
- Sequence 9, frames 61 and 74 (IoU 0.70 / 0.66) miss pieces of
  instrument entering at the right and bottom edges.

Frames with 2-5% instrument area average IoU 0.851, versus 0.928 for
10-20%. These frames score poorly but contribute little total error.

## 3. Where in the image

![Error heatmaps](results/figures/error_analysis/error_heatmaps.png)

The heatmaps show how often each location is wrong across all 1,200 frames.
They are dominated by a few episodes, not a consistent spatial pattern: the
large blue wedge in the false-negative map is the sequence 7 white shaft.

There is a modest border effect. Instruments enter from the frame edge, so
some instrument pixels are always there, but errors are over-represented
relative to them:

| Distance from image border | % of image area | % of instrument pixels | % of false-positive pixels | % of false-negative pixels |
|---|---:|---:|---:|---:|
| < 32 px | 10.9% | 7.9% | 13.8% | 13.0% |
| < 64 px | 21.2% | 17.6% | 25.0% | 21.4% |
| < 128 px | 40.0% | 36.4% | 41.6% | 36.1% |

The outermost 32 px hold 7.9% of instrument pixels but 13.8% of false
positives and 13.0% of missed pixels.

## 4. Post-processing does not address these failures

The obvious clean-up rules were tested (EXPERIMENTS.md, section 3) and none
helps on the test set:

- **Removing small regions** (below 2,000 px) changes pooled IoU by less
  than 0.001. The spurious regions above are large, not specks.
- **Keeping only regions that touch the image border** (the rule the TUM
  team used) *lowers* IoU by 0.002 (95% CI on sequences 1-8 excludes 0).
  The sequence 2 and 10 false positives touch the border, so the rule
  cannot remove them. What it does remove is often correct. On the
  validation frames, more than 10% of large ground-truth instrument
  regions lie over 270 px from every edge, presumably pieces of an
  instrument separated from its shaft by occlusion or by the jaw opening.
- Neither rule can recover a missed instrument, which is the largest error
  (62% of error pixels are false negatives).

## 5. What this means

- The headline IoU (0.905) is limited about equally by edge precision on
  every frame and by a small number of gross failure events. Removing the
  worst event (sequence 7, frames 256-283) would raise it to 0.913.
- Because errors come in episodes, the 1,200 frames behave like far fewer
  independent samples. A frame-level bootstrap gives a 95% interval of
  ±0.004, but resampling 20-frame blocks gives ±0.011. Single events also
  move per-sequence scores a lot: sequence 7 is 0.787 with the episode and
  0.913 without.
- Sequences 1-8 test frames come from the same videos as the training
  frames (see the README). Gross failures still occur there (sequences 7,
  2 and 6), so they are not just an unseen-video effect.

Ideas that might help, untested here:
- Training data with large, close-up, overexposed instrument shafts, or
  targeted brightness augmentation for that case. Generic colour jitter
  did not reliably fix it.
- Hard-negative training on the sequence 10 picture transitions and on
  dark structures at the frame edge.
- Higher input resolution (640x512) for edges and slivers, since half of
  all error pixels are edge slips.
- Checking the labels on sequence 6 for the unlabelled jaws before treating
  those as model errors.

## Limitations of this analysis

- One final checkpoint. Run-to-run variation is measured on the validation
  ablation models (EXPERIMENTS.md), not on this model.
- Test frames within a sequence are highly correlated, so counts of "bad
  frames" overstate the number of independent failures.
- The 5 px / 20 px error buckets and the near-white definition are my
  choices; other thresholds would shift the percentages slightly.
- Descriptions of what objects are (white shaft, dark structure,
  unlabelled jaws, picture transition) come from looking at the images,
  not from the dataset annotations.

## History

An earlier version of this analysis described the model trained before the
ground-truth fix (GROUND_TRUTH_CHECKS.md). That model counted the
ultrasound probe in sequences 1-2 as instrument and used nearest
upsampling. The failure modes were the same, and the sequence 7 shaft was
already the largest single event. The probe-related false positives in
sequences 1-2 have since disappeared.

## Reproduce

```bash
python3 -m scripts.evaluation.per_frame_errors   # ~4 min on Apple GPU
python3 -m scripts.analysis.error_analysis       # figures + tables
```

Outputs: `results/metrics/per_frame_errors.csv`,
`results/metrics/error_maps.npz`, `results/figures/error_analysis/`,
`results/tables/error_by_sequence.md`,
`results/tables/bright_instrument_vs_iou.md`,
`results/tables/error_near_border.md`.
