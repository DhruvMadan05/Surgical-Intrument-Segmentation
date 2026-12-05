# Experiments

Follow-up experiments on the U-Net after the ground-truth fix
([GROUND_TRUTH_CHECKS.md](GROUND_TRUTH_CHECKS.md)). Each one targets a
weakness found in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md): a missed
unusual-looking instrument, whole-region false positives, and blocky edges.
Settings were chosen on a validation split, never on the test set. Test
numbers for the alternatives are reported for completeness only.

## Summary

| Question | Answer (validation) | Adopted? |
|---|---|---|
| BCE + Dice instead of Dice loss? | No consistent gain; least stable curve | No |
| Flip / affine / colour augmentation? | No gain on validation; slower, noisier convergence | No (see 2.3) |
| Bilinear instead of nearest upsampling? | +0.0011 to +0.0019 on all 8 models, better on most frames | **Yes** |
| Flip test-time augmentation? | Helps the augmented models (+0.003 to +0.005), hurts the others (−0.006 to −0.038) | No |
| Different threshold (0.3-0.7)? | 0.5 is within 0.0005 of the best | No (keep 0.5) |
| Small-region removal / border rule? | Within ±0.001 | No |

Final model: the existing checkpoint (Dice loss, no augmentation, trained
on all 1,800 frames) with bilinear upsampling. Pooled test IoU is **0.905**
(95% CI 0.890-0.911) and held-out sequences 9-10 score **0.910** (0.899-0.918).

The most useful lesson is about noise. Across three seeds of the same
recipe, pooled test IoU moved by up to 0.008 and sequence 7 by up to 0.07,
which is as large as any effect tested here. A third seed of the two main
recipes also erased most of the one promising lead (augmentation + flip
TTA, sections 2.3 and 3.1).

## 1. Protocol

- **Data.** Training frames are frames 0-224 of sequences 1-8 with the
  corrected masks (probe = background). For the experiments, the last 30 of
  these per sequence (frames 195-224, 240 frames in total) are held out as
  a **validation split** (`--val-frames 30`), and the model trains on the
  remaining 1,560 frames. Validation frames come right after the frames
  trained on, the same way the test frames (225-299) follow the training
  portion.
- **Fixed recipe.** U-Net with an ImageNet ResNet34 encoder, 320x256
  input, Adam at lr 1e-4, batch 8, 25 epochs. Only the setting under test
  changes.
- **Settings tested.**
  - Loss: soft Dice (current), or Dice + binary cross-entropy (`--loss
    bce_dice`).
  - Augmentation (`--augment`, `segmentation/augment.py`): horizontal flip;
    rotation up to 15°, shift up to 5% and scale 0.85-1.15, applied jointly
    to image and mask; and brightness/contrast/saturation jitter of 0.3 plus
    hue jitter of 0.03 on the image only. The jitter targets the sequence 7
    failure on an overexposed white instrument.
- **Selection rule, stated before the runs.** Validation IoU after the
  last epoch. The epoch count is fixed, so there is no early stopping on
  validation.
- **Tie rule, added after the first four runs.** The curves turned out to
  move by up to 0.06 between epochs, so before deciding I trained a second
  seed of the baseline recipe (E0) to measure run-to-run noise. Differences
  no larger than that seed-to-seed spread (0.004 on validation) count as
  ties, and a tie goes to the simpler, cheaper setting. The rule was added
  after seeing the four curves but before the final decision and before
  any test numbers were examined.
- **Third seed, added after the decision.** Seed 2 of E0 and E3 was trained
  afterwards, only to check the leading alternative. It does not change
  the final model. It widens the measured E0 seed spread to 0.005 on
  validation, so the 0.004 tie threshold was, if anything, generous to the
  alternatives.
- **Uncertainty.** Test numbers come with 95% block-bootstrap confidence
  intervals (`segmentation/stats.py`, blocks of 20 frames within each
  sequence). These cover frame sampling only, not training randomness,
  which is why the seed repeats matter.

## 2. Training recipe

### 2.1 Results

![Validation IoU per epoch](results/figures/experiments_validation.png)

| Run | Loss | Augmentation | Seed | Val IoU, last epoch | Mean of last 5 epochs (min) | Best epoch | Minutes |
|---|---|---|---:|---:|---:|---:|---:|
| E0 | Dice | no | 0 | 0.9177 | 0.9189 (0.9157) | 0.9235 (20) | 41 |
| E0 | Dice | no | 1 | 0.9212 | 0.9201 (0.9188) | 0.9215 (24) | 36 |
| E1 | Dice | yes | 0 | 0.9108 | 0.9022 (0.8775) | 0.9145 (19) | 41 |
| E2 | BCE + Dice | no | 0 | 0.9215 | 0.9043 (0.8607) | 0.9222 (14) | 34 |
| E3 | BCE + Dice | yes | 0 | 0.9182 | 0.9177 (0.9155) | 0.9190 (22) | 39 |
| E3 | BCE + Dice | yes | 1 | 0.9183 | 0.9148 (0.9125) | 0.9183 (25) | 41 |
| E0 | Dice | no | 2 | 0.9231 | 0.9236 (0.9219) | 0.9246 (23) | 34 |
| E3 | BCE + Dice | yes | 2 | 0.9144 | 0.9074 (0.9023) | 0.9158 (18) | 38 |

Averaged over seeds:

| Setting | Seeds | Val IoU, last epoch, mean | Range | Mean of last 5 epochs |
|---|---:|---:|---:|---:|
| Dice, no augmentation (E0) | 3 | 0.9207 | 0.9177-0.9231 | 0.9208 |
| Dice + augmentation (E1) | 1 | 0.9108 | | 0.9022 |
| BCE + Dice, no augmentation (E2) | 1 | 0.9215 | | 0.9043 |
| BCE + Dice + augmentation (E3) | 3 | 0.9170 | 0.9144-0.9183 | 0.9133 |

Validation IoU is computed by `train_model.py` at network resolution
(320x256) after every epoch. Full tables:
[`results/tables/experiments_validation.md`](results/tables/experiments_validation.md)
and [`results/tables/experiments_by_setting.md`](results/tables/experiments_by_setting.md).

### 2.2 Reading

- **Seed noise is as large as the effects.** The three E0 seeds end up to
  0.0054 apart on validation, and all eight last-epoch values span only
  0.012. Under the selection rule, E2 (0.9215) and the E0 seeds (0.9177-0.9231)
  are tied.
- **BCE + Dice is the least stable.** E2 drops to 0.861 at epoch 24 and
  recovers to 0.922 at epoch 25, so its last-epoch score is partly luck of
  timing. Its last-5 mean (0.904) is the second lowest.
- **Augmentation slows and roughens convergence with Dice loss** (E1: last-5
  mean 0.902, lowest). With BCE + Dice (E3) the curves are smoother and
  end at 0.914-0.918 over three seeds, a little below the baseline's
  0.918-0.923.
- **Decision: keep the Dice, no-augmentation recipe.** No setting beats it
  by more than the seed spread. Its run trained on all 1,800 frames
  (`checkpoints/unet_resnet34.pt`, from the ground-truth fix) is the final
  model, so no retraining was needed.

### 2.3 What the test set says (reported, not used for selection)

The validation-split models evaluated once on the 1,200 test frames, with
the original nearest upsampling. They trained on 1,560 frames, so they sit
slightly below the final model, which trained on 1,800:

| Run | Seed | IoU, all 10 | IoU, held-out 9-10 | IoU, sequences 1-8 | IoU, sequence 7 |
|---|---:|---:|---:|---:|---:|
| E0 Dice | 0 | 0.893 | 0.903 | 0.883 | 0.753 |
| E0 Dice | 1 | 0.899 | 0.904 | 0.894 | 0.827 |
| E1 Dice + aug | 0 | 0.899 | 0.912 | 0.885 | 0.820 |
| E2 BCE + Dice | 0 | 0.894 | 0.895 | 0.893 | 0.838 |
| E3 BCE + Dice + aug | 0 | 0.898 | 0.909 | 0.887 | 0.773 |
| E3 BCE + Dice + aug | 1 | 0.901 | 0.915 | 0.886 | 0.781 |
| E0 Dice | 2 | 0.890 | 0.899 | 0.882 | 0.785 |
| E3 BCE + Dice + aug | 2 | 0.893 | 0.902 | 0.884 | 0.802 |

Source: [`results/tables/experiments_test.md`](results/tables/experiments_test.md).

- All eight land within 0.011 of each other on all 10 sequences. Three seeds
  of the same recipe differ by up to 0.008.
- **Sequence 7 swings by 0.085 between runs** (0.753-0.838), with no
  pattern by setting. Whether the model catches the white instrument shaft
  is largely down to the run. The colour jitter did not reliably fix it.
- **Held-out sequences 9-10 favour augmentation slightly, but less than
  two seeds suggested.** With seeds 0 and 1, the three augmented models
  (0.909-0.915) all beat the three without augmentation (0.895-0.904). The
  third seed breaks that clean split: E3 seed 2 scores 0.902, below E0
  seeds 0 and 1. Matched seed for seed, E3 still beats E0 on 9-10 every
  time (+0.006, +0.012, +0.004; mean +0.007), which is what augmentation
  should do on unseen videos. But three wins out of three would happen by
  chance one time in eight, and the gap is the size of the seed spread.
  Validation cannot show this effect, because validation frames come from
  the training videos. A validation split built from whole held-out
  sequences is the right tool to settle it (see section 5).

Files: `results/metrics/experiments/test_*.json`.

## 3. Inference settings

The network always runs at 320x256. What happens after that is a choice
that needs no retraining. `scripts/evaluation/compare_inference_variants.py`
scores all options from one forward pass per frame (two with TTA), so the
comparison is exactly paired.

- **Upsampling.** "nearest" thresholds at 320x256 and enlarges each pixel
  to a 4x4 block (the original behaviour). "bilinear" interpolates the
  probabilities to 1280x1024 and then thresholds.
- **Flip TTA.** Average the probabilities for the frame and its horizontal
  mirror.
- **Threshold** 0.3-0.7.
- **Post-processing** (`segmentation/postprocess.py`). Remove connected
  regions below 500 / 2,000 / 5,000 px, or keep only regions within 32 px of
  the image border (the rule the TUM team used in the challenge).

### 3.1 Validation (all eight validation-split models)

Mean IoU on the 240 validation frames:

| Variant | E0 s0 | E0 s1 | E0 s2 | E1 | E2 | E3 s0 | E3 s1 | E3 s2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest (old default) | 0.9144 | 0.9184 | 0.9200 | 0.9086 | 0.9186 | 0.9160 | 0.9161 | 0.9115 |
| **bilinear** | **0.9156** | **0.9196** | **0.9212** | **0.9097** | **0.9205** | **0.9177** | **0.9176** | **0.9133** |
| bilinear, threshold 0.4 | 0.9159 | 0.9198 | 0.9212 | 0.9096 | 0.9200 | 0.9173 | 0.9163 | 0.9128 |
| bilinear, threshold 0.6 | 0.9153 | 0.9194 | 0.9212 | 0.9096 | 0.9200 | 0.9166 | 0.9175 | 0.9123 |
| bilinear + remove < 2,000 px | 0.9156 | 0.9198 | 0.9215 | 0.9096 | 0.9207 | 0.9180 | 0.9179 | 0.9135 |
| bilinear + border rule | 0.9158 | 0.9198 | 0.9214 | 0.9095 | 0.9209 | 0.9182 | 0.9185 | 0.9134 |
| bilinear + flip TTA | 0.8779 | 0.8833 | 0.8881 | 0.9127 | 0.9140 | 0.9211 | 0.9220 | 0.9179 |

Per-model tables: `results/tables/inference_variants_val_*.md`.

- **Bilinear** is better on every model and on 218-240 of the 240 frames,
  so it is the new default (`segmentation/model.py`). It adds no measurable
  latency (README, Speed).
- **Flip TTA** depends on the model. Averaging with the mirrored
  prediction adds +0.003 to +0.005 for the models trained with flips (E1,
  E3), and costs between 0.006 and 0.038 for the models trained without
  them. The loss is almost entirely in sequences 1 and 2 (E0: −0.15 and
  −0.19 IoU), the two sequences with the ultrasound probe, which counts as
  background. My guess is that a mirrored probe looks like an instrument to
  a model that never saw mirrored frames, but I have not verified this.
  With the final model (trained without flips), TTA stays off.
- **E3 with TTA versus E0 with bilinear: a tie.** With two seeds, E3 + TTA
  (0.9211, 0.9220) beat both E0 runs (0.9156, 0.9196) by +0.004 on average,
  which equalled the seed spread and so did not replace the simpler recipe.
  The third seed shrinks the gap. E0 seed 2 scores 0.9212 and E3 seed 2 +
  TTA scores 0.9179, so the means over three seeds are 0.9188 (E0) and
  0.9203 (E3 + TTA), a difference of +0.0015, well inside the seed spread.
  The augmented recipe also needs two forward passes per frame for that
  result. It remains worth testing on a split of whole held-out sequences
  (2.3), but on this validation split there is no case for it.
- **Thresholds and post-processing** change validation IoU by at most
  ±0.001, so none is adopted. Neither the validation nor the test split
  contains a frame without instruments, so the false alarms on empty frames
  noted in GROUND_TRUTH_CHECKS.md (all in training frames of sequence 7)
  cannot be measured here.

A bug found on the way: the cropped camera view keeps a dark frame about
10 px wide that the network never labels. With a 1 px band, the border rule
removed every prediction (IoU 0.0), so the band is now 32 px.

### 3.2 Test confirmation (final model)

Paired differences against the old nearest upsampling, with 95%
block-bootstrap CIs:

| Difference | All 10 [95% CI] | Held-out 9-10 [95% CI] | Sequences 1-8 [95% CI] |
|---|---:|---:|---:|
| bilinear − nearest | +0.001 [+0.001, +0.001] | +0.001 [+0.001, +0.001] | +0.001 [+0.001, +0.001] |
| bilinear + TTA − nearest | +0.000 [−0.002, +0.006] | +0.002 [−0.002, +0.006] | −0.001 [−0.005, +0.008] |
| bilinear + remove < 2,000 px − nearest | +0.001 [+0.001, +0.001] | +0.001 [+0.001, +0.002] | +0.001 [+0.001, +0.002] |
| bilinear + border rule − nearest | −0.002 [−0.007, +0.000] | −0.002 [−0.009, +0.003] | −0.003 [−0.008, −0.001] |

Source: [`results/tables/paired_differences.md`](results/tables/paired_differences.md),
full grid in [`results/tables/inference_variants_test.md`](results/tables/inference_variants_test.md).

- Bilinear upsampling is a small but certain gain (better on 1,196 of
  1,200 frames).
- Small-region removal adds nothing beyond bilinear. The border rule hurts,
  significantly so on sequences 1-8: the large false positives touch the
  border anyway, and the rule removes correct, separated pieces of
  instrument (ERROR_ANALYSIS.md, section 4).
- TTA again hurts sequences 1-2 (−0.013, −0.022) but helps sequence 7
  (+0.037) on the final model, netting to about zero.
- A lower threshold (0.3-0.4) would have scored +0.001 higher on test. That
  is exactly the kind of choice that must not be made on the test set; on
  validation it was a wash, so the threshold stays at 0.5.

## 4. Final numbers

| | IoU, all 10 [95% CI] | IoU, held-out 9-10 [95% CI] | IoU, sequences 1-8 [95% CI] |
|---|---:|---:|---:|
| Otsu baseline | 0.318 [0.305, 0.332] | 0.313 [0.290, 0.332] | 0.322 [0.311, 0.344] |
| **U-Net (final)** | **0.905** [0.890, 0.911] | **0.910** [0.899, 0.918] | **0.899** [0.873, 0.911] |
| U-Net − baseline | +0.587 [+0.565, +0.598] | +0.597 [+0.579, +0.618] | +0.577 [+0.536, +0.591] |

Source: [`results/tables/confidence_intervals.md`](results/tables/confidence_intervals.md).

The intervals are asymmetric and wider than a frame-level (i.i.d.) bootstrap
would give (±0.011 vs ±0.004 on all 10), because neighbouring frames are
nearly identical and failures come in episodes. The best challenge team
scored 0.888 on all 10 (MIT) and 0.893 on 9-10 (TUM). Both lie below the
U-Net's interval. The all-10 comparison is still not like-for-like (README,
Results at a glance).

## 5. Limitations and next steps

- **Few seeds, and only for two settings.** E0 and E3 have three seeds
  each, E1 and E2 one. The third seed already reversed one apparent
  pattern (2.3), and an effect of +0.005 would need about five seeds per
  setting to separate from the noise measured here.
- **The validation split cannot measure generalization to new videos.**
  It comes from the same eight videos as the training frames. A
  leave-one-sequence-out split (train on 7 of sequences 1-8, validate on
  the 8th) would test what held-out sequences 9-10 test. It would also
  allow a fair comparison with the challenge teams on sequences 1-8, who
  were not allowed to train on the test video.
- **No frames without instruments in validation or test**, so the
  false-alarm problem on empty frames is only visible on training frames.
- **Not tried:** higher input resolution (640x512), which may help edges
  (half of all error pixels are edge slips), and a learning-rate schedule.
  A schedule would likely remove the epoch-to-epoch swings that make
  last-epoch selection noisy.

## Reproduce

```bash
# Validation ablation (about 35-40 min each on an Apple M2)
for spec in "E0_dice:" "E1_dice_aug:--augment" "E2_bcedice:--loss bce_dice" \
            "E3_bcedice_aug:--loss bce_dice --augment"; do
  name=${spec%%:*}; flags=${spec#*:}
  python3 -m scripts.training.train_model --val-frames 30 $flags \
      --checkpoint checkpoints/experiments/$name.pt \
      --log results/logs/experiments/$name.csv
done
# Seed repeats
python3 -m scripts.training.train_model --val-frames 30 --seed 1 \
    --checkpoint checkpoints/experiments/E0_dice_seed1.pt \
    --log results/logs/experiments/E0_dice_seed1.csv
python3 -m scripts.training.train_model --val-frames 30 --seed 1 \
    --loss bce_dice --augment \
    --checkpoint checkpoints/experiments/E3_bcedice_aug_seed1.pt \
    --log results/logs/experiments/E3_bcedice_aug_seed1.csv
# ... and the same two commands with --seed 2 and the suffix _seed2
# train_model.py writes each run's settings next to its checkpoint;
# copy them next to the logs (checkpoints are not committed).
cp checkpoints/experiments/E*.json results/logs/experiments/
python3 -m scripts.analysis.summarize_experiments

# Inference settings on the validation frames, for each run
for name in E0_dice E0_dice_seed1 E0_dice_seed2 E1_dice_aug E2_bcedice \
            E3_bcedice_aug E3_bcedice_aug_seed1 E3_bcedice_aug_seed2; do
  python3 -m scripts.evaluation.compare_inference_variants --split val \
      --checkpoint checkpoints/experiments/$name.pt --name val_$name
  # Test scores of the ablation models (reported only)
  python3 -m scripts.evaluation.evaluate_model --upsample nearest \
      --checkpoint checkpoints/experiments/$name.pt \
      --out results/metrics/experiments/test_$name.json \
      --overlays-dir /tmp/overlays_$name
done

# Final model on the test set
python3 -m scripts.evaluation.compare_inference_variants --split test
python3 -m scripts.analysis.confidence_intervals
```
