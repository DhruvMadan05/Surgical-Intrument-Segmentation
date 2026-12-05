# Archived metrics

Results of the model trained **before** the ground-truth fix (December
2026), when the training masks for sequences 1-2 counted the ultrasound
probe (`Other_labels`) as instrument. Kept for the before/after comparison
in GROUND_TRUTH_CHECKS.md.

- `model_eval_probe_labels.json`: scored against the test masks then on
  disk, where sequences 1-2 also contained the probe.
- `model_eval_probe_labels_vs_official.json`: the same model scored
  against the official masks (probe = background). This is the fair
  "before" number: pooled IoU 0.875.
