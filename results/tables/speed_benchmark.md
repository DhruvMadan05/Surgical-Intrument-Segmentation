| Method | Scope | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) | Rate (Hz) |
|---|---|---:|---:|---:|---:|---:|
| Otsu baseline (CPU) | end to end | 99.0 | 1.5 | 99.1 | 101.3 | 10.1 |
| U-Net (CPU) | end to end | 92.1 | 2.6 | 91.5 | 97.2 | 10.9 |
| U-Net (Apple GPU) | end to end | 44.1 | 2.4 | 44.2 | 47.5 | 22.7 |
| U-Net forward only (CPU) | forward pass only | 72.3 | 2.9 | 71.3 | 79.5 | 13.8 |
| U-Net forward only (Apple GPU) | forward pass only | 19.5 | 0.1 | 19.5 | 19.8 | 51.2 |
