| Variant | Mean IoU | Change vs nearest | Frames better | Frames worse | False alarms on empty frames |
|---|---:|---:|---:|---:|---:|
| nearest | 0.9184 | +0.0000 | 0 | 0 | 0 / 0 |
| bilinear | 0.9196 | +0.0012 | 237 | 3 | 0 / 0 |
| bilinear@0.3 | 0.9181 | -0.0003 | 103 | 137 | 0 / 0 |
| bilinear@0.4 | 0.9198 | +0.0013 | 212 | 28 | 0 / 0 |
| bilinear@0.6 | 0.9194 | +0.0010 | 195 | 45 | 0 / 0 |
| bilinear@0.7 | 0.9169 | -0.0016 | 72 | 168 | 0 / 0 |
| bilinear+min500 | 0.9196 | +0.0012 | 233 | 7 | 0 / 0 |
| bilinear+min2000 | 0.9198 | +0.0013 | 228 | 12 | 0 / 0 |
| bilinear+min5000 | 0.9196 | +0.0011 | 227 | 13 | 0 / 0 |
| bilinear+border | 0.9198 | +0.0014 | 232 | 8 | 0 / 0 |
| bilinear+border+min2000 | 0.9198 | +0.0014 | 227 | 13 | 0 / 0 |
| bilinear+tta | 0.8833 | -0.0352 | 56 | 184 | 0 / 0 |
| bilinear+tta@0.3 | 0.8728 | -0.0457 | 58 | 182 | 0 / 0 |
| bilinear+tta@0.4 | 0.8755 | -0.0430 | 65 | 175 | 0 / 0 |
| bilinear+tta@0.6 | 0.9034 | -0.0151 | 56 | 184 | 0 / 0 |
| bilinear+tta@0.7 | 0.8990 | -0.0195 | 34 | 206 | 0 / 0 |
| bilinear+tta+min500 | 0.8834 | -0.0350 | 57 | 183 | 0 / 0 |
| bilinear+tta+min2000 | 0.8836 | -0.0348 | 57 | 183 | 0 / 0 |
| bilinear+tta+min5000 | 0.8836 | -0.0348 | 58 | 182 | 0 / 0 |
| bilinear+tta+border | 0.8849 | -0.0335 | 60 | 180 | 0 / 0 |
| bilinear+tta+border+min2000 | 0.8849 | -0.0335 | 58 | 182 | 0 / 0 |
