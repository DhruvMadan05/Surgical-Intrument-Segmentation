| Variant | Mean IoU | Change vs nearest | Frames better | Frames worse | False alarms on empty frames |
|---|---:|---:|---:|---:|---:|
| nearest | 0.9186 | +0.0000 | 0 | 0 | 0 / 0 |
| bilinear | 0.9205 | +0.0019 | 240 | 0 | 0 / 0 |
| bilinear@0.3 | 0.9178 | -0.0009 | 94 | 146 | 0 / 0 |
| bilinear@0.4 | 0.9200 | +0.0013 | 164 | 76 | 0 / 0 |
| bilinear@0.6 | 0.9200 | +0.0014 | 183 | 57 | 0 / 0 |
| bilinear@0.7 | 0.9173 | -0.0014 | 107 | 133 | 0 / 0 |
| bilinear+min500 | 0.9206 | +0.0020 | 240 | 0 | 0 / 0 |
| bilinear+min2000 | 0.9207 | +0.0020 | 236 | 4 | 0 / 0 |
| bilinear+min5000 | 0.9208 | +0.0021 | 236 | 4 | 0 / 0 |
| bilinear+border | 0.9209 | +0.0023 | 238 | 2 | 0 / 0 |
| bilinear+border+min2000 | 0.9209 | +0.0022 | 236 | 4 | 0 / 0 |
| bilinear+tta | 0.9140 | -0.0047 | 93 | 147 | 0 / 0 |
| bilinear+tta@0.3 | 0.8834 | -0.0352 | 53 | 187 | 0 / 0 |
| bilinear+tta@0.4 | 0.8885 | -0.0301 | 87 | 153 | 0 / 0 |
| bilinear+tta@0.6 | 0.9080 | -0.0107 | 82 | 158 | 0 / 0 |
| bilinear+tta@0.7 | 0.9018 | -0.0168 | 41 | 199 | 0 / 0 |
| bilinear+tta+min500 | 0.9141 | -0.0046 | 93 | 147 | 0 / 0 |
| bilinear+tta+min2000 | 0.9145 | -0.0042 | 96 | 144 | 0 / 0 |
| bilinear+tta+min5000 | 0.9145 | -0.0042 | 97 | 143 | 0 / 0 |
| bilinear+tta+border | 0.9148 | -0.0038 | 96 | 144 | 0 / 0 |
| bilinear+tta+border+min2000 | 0.9148 | -0.0038 | 96 | 144 | 0 / 0 |
