| Variant | Mean IoU | Change vs nearest | Frames better | Frames worse | False alarms on empty frames |
|---|---:|---:|---:|---:|---:|
| nearest | 0.9144 | +0.0000 | 0 | 0 | 0 / 0 |
| bilinear | 0.9156 | +0.0012 | 238 | 2 | 0 / 0 |
| bilinear@0.3 | 0.9142 | -0.0002 | 100 | 140 | 0 / 0 |
| bilinear@0.4 | 0.9159 | +0.0015 | 218 | 22 | 0 / 0 |
| bilinear@0.6 | 0.9153 | +0.0009 | 185 | 55 | 0 / 0 |
| bilinear@0.7 | 0.9127 | -0.0017 | 74 | 166 | 0 / 0 |
| bilinear+min500 | 0.9157 | +0.0012 | 235 | 5 | 0 / 0 |
| bilinear+min2000 | 0.9156 | +0.0011 | 232 | 8 | 0 / 0 |
| bilinear+min5000 | 0.9155 | +0.0011 | 230 | 10 | 0 / 0 |
| bilinear+border | 0.9158 | +0.0013 | 234 | 6 | 0 / 0 |
| bilinear+border+min2000 | 0.9156 | +0.0012 | 231 | 9 | 0 / 0 |
| bilinear+tta | 0.8779 | -0.0366 | 68 | 172 | 0 / 0 |
| bilinear+tta@0.3 | 0.8671 | -0.0473 | 68 | 172 | 0 / 0 |
| bilinear+tta@0.4 | 0.8701 | -0.0443 | 77 | 163 | 0 / 0 |
| bilinear+tta@0.6 | 0.8970 | -0.0174 | 67 | 173 | 0 / 0 |
| bilinear+tta@0.7 | 0.8925 | -0.0219 | 32 | 208 | 0 / 0 |
| bilinear+tta+min500 | 0.8780 | -0.0364 | 70 | 170 | 0 / 0 |
| bilinear+tta+min2000 | 0.8786 | -0.0359 | 74 | 166 | 0 / 0 |
| bilinear+tta+min5000 | 0.8790 | -0.0354 | 74 | 166 | 0 / 0 |
| bilinear+tta+border | 0.8795 | -0.0349 | 72 | 168 | 0 / 0 |
| bilinear+tta+border+min2000 | 0.8798 | -0.0346 | 74 | 166 | 0 / 0 |
