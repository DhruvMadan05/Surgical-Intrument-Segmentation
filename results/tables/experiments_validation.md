| Run | Loss | Augmentation | Seed | Val IoU, last epoch | Val IoU, mean of last 5 epochs | Best val IoU | Final train loss | Minutes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0_dice | dice | no | 0 | 0.9177 | 0.9189 (min 0.9157) | 0.9235 (epoch 20) | 0.0392 | 41 |
| E0_dice_seed1 | dice | no | 1 | 0.9212 | 0.9201 (min 0.9188) | 0.9215 (epoch 24) | 0.0398 | 36 |
| E1_dice_aug | dice | yes | 0 | 0.9108 | 0.9022 (min 0.8775) | 0.9145 (epoch 19) | 0.0663 | 41 |
| E2_bcedice | bce_dice | no | 0 | 0.9215 | 0.9043 (min 0.8607) | 0.9222 (epoch 14) | 0.0831 | 34 |
| E3_bcedice_aug | bce_dice | yes | 0 | 0.9182 | 0.9177 (min 0.9155) | 0.9190 (epoch 22) | 0.0886 | 39 |
| E3_bcedice_aug_seed1 | bce_dice | yes | 1 | 0.9183 | 0.9148 (min 0.9125) | 0.9183 (epoch 25) | 0.0881 | 41 |
