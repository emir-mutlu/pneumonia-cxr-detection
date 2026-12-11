# Lock-box test: PadChest (adults, Hospital San Juan, Alicante, Spain)

Pre-registered 2026-12-10 (configs/lockbox/padchest.yaml); opened once on 2026-12-10T23:48:49+00:00 at commit 1dc4122. Models verified byte-identical to the registered checkpoints.

Test set: 12976 images, 402 pneumonia, 4627 with no finding, 7947 with other findings. Aggregate results only.

## Models

| Model | AUROC [95% CI] | vs no finding only | Sensitivity / specificity at its global threshold | ECE |
|---|---|---|---|---|
| released (`multi_convnext_tiny`) | 0.779 [0.755, 0.801] | 0.887 | 0.179 / 0.977 (threshold 0.576) | 0.041 |
| convnext_4site (`multi4_convnext_tiny`) | 0.794 [0.771, 0.816] | 0.886 | 0.376 / 0.934 (threshold 0.300) | 0.050 |
| raddino_448 (`multi4_rad_dino_448`) | 0.833 [0.811, 0.854] | 0.925 | 0.400 / 0.963 (threshold 0.438) | 0.047 |
| best (`vindr_from_multi4_rad_dino_448`) | 0.830 [0.808, 0.851] | 0.923 | 0.415 / 0.954 (threshold 0.380) | 0.049 |

## Pre-registered comparisons (paired AUROC difference, a - b)

| Comparison | Question | Difference [95% CI] | Verdict |
|---|---|---|---|
| primary: best - released | Is the best model better than the released model at a new hospital? | +0.051 [+0.037, +0.067] | better |
| raddino_vs_convnext: raddino_448 - convnext_4site | Does RAD-DINO's advantage over ConvNeXt hold at a new hospital? | +0.039 [+0.024, +0.055] | better |
| pediatric_adaptation: best - raddino_448 | Does the adaptation to a children's hospital hurt adults? | -0.003 [-0.005, -0.002] | worse |
| raddino_vs_released: raddino_448 - released | (Used only by rule R2) Is RAD-DINO 448 better than the released model? | +0.055 [+0.040, +0.071] | better |
| convnext_4site_vs_released: convnext_4site - released | (Descriptive; neither model saw PadChest in any form) Do the two added hospitals help at a new hospital? | +0.016 [+0.004, +0.026] | better |

## Decisions (rules fixed before opening)

- **R2**: The VinDr-PCXR adaptation makes the model worse on adults at a new hospital. For new adult hospitals recommend multi4_rad_dino_448; use the VinDr-adapted model only for pediatric hospitals.

## Local calibration with the hospital's own labels (simulated)

| Model | Local images | Sensitivity before -> after | Specificity before -> after | ECE before -> after |
|---|---|---|---|---|
| released | 200 | 0.18 -> 0.88 (0.44-0.99) | 0.98 -> 0.40 | 0.041 -> 0.012 |
| released | 500 | 0.18 -> 0.88 (0.66-0.98) | 0.98 -> 0.41 | 0.041 -> 0.009 |
| convnext_4site | 200 | 0.38 -> 0.89 (0.37-0.99) | 0.93 -> 0.45 | 0.050 -> 0.011 |
| convnext_4site | 500 | 0.38 -> 0.89 (0.65-0.99) | 0.93 -> 0.45 | 0.050 -> 0.008 |
| raddino_448 | 200 | 0.40 -> 0.90 (0.48-1.00) | 0.96 -> 0.47 | 0.047 -> 0.012 |
| raddino_448 | 500 | 0.40 -> 0.88 (0.67-0.99) | 0.96 -> 0.54 | 0.047 -> 0.008 |
| best | 200 | 0.41 -> 0.90 (0.47-1.00) | 0.95 -> 0.46 | 0.049 -> 0.011 |
| best | 500 | 0.41 -> 0.88 (0.68-0.99) | 0.95 -> 0.52 | 0.049 -> 0.008 |
