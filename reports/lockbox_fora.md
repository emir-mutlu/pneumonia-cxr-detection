# Lock-box test: FORA (children and adults, Istanbul Medipol University hospitals, Turkey)

Pre-registered 2026-12-11 (configs/lockbox/fora.yaml); opened once on 2026-12-11T17:40:02+00:00 at commit 2b76123. Models verified byte-identical to the registered checkpoints.

Test set: 8797 images, 797 pneumonia, 2778 with no finding, 5222 with other findings; one image per patient. Case-control: every pneumonia patient and a random sample of the others, so the test set's own prevalence, PPV and NPV are not the hospital's. The groups are analysed separately. Aggregate results only.

## Children (under 18)

4458 images: 458 pneumonia, 1288 with no finding, 2712 with other findings.

| Model | AUROC [95% CI] | vs no finding only | Sensitivity / specificity at its global threshold | PPV / NPV at the hospital's prevalence | ECE |
|---|---|---|---|---|---|
| released (`multi_convnext_tiny`) | 0.829 [0.810, 0.848] | 0.883 | 0.341 / 0.944 (threshold 0.576) | 0.067 / 0.992 (prevalence 0.0116) | 0.051 |
| raddino_public (`multi_rad_dino_448`) | 0.905 [0.891, 0.920] | 0.939 | 0.629 / 0.939 (threshold 0.313) | 0.108 / 0.995 (prevalence 0.0116) | 0.021 |
| convnext_4site (`multi4_convnext_tiny`) | 0.819 [0.801, 0.836] | 0.879 | 0.686 / 0.777 (threshold 0.300) | 0.035 / 0.995 (prevalence 0.0116) | 0.132 |
| raddino_448 (`multi4_rad_dino_448`) | 0.909 [0.896, 0.922] | 0.946 | 0.751 / 0.895 (threshold 0.438) | 0.078 / 0.997 (prevalence 0.0116) | 0.112 |
| best (`vindr_from_multi4_rad_dino_448`) | 0.908 [0.895, 0.922] | 0.948 | 0.814 / 0.847 (threshold 0.380) | 0.059 / 0.997 (prevalence 0.0116) | 0.124 |

| Comparison (a - b) | Question | Difference [95% CI] | Verdict |
|---|---|---|---|
| primary: raddino_public - released | Is the public-data RAD-DINO 448 better than the released model at a new hospital it never saw? | +0.076 [+0.063, +0.090] | better |
| pediatric_adaptation: best - raddino_448 | Does the adaptation to a children's hospital help children, or hurt adults, at a new hospital? | -0.001 [-0.003, +0.001] | no detectable difference |
| raddino_vs_convnext: raddino_448 - convnext_4site | Does RAD-DINO's advantage over ConvNeXt (same four hospitals) hold without pre-training overlap? | +0.090 [+0.076, +0.104] | better |
| restricted_hospitals: raddino_448 - raddino_public | (Descriptive) Do the two restricted hospitals help RAD-DINO at a new hospital? | +0.004 [-0.002, +0.010] | no detectable difference |
| convnext_4site_vs_released: convnext_4site - released | (Descriptive) Do the two added hospitals help ConvNeXt at a new hospital? | -0.011 [-0.026, +0.004] | no detectable difference |
| best_vs_released: best - released | (Descriptive; PadChest's primary question) Is the best model better than the released model? | +0.079 [+0.065, +0.094] | better |

## Adults (18 or over)

4339 images: 339 pneumonia, 1490 with no finding, 2510 with other findings.

| Model | AUROC [95% CI] | vs no finding only | Sensitivity / specificity at its global threshold | PPV / NPV at the hospital's prevalence | ECE |
|---|---|---|---|---|---|
| released (`multi_convnext_tiny`) | 0.941 [0.927, 0.954] | 0.970 | 0.496 / 0.983 (threshold 0.576) | 0.065 / 0.999 (prevalence 0.0024) | 0.012 |
| raddino_public (`multi_rad_dino_448`) | 0.967 [0.959, 0.975] | 0.990 | 0.717 / 0.973 (threshold 0.313) | 0.058 / 0.999 (prevalence 0.0024) | 0.017 |
| convnext_4site (`multi4_convnext_tiny`) | 0.955 [0.944, 0.965] | 0.980 | 0.749 / 0.953 (threshold 0.300) | 0.036 / 0.999 (prevalence 0.0024) | 0.025 |
| raddino_448 (`multi4_rad_dino_448`) | 0.968 [0.960, 0.976] | 0.991 | 0.755 / 0.970 (threshold 0.438) | 0.057 / 0.999 (prevalence 0.0024) | 0.016 |
| best (`vindr_from_multi4_rad_dino_448`) | 0.969 [0.961, 0.976] | 0.991 | 0.776 / 0.966 (threshold 0.380) | 0.051 / 0.999 (prevalence 0.0024) | 0.018 |

| Comparison (a - b) | Question | Difference [95% CI] | Verdict |
|---|---|---|---|
| primary: raddino_public - released | Is the public-data RAD-DINO 448 better than the released model at a new hospital it never saw? | +0.026 [+0.016, +0.038] | better |
| pediatric_adaptation: best - raddino_448 | Does the adaptation to a children's hospital help children, or hurt adults, at a new hospital? | +0.000 [-0.000, +0.001] | no detectable difference |
| raddino_vs_convnext: raddino_448 - convnext_4site | Does RAD-DINO's advantage over ConvNeXt (same four hospitals) hold without pre-training overlap? | +0.014 [+0.006, +0.021] | better |
| restricted_hospitals: raddino_448 - raddino_public | (Descriptive) Do the two restricted hospitals help RAD-DINO at a new hospital? | +0.001 [-0.002, +0.005] | no detectable difference |
| convnext_4site_vs_released: convnext_4site - released | (Descriptive) Do the two added hospitals help ConvNeXt at a new hospital? | +0.014 [+0.006, +0.023] | better |
| best_vs_released: best - released | (Descriptive; PadChest's primary question) Is the best model better than the released model? | +0.028 [+0.017, +0.040] | better |

## Decisions (rules fixed before opening)

- **F1**: The public-data RAD-DINO 448 is better than the released model for children and adults at a new hospital whose images it never saw, and worse for no age group. Keep it as the demo candidate: the next step is a pre-registered fix for its browser speed. Any claim of better accuracy at new hospitals is limited to children and adults.
- **F4**: The VinDr-PCXR adaptation vs the four-hospital RAD-DINO 448 for children at a new hospital: no detectable difference. Withdraw the recommendation to use the adapted model for children's hospitals: recommend multi4_rad_dino_448 for children as for adults.

## Local calibration with the hospital's own labels (simulated)

The local samples are drawn from the case-control test set, so they hold more pneumonia cases than a random sample of the hospital's X-rays would.

| Group | Model | Local images (pneumonia, median) | Sensitivity before -> after | Specificity before -> after | ECE before -> after |
|---|---|---|---|---|---|
| children | released | 200 (20) | 0.34 -> 0.88 (0.66-0.98) | 0.94 -> 0.60 | 0.051 -> 0.035 |
| children | released | 500 (51) | 0.34 -> 0.91 (0.81-0.97) | 0.94 -> 0.53 | 0.051 -> 0.032 |
| children | raddino_public | 200 (20) | 0.63 -> 0.88 (0.72-0.98) | 0.94 -> 0.77 | 0.021 -> 0.025 |
| children | raddino_public | 500 (51) | 0.63 -> 0.89 (0.78-0.97) | 0.94 -> 0.74 | 0.020 -> 0.020 |
| children | convnext_4site | 200 (20) | 0.69 -> 0.89 (0.68-0.98) | 0.78 -> 0.54 | 0.132 -> 0.024 |
| children | convnext_4site | 500 (51) | 0.69 -> 0.91 (0.80-0.97) | 0.78 -> 0.53 | 0.132 -> 0.020 |
| children | raddino_448 | 200 (20) | 0.75 -> 0.89 (0.70-0.97) | 0.90 -> 0.76 | 0.112 -> 0.021 |
| children | raddino_448 | 500 (51) | 0.75 -> 0.90 (0.78-0.95) | 0.90 -> 0.74 | 0.112 -> 0.015 |
| children | best | 200 (20) | 0.81 -> 0.89 (0.69-0.97) | 0.85 -> 0.76 | 0.124 -> 0.021 |
| children | best | 500 (51) | 0.81 -> 0.90 (0.78-0.96) | 0.85 -> 0.75 | 0.124 -> 0.016 |
| adults | released | 200 (16) | 0.50 -> 0.90 (0.69-0.98) | 0.98 -> 0.86 | 0.012 -> 0.016 |
| adults | released | 500 (40) | 0.50 -> 0.89 (0.79-0.97) | 0.98 -> 0.86 | 0.012 -> 0.014 |
| adults | raddino_public | 200 (16) | 0.72 -> 0.90 (0.64-0.99) | 0.97 -> 0.93 | 0.017 -> 0.019 |
| adults | raddino_public | 500 (40) | 0.72 -> 0.90 (0.76-0.96) | 0.97 -> 0.93 | 0.017 -> 0.016 |
| adults | convnext_4site | 200 (16) | 0.75 -> 0.90 (0.71-0.98) | 0.95 -> 0.89 | 0.025 -> 0.018 |
| adults | convnext_4site | 500 (40) | 0.75 -> 0.90 (0.78-0.97) | 0.95 -> 0.90 | 0.025 -> 0.016 |
| adults | raddino_448 | 200 (16) | 0.76 -> 0.90 (0.67-0.99) | 0.97 -> 0.93 | 0.017 -> 0.017 |
| adults | raddino_448 | 500 (40) | 0.76 -> 0.89 (0.76-0.96) | 0.97 -> 0.93 | 0.017 -> 0.013 |
| adults | best | 200 (16) | 0.78 -> 0.90 (0.66-0.99) | 0.97 -> 0.93 | 0.018 -> 0.017 |
| adults | best | 500 (40) | 0.78 -> 0.89 (0.76-0.96) | 0.97 -> 0.93 | 0.018 -> 0.015 |
