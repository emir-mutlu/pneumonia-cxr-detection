# Pre-registered comparison: RAD-DINO 448 on public data vs the released ConvNeXt

Plan `public_rad_dino`, registered 2026-12-11; analysed 2026-12-11T14:27:49+00:00 at commit b1848d1. Candidate `multi_rad_dino_448` (SHA-256 a6416cbdf2e9, trained with the registered `configs/multi_rad_dino_448.yaml`) against `multi_convnext_tiny` (SHA-256 98681809892a, as registered). Patient-clustered paired bootstrap, 2000 resamples, seed 20261211, percentile 95 % CI.

| Test set | Role | Images (positives) | Candidate AUROC | Comparator AUROC | Difference [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| kermany | training hospital | 624 (390) | 0.995 [0.991, 0.999] | 0.990 [0.982, 0.996] | +0.005 [+0.002, +0.010] | better |
| rsna § | training hospital | 6133 (1548) | 0.899 [0.887, 0.910] | 0.890 [0.878, 0.902] | +0.009 [+0.004, +0.014] | better |
| vindr_pcxr | external | 1397 (170) | 0.808 [0.773, 0.843] | 0.746 [0.703, 0.787] | +0.063 [+0.029, +0.096] | better |
| chexpert § | external | 1615 (616) | 0.802 [0.780, 0.824] | 0.763 [0.739, 0.785] | +0.039 [+0.026, +0.054] | better |

§ The candidate's backbone saw these images, without labels, during its self-supervised pre-training.

**Rule A** (better on at least one test set, worse on none, and better on at least one test set the backbone did not see in pre-training): **passed**. Better: kermany, rsna, vindr_pcxr, chexpert; worse: none; better on unseen test sets: kermany, vindr_pcxr.

Descriptive (no rule): `multi_rad_dino_448` − `multi4_rad_dino_448`. public-only RAD-DINO 448 vs the same recipe on all four hospitals (restricted, local only)

| Test set | a | b | Difference [95 % CI] |
|---|---|---|---|
| kermany | 0.995 | 0.993 | +0.002 [-0.000, +0.005] |
| rsna | 0.899 | 0.898 | +0.000 [-0.002, +0.003] |
| vindr_pcxr | 0.808 | 0.844 | -0.036 [-0.056, -0.015] |
| chexpert | 0.802 | 0.875 | -0.073 [-0.088, -0.058] |
