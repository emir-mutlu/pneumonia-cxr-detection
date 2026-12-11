# Model card – pneumonia-cxr (released model in `models/`)

Also published on Hugging Face as [emir-mutlu/pneumonia-cxr-convnext](https://huggingface.co/emir-mutlu/pneumonia-cxr-convnext)
(ONNX with a closed-form Grad-CAM output) and runnable in the browser in the
[live demo](https://huggingface.co/spaces/emir-mutlu/pneumonia-cxr-detection).

| | |
|---|---|
| Model | ConvNeXt-Tiny (`convnext_tiny.fb_in22k_ft_in1k`, ImageNet-22k pre-training), single-logit head |
| Parameters | 27.8 M |
| Training data | Kermany pediatric (4,482 train images) + RSNA adult (20,446 train images), patient-level splits |
| Training | AdamW (lr 1e-4, wd 0.05), warm-up + cosine, bf16, drop-path 0.1, batch 32, 224 px; best epoch 5 of 8 (early stopping on mean per-source validation AUROC) |
| Calibration | temperature scaling, T = 1.061 (fitted on validation) |
| Decision threshold | 0.576 (Youden's J on pooled validation data) |
| Files | `model.onnx` (56.7 MB, opset 18, dynamic batch, calibration included), `model.pt` (PyTorch checkpoint for Grad-CAM), `model_meta.json` |
| Weight storage | float16 on disk, cast to float32 at load; test AUROC identical to the float32 model (0.9900 / 0.8902 vs 0.9899 / 0.8901) |
| Latency | ≈30 ms per image, ONNX Runtime, CPU, batch 1 (laptop) |
| Version | 2.0.0 (2026). Version 1 (2020) was a Keras CNN trained on Kermany only |

## Performance (held-out test sets)

| Test set | Images (patients) | AUROC (95 % CI) | Sensitivity | Specificity | PPV | NPV | ECE |
|---|---:|---|---:|---:|---:|---:|---:|
| Kermany, pediatric | 624 (427) | 0.990 (0.982–0.995) | 0.995 | 0.838 | 0.911 | 0.990 | 0.068 |
| RSNA, adult | 6,133 (2,446) | 0.890 (0.877–0.903) | 0.691 | 0.878 | 0.656 | 0.894 | 0.068 |
| VinDr-PCXR, pediatric, Vietnam (external) | 1,397 (n/a) | 0.746 (0.702–0.789) | 0.071 | 0.993 | 0.571 | 0.885 | 0.083 |
| CheXpert, adult, Stanford (external) | 1,615 (1,615) | 0.763 (0.738–0.784) | 0.404 | 0.893 | 0.699 | 0.708 | 0.095 |
| PadChest, adult, Spain (external, pre-registered, opened once) | 12,976 (12,976) | 0.779 (0.755–0.801) | 0.179 | 0.977 | 0.199 | 0.974 | 0.041 |
| FORA, pediatric, Turkey (external, pre-registered, opened once) * | 4,458 (4,458) | 0.829 (0.810–0.848) | 0.341 | 0.944 | 0.067 | 0.992 | 0.051 |
| FORA, adult, Turkey (external, pre-registered, opened once) * | 4,339 (4,339) | 0.941 (0.927–0.954) | 0.496 | 0.983 | 0.065 | 0.999 | 0.012 |

The last five rows are hospitals the model never saw. In Vietnam it finds only 7 % of pneumonia
cases at the stored threshold, and reaching 80 % sensitivity would need a threshold of 0.012
(specificity 0.50). At Stanford it finds 40 %; that test set is enriched to 38 % pneumonia (2 %
in the full dataset), which changes PPV and NPV but not the other columns. In Spain (3.1 %
pneumonia) it finds 18 %. In Turkey it finds 34 % of children's and 50 % of adults' pneumonia
cases. \* FORA's test set is case-control (every patient whose report named pneumonia and 4,000
others per age group, so 10 % and 8 % pneumonia), so its PPV and NPV are given at the hospital's
own share of pneumonia, 1.2 % of children's and 0.24 % of adults' X-rays; its ECE is measured on
the case-control set. The PadChest and FORA tests were fixed in advance and run once (PadChest:
[pre-registration](docs/preregistration_padchest.md), [result](reports/lockbox_padchest.md);
FORA: [pre-registration](docs/preregistration_fora.md), [result](reports/lockbox_fora.md)).
CIs are patient-clustered bootstrap intervals (1,000 resamples, 2,000 for PadChest and FORA;
image-level for VinDr-PCXR, which has no patient ids).

Two variants add each external hospital's own training data and use a threshold per site. They
are not released, because their weights derive from restricted data (PhysioNet, Stanford); see
the README.

* 3 sites (+ VinDr-PCXR): 0.990 / 0.886 / 0.833 (VinDr-PCXR sensitivity 0.735, specificity
  0.759), and 0.756 on CheXpert, which it did not see either.
* 4 sites (+ VinDr-PCXR and CheXpert): 0.992 / 0.883 / 0.817 / 0.842 (CheXpert sensitivity 0.708,
  specificity 0.830). It gains on Stanford by telling pneumonia apart from edema, effusion and
  consolidation. Subgroup results (sex, age, view, X-ray system) and the
comparison with nine other models are in the [README](README.md) and
[reports/results.md](reports/results.md).

Grad-CAM localisation on the 1,548 RSNA test pneumonia images: the heatmap peak falls inside a
radiologist box in 76.5 % of images (random point: 12.4 %).

## Intended use

* **Intended**: research, teaching and demonstrating a rigorous medical-imaging ML workflow.
* **Not intended**: diagnosis, triage, screening or any clinical decision. The model is not a
  medical device and has not been prospectively validated or reviewed by a regulator.

## Inputs and outputs

* Input: one frontal (PA or AP) chest radiograph, PNG / JPEG / DICOM. It is converted to 8-bit
  grayscale, resized to 256 px and then 224 px, and scaled to [0, 1].
* Output: calibrated probability of pneumonia (Kermany) / lung opacity suggestive of pneumonia
  (RSNA), and a binary decision at the stored threshold.
* Not handled: lateral views, CT, non-chest images. There is no out-of-distribution detector,
  so the model will return a probability for any image.

## Training data

Kermany et al. pediatric chest X-rays (Guangzhou, China; ages 1–5) and RSNA Pneumonia Detection
Challenge 2018 (NIH Clinical Center, USA; adults). Patient-level splits; see
[docs/DATASETS.md](docs/DATASETS.md).

## Ethical considerations and limitations

* **Population shift**: both training sources are from two hospitals, and performance elsewhere
  can be much lower. The Kermany-only models lose about 0.15–0.21 AUROC on RSNA, and adult-only
  models score 0.07–0.11 lower on children than models trained on children. On a third hospital
  (VinDr-PCXR, Vietnamese children, median age 1 year) this model reaches AUROC 0.746, and only
  0.681 for infants under one year. On a fourth (CheXpert, Stanford adults, median age 62) it
  reaches 0.763, and 0.935 against X-rays with no finding: other lung findings such as edema or
  effusion are the hard negatives. On a fifth (PadChest, Spanish adults, median age 63, tested
  once under a pre-registered plan) it reaches 0.779, and 0.887 against X-rays with no finding.
  On a sixth (FORA, Turkish children and adults, median ages 3 and 40, tested once under a
  pre-registered plan) it reaches 0.829 for children and 0.941 for adults, and 0.883 and 0.970
  against X-rays with no finding. There a RAD-DINO 448 trained on the same public data (not
  released) had a higher AUROC for both age groups (+0.076 and +0.026); see section 9 of the
  README.
* **Threshold transfer**: a threshold tuned on one hospital can give very different sensitivity
  / specificity on another (see the external results in `reports/results.md`). Any new site
  needs local validation and its own operating point: `pneumo calibrate` measures the model on a
  site's own labelled X-rays and writes a site profile (Platt recalibration + local threshold)
  that `pneumo predict --site-profile` and the API (`SITE_PROFILE`) apply. The live demo runs the
  same steps in the browser ("Your hospital"), without installing anything or uploading an
  image. A profile records the model it was fitted on and is refused by any other model.
  The local sensitivity / specificity come with Wilson 95 % CIs, and the tool warns when there
  are fewer pneumonia cases than a usable estimate needs (35 for a 0.90 target): at 3 %
  prevalence, 200 consecutive X-rays hold about six. Cases collected separately are corrected
  to the site's prevalence (`--site-prevalence`); X-ray machines can differ, so fit one profile
  per machine.
  Simulated at both unseen hospitals, 500 local X-rays bring sensitivity back to about 90 %, at
  a specificity of about 0.30 (Vietnam) and 0.38 (Stanford). In the PadChest test the same
  simulation gives a median sensitivity of 0.88 at a specificity of 0.41, and in the FORA test
  (local samples drawn from its case-control test set) 0.91 for children and 0.89 for adults, at
  a specificity of 0.53 and 0.86.
  It does not replace a clinical study.
* **Label definitions differ** between sources (clinical pneumonia vs. radiographic lung
  opacity) and contain reader noise.
* **Shortcut risk**: AP / portable acquisitions are more common in sick patients; subgroup
  metrics by view are reported for this reason.
* **Explanations**: Grad-CAM is a coarse, post-hoc saliency map. Its localisation was measured
  against radiologist boxes, but it does not prove the model reasons like a radiologist.

## Reproducibility

`pneumo download all && pneumo prepare all && pneumo train configs/<config>.yaml`, seed 42,
PyTorch 2.11, timm 1.0, single RTX 3060 Laptop GPU. All metrics in `reports/` are generated by
`pneumo evaluate` / `pneumo report` from the saved runs.
