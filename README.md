# Pneumonia Detection from Chest X-Rays

**Leakage-free, externally validated and explainable deep learning for chest radiographs, from data to a deployable API.**

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-FFD21E)](https://huggingface.co/spaces/emir-mutlu/pneumonia-cxr-detection)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-ONNX-FFD21E)](https://huggingface.co/emir-mutlu/pneumonia-cxr-convnext)
[![CI](https://github.com/emir-mutlu/pneumonia-cxr-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/emir-mutlu/pneumonia-cxr-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-served-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

Trained on public X-rays from two hospitals (children in Guangzhou, adults at the NIH) and
**tested at four hospitals it never saw**: in Vietnam, at Stanford, in Spain and in Turkey. The
last two were **pre-registered tests, opened once**: models frozen, and questions and decision
rules committed before any of their images were downloaded. AUROC on each test set (1.0 = perfect
ranking, 0.5 = chance):

| Test set | Released demo model (ConvNeXt-T, public data) | RAD-DINO 448, public data (demo candidate) | RAD-DINO 448, four hospitals (not published) |
|---|---:|---:|---:|
| Guangzhou children | 0.990 | 0.995 | 0.993 |
| NIH adults | 0.890 | 0.899 | 0.898 |
| Vietnam children | 0.746 † | 0.808 † | 0.844 |
| Stanford adults | 0.763 † | 0.802 † | 0.875 |
| Spain adults, pre-registered | 0.779 † | not tested | 0.833 † |
| Turkey children, pre-registered | 0.829 † | 0.905 † | 0.909 † |
| Turkey adults, pre-registered | 0.941 † | 0.967 † | 0.968 † |

† A hospital the model never saw in training; the other values are held-out test X-rays from a
hospital it trained on. The public-data RAD-DINO was trained after the Spanish test had been
opened. RAD-DINO's label-free pre-training saw the NIH, Stanford and Spanish images but never their
labels; no model had seen the Turkish images in any form. 95 % CIs and details: [Results](#results).

* **A stronger public model, confirmed at a new hospital.** RAD-DINO 448, a chest X-ray foundation
  model fine-tuned here on the same public data as the released model, beats it on all six test
  sets it was scored on. The pre-registered Turkish test confirmed it on images no model had seen
  in any form:
  +0.076 AUROC for children (95 % CI +0.063 to +0.090) and +0.026 for adults (+0.016 to +0.038).
  It is the demo candidate; the demo keeps the released model until RAD-DINO runs fast enough in
  the browser (today 7 s per X-ray, against 0.4 s).
* **Local models trained on more hospitals are stronger at those hospitals (weights not
  published).** Models trained on children alone do poorly on adults (AUROC 0.77–0.84); training
  on both fixed that without losing children. Adding a hospital's own training data lifts that
  hospital again: Vietnam 0.746 → 0.833 (sensitivity 7 % → 74 %) and Stanford 0.763 → 0.842
  (40 % → 71 %) with ConvNeXt, 0.844 and 0.875 with RAD-DINO 448. The strongest local model,
  RAD-DINO 448 on four hospitals, also reached 0.833 in Spain (released model: 0.779) and
  0.909 / 0.968 in Turkey, two hospitals it never saw. Its weights stay unpublished, because the
  terms of the restricted data (PhysioNet, Stanford) do not clearly allow sharing models trained
  on them. Little is lost at a new hospital: in Turkey the public-data RAD-DINO came within 0.004
  AUROC of it (95 % CIs include zero).
* **A weakness found, measured and fixed: the threshold does not travel.** At every new hospital
  the released model still ranks cases well above chance (AUROC 0.75–0.94), but its one threshold,
  chosen on the training hospitals, catches only 7–50 % of pneumonia cases there. **Local
  recalibration** fixes this without retraining: `pneumo calibrate`, and the same steps in the
  live demo's "Your hospital" panel, set a hospital's own operating point from its labelled
  X-rays. Simulated with 500 local X-rays, the released model's median sensitivity returns to
  0.88–0.91 at all four unseen hospitals, at a specificity of 0.30–0.86. The panel runs on the
  device, never uploads an image, and warns when there are too few pneumonia cases (about 35 are
  needed for ±10 points).
* **Explainability measured, not just shown**: Grad-CAM peaks land inside radiologist boxes in
  **77 %** of cases (random point: 12 %). The 2020-style CNN reaches 90 % accuracy but scores
  **8 %**, worse than random. It was right for the wrong reasons.
* **Leakage found and fixed**: RSNA's 29,684 "patients" are really images of only **12,233
  patients**; splits use the true NIH patient id, and every 95 % CI comes from a
  patient-clustered bootstrap.
* **Runs in the browser, privately**: Grad-CAM is derived in closed form and compiled into the
  ONNX graph, so the [live demo](https://huggingface.co/spaces/emir-mutlu/pneumonia-cxr-detection)
  computes the probability and the heatmap with ONNX Runtime Web on the visitor's device. No
  X-ray is ever uploaded.
* **Deployable**: 57 MB ONNX model (fp16-stored weights, fp32 compute, identical AUROC),
  ~30 ms per image on CPU, torch-free FastAPI + Docker service, and a clinical-style web viewer
  (English / Turkish).
* **What did not help is reported too**: hospital-balanced sampling with strong augmentation
  (mean +0.002 AUROC at unseen hospitals), two-model ensembles (+0.008), about 10,000 extra
  look-alike negatives (Stanford −0.016) and an adaptation to Vietnamese children (no gain for
  children in Turkey). The remaining errors are explained: at Stanford the released model
  separates pneumonia from X-rays with no finding at AUROC 0.935, so most of its mistakes are
  look-alike findings (edema, effusion, consolidation), and in Vietnam X-rays from the hospital's
  minority imaging systems drop it to chance (0.48, against 0.75 on the main system).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/demo_dark.png">
  <img alt="Clinical web demo: X-ray viewer with Grad-CAM overlay and a structured AI findings panel" src="reports/figures/demo.png">
</picture>

> **Not a medical device.** Research and portfolio project; not validated for clinical use.

## Web demo

**[Open the live demo](https://huggingface.co/spaces/emir-mutlu/pneumonia-cxr-detection)**: no
install, nothing uploaded. The first visit downloads the model once (~57 MB); after that an
analysis takes about a second on a laptop.

The same viewer has two engines:

| | Live demo (static Hugging Face Space) | Local server (`pneumo demo`) |
|---|---|---|
| Inference | ONNX Runtime Web (WASM) in the browser | PyTorch on CPU / GPU behind FastAPI |
| Grad-CAM | closed form inside the ONNX graph | autograd hooks |
| Image leaves the device | never | sent to your own server only |
| Formats | PNG, JPEG | PNG, JPEG, DICOM |
| Speed | ≈0.8 s per study (laptop, single thread) | ≈60 ms (GPU), ≈0.6 s (2-core CPU) |

The browser pre-processing re-implements Pillow's grayscale conversion and anti-aliased
bilinear resampling, so the browser and Python give the same probabilities (0.9993 / 0.0064 /
0.7109 on the three sample studies in both).

```bash
pneumo demo          # local server at http://localhost:7860 (uses the released model in models/)
```

A reading-room style viewer built for clinicians rather than ML engineers:

* **Viewer**: dark PACS-like canvas with original / heatmap / side-by-side modes, overlay opacity,
  brightness, contrast and invert, and a marker on the strongest activation.
* **AI findings**: status shown with an icon and wording, not colour alone. The panel gives the
  calibrated probability, a meter with the decision threshold, a borderline warning near the
  threshold, and the strongest-evidence location in radiological convention ("right lung, lower
  zone").
* **Context for the reader**: validated sensitivity / specificity per population, known weak
  subgroups, the model version and a non-diagnostic disclaimer on every screen.
* **Your hospital: local validation in the browser**. Drop a hospital's own labelled X-rays into
  two groups (pneumonia / no pneumonia). The page scores them on the device and reports the local
  AUROC with a bootstrap 95 % CI, a ROC curve, and the sensitivity, specificity, PPV, NPV and
  calibration error of the released threshold next to a local threshold for the chosen
  sensitivity. Sensitivity and specificity come with Wilson 95 % CIs, drawn as bars on the ROC
  curve. The page says how many pneumonia cases the chosen operating point needs (at least 35 at a
  90 % target, for about ±10 points) and warns, with the numbers, when there are fewer. Cases
  collected separately (an enriched sample) are corrected to the hospital's real pneumonia share.
  "Use in this browser" saves the site profile and applies it to every later study: recalibrated
  probability, local threshold and a note in the report. Profiles are kept per hospital or X-ray
  machine, with a switch between them. The profile JSON also works with
  `pneumo predict --site-profile` and the API (`SITE_PROFILE`). It is a JavaScript port of
  `pneumo calibrate`, and the test suite checks it against the Python implementation. On 400 RSNA
  test X-rays, the browser and the command line gave the same AUROC (0.912) and the same Platt
  parameters and local threshold to six decimals.
* **Workflow**: PNG / JPEG / DICOM upload, drag & drop or paste, sample studies with reference
  labels, copy-to-clipboard report, a print layout, English / Turkish and light / dark themes.

---

## Why this is not another 95 %-accuracy Kaggle notebook

Most public pneumonia classifiers are trained and tested on a single pediatric dataset, split by
image, tuned on the test set and judged by accuracy. This project starts from that 2020 baseline
and fixes each of those weaknesses:

| Common shortcut | What this project does instead |
|---|---|
| One dataset, one hospital | **Two independent training sources**: 5,856 pediatric X-rays (Guangzhou, China) and 29,684 adult X-rays (NIH, USA), plus **four hospitals used only for testing**: 1,397 pediatric X-rays (Vietnam), 1,615 adult X-rays (Stanford, USA), 12,976 adult X-rays (Alicante, Spain) and 8,797 X-rays of children and adults (Istanbul, Turkey), the last two pre-registered and opened once |
| Split by image | **Patient-level splits.** Found that RSNA's 29,684 images belong to only **12,233 patients** (75 % of images come from patients with several scans), by joining RSNA's NIH mapping file |
| 16-image validation set, threshold tuned on test | Patient-level 85/15 re-split for validation; **threshold and calibration chosen on validation only** |
| Accuracy only | AUROC, AUPRC, sensitivity, specificity, PPV/NPV, F1 with **patient-clustered bootstrap 95 % CIs** |
| In-distribution test only | **External validation** on the other hospital and age group and on four unseen hospitals (Vietnamese children, Stanford adults, Spanish adults, Turkish children and adults), the last two **pre-registered lock boxes opened once**; **subgroup analysis** by sex, age, view and X-ray system |
| Over-confident probabilities | **Temperature scaling**, ECE and reliability diagrams |
| Hand-picked heatmaps | **Grad-CAM scored against radiologist boxes** (pointing game, energy-in-box vs. random baselines) |
| Notebook | Installable package, CLI, YAML configs, tests, CI, **ONNX export, FastAPI + Docker (torch-free), clinical web viewer** |

## Results

All numbers are on held-out test sets that were never used for training, model selection,
calibration or threshold choice. Full tables: [reports/results.md](reports/results.md).

### Released model: ConvNeXt-Tiny trained on Kermany + RSNA

| Test set | n (patients) | AUROC (95 % CI) | Sensitivity | Specificity | Accuracy | ECE |
|---|---:|---|---:|---:|---:|---:|
| Kermany (pediatric) | 624 (427) | **0.990** (0.982–0.995) | 0.995 | 0.838 | 93.6 % | 0.068 |
| RSNA (adult) | 6,133 (2,446) | **0.890** (0.877–0.903) | 0.691 | 0.878 | 83.1 % | 0.068 |
| VinDr-PCXR (pediatric, Vietnam) † | 1,397 (n/a) | 0.746 (0.702–0.789) | 0.071 | 0.993 | 88.0 % | 0.083 |
| CheXpert (adult, Stanford) † | 1,615 (1,615) | 0.763 (0.738–0.784) | 0.404 | 0.893 | 70.7 % | 0.095 |
| PadChest (adult, Spain) † | 12,976 (12,976) | 0.779 (0.755–0.801) | 0.179 | 0.977 | 95.2 % | 0.041 |
| FORA (pediatric, Turkey) † | 4,458 (4,458) | 0.829 (0.810–0.848) | 0.341 | 0.944 | 88.2 % | 0.051 |
| FORA (adult, Turkey) † | 4,339 (4,339) | 0.941 (0.927–0.954) | 0.496 | 0.983 | 94.5 % | 0.012 |

One decision threshold (0.576, chosen on validation data) is used for all populations. RSNA is
harder by construction: 59 % of its negatives are *abnormal X-rays without pneumonia*. Against
strictly normal adult X-rays the AUROC is 0.984. † VinDr-PCXR, CheXpert, PadChest and FORA are
hospitals the model never saw in training. VinDr-PCXR's 88 % accuracy only reflects that 88 % of
its children have no pneumonia, and PadChest's 95 % that 97 % of its adults have none. The
CheXpert and FORA test sets are enriched: CheXpert to 38 % pneumonia (2 % in the full dataset),
FORA to 10 % of children and 8 % of adults (1.2 % and 0.24 % at the hospital). That changes
accuracy, PPV and NPV but not AUROC, sensitivity or specificity. PadChest and FORA are the
pre-registered tests that were opened only once (sections 7 and 9).

### 1. Domain shift: trained on one hospital, tested on another

![AUROC on each test set per model](reports/figures/domain_shift.png)

| Model | Pre-training | Train data | Params | Kermany test AUROC | RSNA test AUROC | VinDr-PCXR test AUROC | CheXpert test AUROC | Grad-CAM pointing game |
|---|---|---|---:|---|---|---|---|---:|
| Simple CNN (2020 baseline) | none | Kermany | 1.2 M | 0.976 (0.963–0.986) | 0.767 (0.748–0.784) † | 0.634 (0.592–0.673) † | 0.565 (0.535–0.592) † | 0.08 |
| ResNet-50 | ImageNet-1k | Kermany | 23.5 M | 0.991 (0.984–0.996) | 0.820 (0.803–0.835) † | 0.603 (0.554–0.647) † | 0.575 (0.548–0.603) † | 0.44 |
| DenseNet-121 | chest X-rays (CheXpert) | Kermany | 6.9 M | 0.985 (0.975–0.992) | 0.805 (0.790–0.819) † | 0.593 (0.543–0.640) † | 0.624 (0.597–0.651) § | 0.48 |
| ConvNeXt-Tiny | ImageNet-22k | Kermany | 27.8 M | **0.992** (0.985–0.997) | 0.842 (0.826–0.858) † | 0.662 (0.615–0.705) † | 0.613 (0.583–0.640) † | 0.58 |
| DenseNet-121 | chest X-rays (CheXpert) | RSNA | 6.9 M | 0.916 (0.890–0.938) † | 0.868 (0.853–0.883) | 0.708 (0.670–0.743) † | 0.714 (0.689–0.738) § | 0.38 |
| ConvNeXt-Tiny | ImageNet-22k | RSNA | 27.8 M | 0.884 (0.851–0.911) † | **0.890** (0.877–0.903) | 0.726 (0.687–0.767) † | 0.754 (0.731–0.778) † | 0.67 |
| DenseNet-121 | chest X-rays (CheXpert) | Kermany + RSNA | 6.9 M | 0.979 (0.966–0.989) | 0.868 (0.853–0.883) | 0.658 (0.614–0.699) † | 0.696 (0.670–0.721) § | 0.40 |
| **ConvNeXt-Tiny** | ImageNet-22k | **Kermany + RSNA** | 27.8 M | 0.990 (0.982–0.995) | **0.890** (0.877–0.903) | **0.746** (0.702–0.789) † | **0.763** (0.738–0.784) † | **0.76** |
| ConvNeXt-Tiny | ImageNet-22k | Kermany + RSNA + VinDr-PCXR | 27.8 M | 0.990 (0.982–0.995) | 0.886 (0.873–0.899) | **0.833** (0.802–0.863) | 0.756 (0.731–0.779) † | 0.69 |
| ConvNeXt-Tiny | ImageNet-22k | Kermany + RSNA + VinDr-PCXR + CheXpert | 27.8 M | 0.992 (0.986–0.996) | 0.883 (0.870–0.896) | 0.817 (0.784–0.848) | **0.842** (0.821–0.861) | 0.72 |

† external: that hospital and age group were never seen in training. VinDr-PCXR (Vietnam,
children under 10) is external for every model except the last two; CheXpert (Stanford, adults,
median age 62) for every model except the last. § not external: DenseNet-121's chest X-ray
pre-training used CheXpert's images and labels. Pointing game: share of RSNA test pneumonia
images whose Grad-CAM peak falls inside a radiologist box; a random point scores 0.12.

* **Every single-hospital model looks excellent at home and degrades abroad.** Kermany-only models
  lose 0.15–0.21 AUROC on adults. At the threshold tuned on pediatric validation data they flag
  most adults as pneumonia (sensitivity 0.94–0.98, specificity 0.20–0.46), and their calibration
  error rises from 0.03–0.08 to 0.40–0.53.
* **The shift goes both ways.** Adult-only models reach 0.88–0.92 on children, against 0.985–0.992
  for models trained on children. At its adult-tuned threshold the RSNA-only ConvNeXt misses 24 % of
  pediatric pneumonia (sensitivity 0.762).
* **Multi-source training gets the best of both.** ConvNeXt trained on both sources matches each
  single-hospital specialist on its own ground (0.990 vs 0.992 pediatric, 0.890 vs 0.890 adult) and
  localises better than either (pointing game 0.76 vs 0.58 and 0.67).
* **Chest X-ray pre-training did not beat a strong ImageNet-22k ConvNet** here: DenseNet-121 with
  CheXpert weights is 4× smaller but trails ConvNeXt-T by 0.01–0.04 AUROC in five of six
  comparisons; the exception is adult → child transfer (0.916 vs 0.884).
* **A third hospital lowers every model.** On VinDr-PCXR (Phu Tho, Vietnam; 1,397 children,
  median age 1 year; pneumonia includes broncho-pneumonia, and bronchitis or bronchiolitis
  count as negatives) all eight models score 0.59–0.75:
  * **Same age group is not enough.** Models trained on Kermany children score 0.59–0.66, below
    the adult-only models (0.71–0.73). They learned Guangzhou-specific cues, not "pediatric
    pneumonia".
  * **The released model still ranks best (0.746), but its threshold does not transfer.** Its
    calibrated probabilities are low for these children (median 0.034 for pneumonia cases), so
    at 0.576 it finds 7 % of them. Catching 80 % would need a threshold of 0.012, at a
    specificity of 0.50.
  * **The youngest children are hardest**: AUROC 0.681 under one year vs 0.774 at 1–4 years
    (Kermany covers ages 1–5). Full table: [reports/results.md](reports/results.md).
* **A fourth hospital: US adults at Stanford** (CheXpert; 1,615 patients, one X-ray each, median
  age 62; labels extracted from radiology reports):
  * **Adult training data is what transfers.** Every ConvNeXt trained with RSNA's adults scores
    0.754–0.768; those trained without them (Kermany, Kermany + VinDr-PCXR) score 0.61–0.62.
    Adding Vietnamese children to the training set does not help US adults (0.756 vs 0.763).
  * **The hard part is telling pneumonia from look-alikes.** Against X-rays with no finding the
    released model reaches 0.935. Its other negatives, such as edema, effusion, consolidation and
    atelectasis, pull it down to 0.763: the same pattern as RSNA (0.984 vs 0.890).
  * **The threshold is too strict here**: sensitivity 0.404 at specificity 0.893. Vietnam got
    the same failure in a more extreme form; models trained on children alone fail the other way
    and flag most adults.
  * **Pre-training on the test hospital is no free pass**: the DenseNets were pre-trained on
    CheXpert itself (§), yet after fine-tuning elsewhere they score 0.62–0.71, below the
    ConvNeXts.
  * Subgroups for the released model: PA 0.823, AP (mostly bedside) 0.781; 60 and over 0.745,
    younger adults 0.762–0.791; women 0.783, men 0.750.
* **What a hospital would do next, simulated: train on its own data and set its own threshold.**
  The same recipe with each external hospital's training split added (VinDr-PCXR's official
  split with 15 % held out for validation; CheXpert's own 70/10/20 split), with a Youden
  threshold per site:

  | Test set | Released model (2 sites) | 3-site model (+ VinDr-PCXR) | 4-site model (+ VinDr-PCXR, CheXpert) |
  |---|---|---|---|
  | Kermany | 0.990 | 0.990 | 0.992 |
  | RSNA | 0.890 | 0.886 | 0.883 |
  | VinDr-PCXR | 0.746 † | **0.833** | 0.817 |
  | CheXpert | 0.763 † | 0.756 † | **0.842** |

  * **Each hospital's own data lifts that hospital.** Vietnam: AUROC 0.746 → 0.833, sensitivity /
    specificity 0.071 / 0.993 → 0.735 / 0.759. Stanford: 0.763 → 0.842, 0.404 / 0.893 → 0.708 /
    0.830. The other hospitals stay within their CIs.
  * **The gain stays at home.** Vietnamese children do not help Stanford adults (3-site model:
    0.756, with worse-calibrated probabilities, ECE 0.190 vs 0.095), and adding Stanford costs
    Vietnam a little (0.833 → 0.817, within the CI).
  * **At Stanford the model learns the local definition of pneumonia.** Against edema it goes
    from 0.60 to 0.79, effusion 0.61 → 0.76, consolidation 0.51 → 0.69, while "no finding" stays
    at 0.93 (table in [reports/results.md](reports/results.md)).
  * **More look-alike negatives did not help** (negative result, two variants). 9,993 extra
    Stanford patients without pneumonia whose report flags edema, effusion, consolidation, opacity
    or atelectasis joined the training split. All of them every epoch: Stanford AUROC 0.842 →
    0.826 (paired difference −0.016 [−0.029, −0.003]). Drawn so that each epoch keeps the original
    pneumonia ratio of 38 %: 0.824 (−0.018 [−0.030, −0.005]), so the diluted ratio is not the
    cause. Both separate pneumonia from those findings slightly better (edema 0.79 → 0.80–0.82,
    effusion 0.76 → 0.77–0.78) and from X-rays with no finding worse (0.93 → 0.87–0.89). A
    plausible reading: with report-derived labels, "no pneumonia" next to an opacity teaches the
    model to discount the opacity itself. Other hospitals moved −0.003 to +0.015. The intervals
    cover test-set sampling, not retraining noise, and Stanford's 808-image validation split ranked
    the three models differently (0.810 / 0.826 / 0.804). The 4-site model in the table has no
    extras.
  * Infants under one year improve most with the 3-site model (0.681 → 0.796). Calibration error
    on the hospitals a model trained on is 0.021–0.036, against 0.068–0.095 for the released
    model.
  * Grad-CAM localisation on RSNA drops from 0.765 to 0.690 (3 sites) and 0.720 (4 sites);
    random: 0.124. The models spend capacity on extra label definitions.
  * Results on an added hospital are in-distribution, not external. VinDr-PCXR has no patient
    ids, so the same child could appear in its official training and test splits.
  * The released model stays the 2-site one, trained on public data only. The terms of the
    restricted data (PhysioNet, Stanford) do not clearly allow sharing models trained on them, so
    these weights are not published.

### 2. Explainability, evaluated against radiologists

![Grad-CAM of three models on the same RSNA test images](reports/figures/gradcam_comparison.png)

The model never saw a bounding box during training (image-level labels only), yet the released
model's Grad-CAM peak lands inside a radiologist box for **76.5 %** of the 1,548 RSNA test
pneumonia images, and 48 % of its CAM mass falls inside boxes that cover 12 % of the image. The
2020-style CNN trained from scratch scores 8.2 %, *below* the 12.4 % of a random point: it reaches
90 % accuracy on its own test set by looking at image borders, ribs and the abdomen, which explains
why it collapses on another hospital.

### 3. Calibration and operating point

![Reliability diagrams before and after temperature scaling](reports/figures/reliability.png)

* **Single-source models are close to calibrated in-distribution** (ECE ≤ 0.08). Temperature
  scaling helps most where it is needed: the RSNA-only ConvNeXt goes from ECE 0.060 to 0.019.
* **One temperature cannot serve two populations.** The released model is fitted on pooled
  validation data from sources with 73 % and 24 % prevalence (T = 1.06). Its ECE stays at 0.068,
  and on adults its probabilities between 0.6 and 0.9 are too high. Per-site recalibration would be
  the next step.
* **Calibration fails completely across hospitals**: a probability from a Kermany-only model means
  much less on an adult X-ray (ECE 0.40–0.53).
* **The same holds for the decision threshold.** One global threshold gives sensitivity 0.995 in
  Guangzhou children, 0.691 in NIH adults, 0.404 in Stanford adults and 0.071 in Vietnamese
  children, so any new site needs its own validation and operating point.

### 4. Subgroups (RSNA test set, released model)

| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Female | 2,643 | 0.23 | 0.891 | 0.636 | 0.900 |
| Male | 3,490 | 0.27 | 0.888 | 0.726 | 0.860 |
| Age < 40 | 1,734 | 0.29 | 0.904 | 0.737 | 0.877 |
| Age 40–59 | 2,837 | 0.26 | 0.895 | 0.704 | 0.878 |
| Age ≥ 60 | 1,561 | 0.20 | 0.854 | 0.591 | 0.879 |
| PA view | 3,223 | 0.10 | 0.861 | 0.394 | 0.958 |
| AP view | 2,910 | 0.42 | 0.847 | 0.769 | 0.740 |

* No sex gap; performance drops for patients aged 60 and over.
* **Acquisition shortcut warning**: AP (often bedside) images have 4× the prevalence of PA images.
  AUROC within each view (0.85–0.86) is lower than the pooled 0.89, so part of the pooled score
  comes from recognising the view rather than the disease.

### 5. Can training tricks make it work everywhere? Mostly not

Each hospital in turn was left out entirely: ConvNeXt-T was trained on the other hospitals and
tested on the one left out (the other two for Kermany, RSNA and VinDr-PCXR; all three for
CheXpert, which only the 4-site model trains on). Two recipes were compared: the released one, and a "generalisation"
recipe with hospital-balanced sampling and strong augmentation aimed at what differs between
hospitals (exposure, contrast and gamma curves, histogram equalisation, blur, detector noise,
erased corner markers).

| Unseen hospital | Trained on | Released recipe | Generalisation recipe | Two-model ensemble |
|---|---|---|---|---|
| Kermany (Guangzhou children) | RSNA + VinDr-PCXR | **0.930** (0.907–0.949) | 0.907 (0.878–0.932) | 0.924 |
| RSNA (US adults) | Kermany + VinDr-PCXR | 0.821 (0.806–0.837) | **0.849** (0.834–0.864) | 0.840 |
| VinDr-PCXR (Vietnamese children) | Kermany + RSNA | 0.746 (0.702–0.789) | 0.750 (0.706–0.791) | **0.762** |
| CheXpert (Stanford adults) | Kermany + RSNA + VinDr-PCXR | 0.756 (0.731–0.779) | 0.754 (0.729–0.775) | **0.760** |
| **Mean** | | 0.813 | 0.815 | **0.821** |

* **No recipe wins everywhere.** The augmentation helps on NIH adults (+0.027), does nothing for
  Vietnam (+0.004) or Stanford (−0.002) and hurts on Guangzhou (−0.023). This matches what large
  benchmarks found for domain generalisation (Gulrajani & Lopez-Paz, ICLR 2021): plain training
  is hard to beat.
* **Averaging the two models** (mean logit) gives the best mean, +0.008 over the released recipe,
  at twice the compute. Not worth doubling the in-browser download (57 → 114 MB), so the released
  model is unchanged.
* **Seen hospitals do not suffer**: the generalisation recipe on Kermany + RSNA reaches 0.993 /
  0.889 (vs 0.990 / 0.890) with better calibration (ECE 0.019 / 0.011), but its Grad-CAM pointing
  game drops to 0.72.
* **Conclusion**: generalisation has to come from training data that resembles the target
  population (adding Vietnamese children: Vietnam 0.746 → 0.833, Stanford unchanged; adding
  Stanford adults: Stanford 0.756 → 0.842) and, at each new site, from local validation and
  recalibration (`pneumo calibrate`, see [Quickstart](#quickstart)).

### 6. The X-ray machine matters, even inside one hospital

VinDr-PCXR removes manufacturer tags, but the DICOM headers still separate its X-ray systems:
96 % of images come from one system that stores inverted pixels (MONOCHROME1); the remaining
4 % come from other systems (MONOCHROME2, several encodings and pixel spacings).

| Model (VinDr-PCXR test) | Main system, 1,337 images | Other systems, 60 images | Other systems: sens / spec |
|---|---|---|---|
| Released, Kermany + RSNA † | 0.748 (0.702–0.791) | **0.484** (0.304–0.656) | 0.16 / 1.00 |
| ConvNeXt-T, RSNA only † | 0.733 | 0.581 | 0.24 / 0.97 |
| DenseNet-121 (CXR-pretrained), RSNA only † | 0.689 | 0.768 | 0.76 / 0.77 |
| 3-site model (trained on VinDr-PCXR) | 0.820 | 0.763 | **0.96 / 0.23** |

* **Unseen machines break unseen-hospital models.** Every model without chest X-ray pre-training
  that never saw this hospital scores 0.33–0.58 on its minority systems, versus 0.57–0.75 on the
  main one. The released model is at chance there.
* **Seen machines become shortcuts.** In VinDr-PCXR's training split, 44 % of the minority-system
  images show pneumonia, versus 11 % on the main system. All six models trained on it flag those
  images almost wholesale (sensitivity 0.92–1.00, specificity 0.11–0.29): they learned "this
  machine means pneumonia", the same trap as AP/bedside views in RSNA.
* **A hint, not a result**: the DenseNets pre-trained on CheXpert's many devices and trained on
  RSNA hold up better on the minority systems (0.76–0.77). With 25 pneumonia cases in that group
  the CIs are about ±0.18.
* **What this means for a new hospital** (including in Turkey, where no public chest X-ray dataset
  exists yet): collect validation X-rays from *every* machine, report results per machine, and
  check that no machine has an unusual share of positive cases before training on its images.

### 7. One test at a hospital none of the models had seen

Every number above comes from test sets that had been looked at many times: more than ten
decisions (architecture, input size, which hospitals to add, fine-tuning) were made with them in
view. Each decision was reasonable on its own, but picking the best-looking of many candidates
makes the winner's numbers slightly optimistic. The four-hospital models also have no external
result at all: their test sets come from hospitals they trained on.

So four candidates were frozen (their checkpoints' SHA-256 recorded) and tested **once** on a
fifth hospital, with the questions, statistics and decision rules written down and committed
before any of its files were downloaded ([pre-registration](docs/preregistration_padchest.md),
[README texts written before opening](docs/lockbox_padchest_drafts.md)). The test set is PadChest
(Hospital San Juan, Alicante, Spain, 2009–2017): 12,976 adults, one frontal X-ray each, 402 with
pneumonia, labels from the radiologists' reports coded by physicians.

| Model | Trained on | PadChest AUROC (95 % CI) | vs X-rays with no finding | Sensitivity / specificity at its own threshold | ECE |
|---|---|---|---|---|---|
| Released (ConvNeXt-T) | Kermany, RSNA | 0.779 (0.755–0.801) | 0.887 | 0.179 / 0.977 | 0.041 |
| ConvNeXt-T | 4 hospitals | 0.794 (0.771–0.816) | 0.886 | 0.376 / 0.934 | 0.050 |
| RAD-DINO, 448 px | 4 hospitals | 0.833 (0.811–0.854) | 0.925 | 0.400 / 0.963 | 0.047 |
| RAD-DINO, 448 px, adapted to VinDr-PCXR ("best") | 4 hospitals, then Vietnamese children | 0.830 (0.808–0.851) | 0.923 | 0.415 / 0.954 | 0.049 |

| Question (paired AUROC difference) | Difference (95 % CI) | Verdict |
|---|---|---|
| Best − released: better at a new hospital? | +0.051 [+0.037, +0.067] | better |
| RAD-DINO − ConvNeXt (same 4 hospitals): does the backbone's advantage hold? | +0.039 [+0.024, +0.055] | better |
| Best − RAD-DINO: does the children's adaptation hurt adults? | −0.003 [−0.005, −0.002] | worse |
| 4-hospital ConvNeXt − released (neither saw PadChest in any form) | +0.016 [+0.004, +0.026] | better |

A difference counts only when its 95 % CI excludes zero. With about 400 pneumonia cases the test
detects a gain of about 0.03 between the best and the released model; a smaller true gain can
come out as "no detectable difference".

**Caveat, whatever the result:** RAD-DINO's self-supervised pre-training used PadChest's images
(not its labels), as it used CheXpert's and the NIH images behind RSNA. That may favour the two
RAD-DINO models here; the ConvNeXt comparison is free of it.

**The adaptation to children hurts adults** (−0.003 AUROC [−0.005, −0.002]). For new adult
hospitals the recommended model is RAD-DINO 448 trained on the four hospitals
(`multi4_rad_dino_448`; its weights derive from restricted data and are not published); the
VinDr-PCXR-adapted model is for children's hospitals only (advice withdrawn after the second
one-time test, section 9).

At its own threshold each model reaches a sensitivity of 0.18–0.42 at this hospital. With 200 of
the hospital's own labelled X-rays, the recalibration behind the demo's calibration panel (Platt
scaling and a local threshold) brings RAD-DINO 448 (the model the decision rules leave in place
for adult hospitals) to a median sensitivity of 0.90 at a specificity of 0.47 (200 simulated
samples; middle 95 % of the simulated sensitivities 0.48–1.00, as 200 X-rays hold only about six
pneumonia cases). Look-alike findings that cause the most false alarms: alveolar pattern,
consolidation and pulmonary mass (AUROC of pneumonia against X-rays with each finding, for
RAD-DINO 448: 0.37, 0.41 and 0.46). Full result:
[reports/lockbox_padchest.md](reports/lockbox_padchest.md).

### 8. A stronger model for the demo, from public data only?

The demo can only serve a model trained on public data, and the clear gains above came from adding
restricted hospitals. So RAD-DINO 448, the strongest backbone of section 7, was trained on the
released model's two public hospitals, Kermany and RSNA. Two questions and their decision rules
were committed before training ([pre-registration](docs/preregistration_public_rad_dino.md)): is it
more accurate than the released model on the four test sets, and is it light enough for the
browser?

| Test set | Released (ConvNeXt-T) | RAD-DINO 448, public data | Difference (95 % CI) |
|---|---|---|---|
| Kermany (pediatric) | 0.990 | **0.995** | +0.005 (+0.002 to +0.010) |
| RSNA (adult) ‡ | 0.890 | **0.899** | +0.009 (+0.004 to +0.014) |
| VinDr-PCXR (pediatric, Vietnam) † | 0.746 | **0.808** | +0.063 (+0.029 to +0.096) |
| CheXpert (adult, Stanford) † ‡ | 0.763 | **0.802** | +0.039 (+0.026 to +0.054) |

† Hospitals neither model saw in training. ‡ RAD-DINO's self-supervised pre-training used these
images (not their labels).

**More accurate everywhere, but not yet usable in the demo.** The candidate is better on all four
test sets, including the two whose images RAD-DINO had never seen, so the accuracy rule passes.
In the browser it needs a 174 MB download (57 MB today) and 7.1 s per X-ray against 0.39 s for
the released model (same laptop, same browser session): 18 times slower, where the limit was 5
times. So the demo keeps the ConvNeXt for now. Its heat map is also less precise: the strongest
point lies inside a radiologist's box for 50 % of the RSNA pneumonia cases, against 77 % for the
released model. Possible ways forward, each to be checked on its own: four browser threads
through cross-origin isolation (measured locally: 2.1 s per X-ray, and 0.13 s for the released
model), WebGPU, a smaller input, or distilling the RAD-DINO model into a ConvNeXt. Full result:
[pre-registration, Result](docs/preregistration_public_rad_dino.md#result-11-december-2026).

### 9. A second one-time test: children and adults in Turkey

Section 8's candidate was better on all four test sets, but those test sets had been looked at for
many decisions, and RAD-DINO had seen two of them in its pre-training. Section 7's advice to use
the children's adaptation for children's hospitals had never been tested on children at a hospital
the model had not trained on. So five frozen models, the four of section 7 and section 8's
candidate, were tested **once** at a sixth hospital, with the questions, statistics and decision
rules committed before any of its images were fetched
([pre-registration](docs/preregistration_fora.md),
[README texts written before opening](docs/lockbox_fora_drafts.md)).

The test set comes from FORA (Istanbul Medipol University hospitals, Turkey): 4,458 children (458
with pneumonia) and 4,339 adults (339 with pneumonia), one frontal X-ray each: every patient whose
report named pneumonia, and 4,000 others per age group drawn at random. The labels were extracted
by a language model from the translated reports. No model had seen these images in any form,
RAD-DINO's pre-training included. Children and adults were analysed separately.

| Model | Trained on | Children: AUROC (95 % CI) | Adults: AUROC (95 % CI) |
|---|---|---|---|
| Released (ConvNeXt-T) | Kermany, RSNA | 0.829 (0.810–0.848) | 0.941 (0.927–0.954) |
| RAD-DINO 448, public data (section 8) | Kermany, RSNA | 0.905 (0.891–0.920) | 0.967 (0.959–0.975) |
| ConvNeXt-T | 4 hospitals | 0.819 (0.801–0.836) | 0.955 (0.944–0.965) |
| RAD-DINO, 448 px | 4 hospitals | 0.909 (0.896–0.922) | 0.968 (0.960–0.976) |
| RAD-DINO, 448 px, adapted to VinDr-PCXR ("best") | 4 hospitals, then Vietnamese children | 0.908 (0.895–0.922) | 0.969 (0.961–0.976) |

| Question (paired AUROC difference) | Children | Adults |
|---|---|---|
| Public-data RAD-DINO − released: is section 8's candidate better at a new hospital? | +0.076 (+0.063 to +0.090), better | +0.026 (+0.016 to +0.038), better |
| Best − RAD-DINO (4 hospitals): does the children's adaptation help children, or hurt adults? | −0.001 (−0.003 to +0.001), no detectable difference | +0.000 (−0.000 to +0.001), no detectable difference |
| RAD-DINO − ConvNeXt (same 4 hospitals): does the backbone's advantage hold without pre-training overlap? | +0.090 (+0.076 to +0.104), better | +0.014 (+0.006 to +0.021), better |
| 4-hospital RAD-DINO − public-data RAD-DINO (descriptive) | +0.004 (−0.002 to +0.010) | +0.001 (−0.002 to +0.005) |
| 4-hospital ConvNeXt − released (descriptive) | −0.011 (−0.026 to +0.004) | +0.014 (+0.006 to +0.023) |

A difference counts only when its 95 % CI excludes zero. With about 460 children and 340 adults
with pneumonia, the test detects a difference of about 0.03 between the candidate and the released
model in either group; a smaller true gain can come out as "no detectable difference".

**Caveats, whatever the result:** the labels were mined by a language model from translated
reports, and the radiologists rarely wrote "pneumonia" (consolidation eight times as often), so
some pneumonia sits among the negatives; such label noise lowers every model's AUROC and blurs
differences. The test set is case-control: AUROC, sensitivity and specificity do not depend on the
share of cases, but PPV and NPV are given at the hospital's own prevalence.

**Section 8's candidate holds up at a new hospital, for children and adults.** It beats the
released model by +0.076 AUROC [+0.063, +0.090] for children and +0.026 [+0.016, +0.038] for
adults, on X-rays RAD-DINO had never seen, and is worse for no age group. It stays the candidate
for the demo; the next step is making it fast enough in the browser, under its own pre-registered
check. Any claim of better accuracy at new hospitals is limited to children and adults.

**The adaptation to Vietnamese children does not help children in Turkey** (−0.001 AUROC
[−0.003, +0.001], no detectable difference). Section 7's advice to use it for children's hospitals
is withdrawn: RAD-DINO 448 trained on the four hospitals (`multi4_rad_dino_448`; its weights derive
from restricted data and are not published) is recommended for children as for adults.

At its own threshold the released model reaches a sensitivity of 0.34 for children and 0.50 for
adults, at a specificity of 0.94 and 0.98. At the hospital's own share of X-rays whose report named
pneumonia (1.2 % of children's and 0.24 % of adults', uncertain reports left out), 6.7 % and 6.5 %
of its positive results are right. With 200 of the hospital's own labelled X-rays, recalibration
(Platt scaling and a local threshold, as in the demo's calibration panel) brings the public-data
RAD-DINO 448 to a median sensitivity of 0.88 for children and 0.90 for adults, at a specificity of
0.77 and 0.93 (200 simulated samples, drawn from the case-control test set, so they hold more
pneumonia cases than a random sample of the hospital's X-rays would: a median of 20 and 16 in 200;
middle 95 % of the simulated sensitivities 0.72–0.98 and 0.64–0.99). Look-alike findings that
cause the most false alarms: for children, consolidation, lung opacity and a reticular
(interstitial) pattern; for adults, lung opacity, blunting of the costophrenic angle and
cardiomegaly (AUROC of pneumonia against X-rays with each finding, for the public-data RAD-DINO
448: 0.60, 0.70 and 0.76 for children; 0.71, 0.78 and 0.82 for adults). In children's X-rays where
more than 40 % of the image is black (a small child inside the plate's large unexposed area, which
two of the hospital's four machine makes store as black; 15.3 % of children's X-rays, against at
most 0.6 % in any training source), the AUROC of the public-data RAD-DINO 448 is 0.837, against
0.912 for the other children's X-rays. Full result: [reports/lockbox_fora.md](reports/lockbox_fora.md).

<details>
<summary>More figures: ROC curves, confusion matrices, training curves, Grad-CAM examples</summary>

![ROC curves](reports/figures/roc_curves.png)
![Confusion matrices of the released model](reports/figures/confusion_matrices.png)
![Training curves of the released model](reports/figures/training_curves.png)
![Grad-CAM examples of the released model](reports/figures/gradcam_examples.png)

</details>

## Data

| | Kermany et al. (Guangzhou) | RSNA Pneumonia Challenge 2018 (NIH) | VinDr-PCXR (Vietnam) | CheXpert (Stanford) |
|---|---|---|---|---|
| Population | children aged 1–5 | adults (median age 49) | children under 10 (median 1 year) | adults (median age 62) |
| Images / patients | 5,856 / 3,288 | 29,684 / 12,233 | 9,125 / no patient ids (test: 1,397) | 8,075 / 8,075, one image each (test: 1,615) |
| Positive class | pneumonia (73 %) | lung opacity (24 %) | pneumonia incl. broncho-pneumonia (12 %) | pneumonia from the report (38 %, enriched) |
| Extra | bacterial / viral subtype | radiologist boxes, sex, age, PA/AP view | sex, age, 11 other diagnoses, X-ray system | sex, age, AP/PA view, 12 other findings |
| License | CC BY 4.0 | RSNA terms of use (attribution) | PhysioNet Restricted Health Data License 1.5.0 (sign the DUA; never redistributed) | Stanford research use agreement (never redistributed) |

Patient-level, label-stratified splits: Kermany official test set kept, train/val re-split 85/15;
RSNA 70/10/20; VinDr-PCXR official test set; CheXpert 70/10/20 of a selection of 8,075
patients (all 3,079 available pneumonia patients plus 4,996 random others; only those 27 GB are
downloaded, not the 471 GB archive). VinDr-PCXR and CheXpert are external tests for the released
model; only the unreleased 3- and 4-site experiments train on their training splits. PadChest
(Hospital San Juan, Alicante, Spain; 12,976 adults, one frontal X-ray each, 402 with pneumonia,
labels coded by physicians from the reports; PadChest Research Use Agreement, never
redistributed) is the lock box of section 7 and is used for nothing else. FORA (Istanbul Medipol
University hospitals, Turkey; 8,797 patients, one frontal X-ray each: 4,458 children, 458 with
pneumonia, and 4,339 adults, 339 with pneumonia, that is every patient whose report named
pneumonia and 4,000 others per age group; labels extracted by a language model from the
translated reports; CC BY-NC-SA 4.0, never redistributed) is the lock box of section 9 and is used
for nothing else. Details, split tables, data-quality findings and required citations:
[docs/DATASETS.md](docs/DATASETS.md).

## Method

* **Models**: a small CNN trained from scratch (the original 2020 idea), ResNet-50 and
  ConvNeXt-Tiny with ImageNet pre-training ([timm](https://github.com/huggingface/pytorch-image-models)),
  and DenseNet-121 pre-trained on chest X-rays (CheXpert weights from
  [TorchXRayVision](https://github.com/mlmed/torchxrayvision)); for section 7 also RAD-DINO, a
  vision transformer pre-trained without labels on chest X-rays
  ([microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino)), at 448 px. Input
  normalisation lives inside the model, so every model, the ONNX graph and the API take the
  same `[0, 1]` grayscale tensor.
* **Training**: AdamW, linear warm-up + cosine decay, bf16 autocast, gradient clipping,
  anatomically plausible augmentation (no horizontal flips), early stopping on validation AUROC.
  With several sources the selection metric is the *mean of per-source* AUROCs, so the model is
  not rewarded for telling hospitals apart.
* **Calibration and operating point**: temperature scaling and a Youden-optimal threshold,
  both fitted on validation data only and frozen before any test set is touched.
* **Evaluation**: test metrics with patient-clustered bootstrap CIs (1,000 resamples), ECE before
  and after calibration, subgroup metrics, and the RSNA "Lung Opacity vs. strictly Normal" view.
* **Explainability**: Grad-CAM on the last feature map; on all RSNA test positives we measure
  whether the CAM peak lands inside a radiologist box (pointing game) and how much CAM mass
  falls inside the boxes, each against the score of an uninformative map.
* **Serving**: ONNX export (opset 18, dynamic batch, calibration folded into the graph, parity
  check against PyTorch), torch-free `OnnxPredictor`, FastAPI service accepting PNG/JPEG/DICOM,
  slim Docker image, and a FastAPI + vanilla JS web viewer that computes Grad-CAM on a single
  dedicated model thread (≈60 ms per study on GPU).
* **In-browser inference**: for pooled heads (ConvNeXt: pool → LayerNorm → linear; ResNet:
  pool → linear) the gradient of the logit with respect to the last feature map is constant over
  space, so the Grad-CAM weights have a closed form (verified to 2·10⁻⁷ against autograd). The
  `pneumo export-browser` graph returns probability and heatmap in one forward pass and runs in
  ONNX Runtime Web. `scripts/deploy_space.py` publishes the model repo and the static Space.

## Quickstart

```bash
git clone https://github.com/emir-mutlu/pneumonia-cxr-detection.git
cd pneumonia-cxr-detection
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -e ".[data,xrv,serve,dev]"
```

**Use the released model** (in `models/`, no dataset needed):

```bash
pneumo predict app/examples/kermany_pneumonia.jpeg      # ONNX Runtime, CPU
pneumo demo                                              # web viewer with Grad-CAM at http://localhost:7860
uvicorn app.api:app --port 8000                          # REST API, docs at http://localhost:8000/docs
curl -F "file=@app/examples/rsna_lung_opacity.png" localhost:8000/predict
```

**At a new hospital: validate and recalibrate before any use** (no retraining, torch-free). Put a
few hundred of the hospital's own labelled frontal X-rays (PNG / JPEG / DICOM) in a folder with a
`labels.csv` (`file,label`, 1 = pneumonia):

```bash
pneumo calibrate labels.csv --images-dir local_xrays --site my-hospital --target-sensitivity 0.90
pneumo predict new_study.dcm --site-profile site_profiles/my-hospital.json
SITE_PROFILE=site_profiles/my-hospital.json uvicorn app.api:app --port 8000   # the API, recalibrated
```

No install needed for a first look: the [live demo](https://huggingface.co/spaces/emir-mutlu/pneumonia-cxr-detection)
runs the same steps in the browser (**Your hospital → Calibrate on your X-rays**, PNG / JPEG) and
saves the same profile file. A profile records the model it was fitted on, and the predictor
refuses to apply it to another model.

`calibrate` reports the local AUROC with a 95 % CI, and the sensitivity / specificity of the
released threshold and of a locally fitted operating point (Platt recalibration + threshold for
the target sensitivity), each counted on the labelled X-rays with a Wilson 95 % CI. A threshold
set for a target sensitivity depends only on the pneumonia cases, so given that threshold the
counts are binomial. In simulation (`scripts/site_calibration_coverage.py`) these CIs covered the
sensitivity and specificity the threshold then reached on the rest of the hospital's X-rays
93–98 % of the time (89–96 % for Youden's J). CIs on two-fold held-out estimates, the method used
before, covered the specificity only 34–41 % of the time on consecutive samples.

How many cases? Pneumonia is rare: in the PadChest test (a Spanish hospital) about 3 % of the
X-rays show it, so 200 consecutive X-rays hold about six cases. In the simulation, a threshold
fitted on such a sample reached a sensitivity anywhere from 0.44 to 0.99 on the rest of the
hospital's X-rays (middle 95 % of samples, released model). `calibrate` therefore warns when there
are fewer pneumonia cases than needed to pin the sensitivity down to about ±10 points (Buderer's
formula: 35 at a 0.90 target, 97 for Youden's J, never below 30), with the number of consecutive
X-rays that would take, and when there are fewer than 30 X-rays without pneumonia. A hospital can
instead collect cases separately (an enriched sample, e.g. 50 cases and 150 controls) and give its
real prevalence: `--site-prevalence 0.03` moves the Platt intercept and the threshold by the
prior-odds shift, so every decision stays the same, and reports PPV, NPV and the calibration error
at that prevalence. X-ray machines differ: in the PadChest test the released model reached AUROC
0.72 on Imaging Dynamics X-rays (only 47 cases, 1.4 % of them pneumonia) and 0.77 on Philips
X-rays (3.7 %). So fit one profile per machine; the demo keeps several and switches between them.

Simulated at the two hospitals the model never saw, with local samples drawn from their own
training and validation splits and results measured on their test splits:

| Unseen hospital | Sensitivity, released threshold | After recalibration on 500 local X-rays (median, 10–90 % of samples) |
|---|---|---|
| VinDr-PCXR (children, Vietnam) | 0.07 | sensitivity 0.89 (0.86–0.95), specificity 0.30 (0.20–0.42) |
| CheXpert (adults, Stanford) | 0.40 | sensitivity 0.91 (0.87–0.92), specificity 0.38 (0.34–0.45) |

The target sensitivity is met at both hospitals from a few hundred local images; the
specificity that comes with it is what only better models (or local training data) can raise.

![Recalibration at a new hospital vs. local sample size](reports/figures/site_calibration.png)

**Docker** (torch-free image, ONNX Runtime + FastAPI):

```bash
docker build -t pneumonia-cxr .
docker run -p 8000:8000 pneumonia-cxr
```

**Reproduce the released model** (≈5.2 GB download; ≈15 min training on an RTX 3060 laptop GPU):

```bash
pneumo download all            # Kermany (Hugging Face mirror) + RSNA (official RSNA site)
pneumo prepare all             # decode, resize, patient-level splits
pneumo train configs/multi_convnext_tiny.yaml
pneumo evaluate runs/multi_convnext_tiny
pneumo explain  runs/multi_convnext_tiny
pneumo report --featured multi_convnext_tiny
pneumo export   runs/multi_convnext_tiny
```

`scripts/reproduce.sh` runs all nine public-data configurations in `configs/` (≈3 h); the ones
needing VinDr-PCXR live in `configs/physionet/`. Add `--mlflow` to `pneumo train`
to track runs with MLflow (`pip install -e ".[track]"`).

**Third-hospital test (optional, needs your own PhysioNet access)**: sign the data use agreement
on [VinDr-PCXR](https://physionet.org/content/vindr-pcxr/), download the ZIP from its Files
section, then:

```bash
pneumo physionet-import vindr-pcxr-...-1.0.0.zip --project vindr-pcxr   # extract + verify SHA-256
pneumo prepare vindr_pcxr
pneumo evaluate runs/* --source vindr_pcxr
pneumo train configs/physionet/multi3_convnext_tiny.yaml   # optional: the 3-site model (≈20 min)
for c in configs/physionet/loso_*.yaml; do pneumo train "$c"; done   # leave-one-hospital-out
```

**Fourth-hospital test (optional, needs a free Stanford AIMI account)**: accept the research use
agreement on the [CheXpert page](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays),
download `train_cheXbert.csv` from it into `data/raw/chexpert/`, and request access to
[CheXpert Plus on Redivis](https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x). Then:

```bash
pip install -e ".[chexpert]"               # Redivis client; it asks you to sign in once in the browser
pneumo prepare chexpert                    # one image per patient: 27 GB instead of 471 GB, resumable
pneumo evaluate runs/* --source chexpert
pneumo train configs/physionet/multi4_convnext_tiny.yaml   # optional: the 4-site model (≈25 min, needs VinDr-PCXR too)
pneumo prepare chexpert --chexpert-hard-negatives 10000   # optional: +9,993 look-alike negatives, training only (35 GB)
pneumo train configs/physionet/multi4_hardneg_convnext_tiny.yaml         # look-alike experiment (≈35 min)
pneumo train configs/physionet/multi4_hardneg_ratio_convnext_tiny.yaml   # same, pneumonia ratio kept (≈25 min)
```

Without them, every command simply skips these test sets.
`python scripts/site_calibration_experiment.py` reruns the recalibration simulation for the
prepared hospitals; its docstring lists the predictions it needs first.

## Project structure

```
├── app/
│   ├── api.py               FastAPI service (ONNX Runtime, no PyTorch)
│   ├── web.py               web demo backend: analysis + Grad-CAM endpoint
│   ├── static/              viewer UI (HTML, CSS, JS), in-browser ONNX engine, site-calibration.js
│   └── examples/            three held-out test images (with attribution)
├── configs/                 one YAML per experiment; physionet/ = experiments needing VinDr-PCXR (multi4: also CheXpert)
├── deploy/huggingface/      cards for the static Space, the model repo and a Docker Space
├── docs/DATASETS.md         sources, licenses, splits, data-quality findings
├── models/                  released model: model.onnx, model.pt, model_meta.json
├── reports/                 generated results.md, results.json and figures
├── src/pneumonia_cxr/
│   ├── data/                download, PhysioNet import, Kermany / RSNA / VinDr-PCXR / CheXpert preparation, splits
│   ├── models.py            model zoo with built-in input normalisation
│   ├── train.py             training loop, calibration, threshold selection
│   ├── evaluate.py          test metrics, bootstrap CIs, subgroups
│   ├── metrics.py           metrics, ECE, temperature scaling
│   ├── gradcam.py           Grad-CAM and localisation scores
│   ├── explain.py           pointing game vs radiologist boxes, figures
│   ├── export.py            ONNX export with parity check
│   ├── compare.py           pre-registered paired comparison of a new run with a frozen model
│   ├── inference.py         torch-free ONNX predictor (optionally with a site profile)
│   ├── site_calibration.py  local validation kit behind `pneumo calibrate`
│   ├── report.py            tables and figures
│   └── cli.py               `pneumo` command line
├── scripts/                 reproduce.sh, deploy_space.py, site_calibration_experiment.py,
│                            browser gates for a demo model (check_browser_model.py, time_browser_demo.mjs,
│                            summarise_browser_check.py)
├── tests/                   pytest suite (data import, splits, metrics, models, Grad-CAM, ONNX, API, web demo, report)
├── Dockerfile
└── pyproject.toml
```

## Limitations

* Two training sources are a narrow view of real-world variation (scanners, protocols,
  populations). The unseen hospitals show the cost: AUROC 0.746 on Vietnamese children, 0.763 on
  Stanford adults, 0.779 on Spanish adults, 0.829 on Turkish children and 0.941 on Turkish adults,
  with thresholds that do not transfer (sensitivity 0.07, 0.40, 0.18, 0.34 and 0.50). Local
  training data and a per-site threshold recover much of it (0.833 in Vietnam, 0.842 at Stanford),
  and local recalibration restores the target sensitivity at both, which is the argument for
  validating and tuning at every new site. In Spain, 500 local X-rays bring the released model to a
  median sensitivity of 0.88 (target 0.90) at a specificity of 0.41; in Turkey (local samples drawn
  from the case-control test set) to 0.91 for children and 0.89 for adults, at a specificity of
  0.53 and 0.86.
* PadChest labels were coded by physicians from the radiology reports, not read from the images,
  and RAD-DINO's pre-training saw PadChest's images (not its labels).
* FORA labels were extracted by a language model from machine-translated reports, and its
  radiologists rarely wrote "pneumonia", so some pneumonia sits among the negatives. Its test set
  is case-control: every patient whose report named pneumonia and 4,000 others per age group.
* VinDr-PCXR has no patient identifiers, so its CIs are image-level, and each image was read by
  one radiologist.
* CheXpert labels were extracted from radiology reports by an automatic labeller (CheXbert), not
  read from the images, and its test set (one image per patient) is enriched to 38 % pneumonia.
* Kermany labels are image-level diagnoses from two physicians; RSNA labels mark *lung opacity
  suggestive of pneumonia*, not confirmed pneumonia. The two label definitions differ.
* AP views and portable markers correlate with disease in RSNA; the model may partly use such
  acquisition cues (see the view subgroup table).
* Grad-CAM shows where evidence is located, not why; a good pointing-game score does not
  prove clinically correct reasoning.

## Acknowledgements and citations

Kermany et al., Cell 2018 and Mendeley Data V2 (CC BY 4.0); NIH Clinical Center ChestX-ray14
(Wang et al., CVPR 2017); RSNA-STR Pneumonia Detection Challenge annotations (Shih et al.,
Radiology: AI 2019); VinDr-PCXR (Pham, Tran & Nguyen, PhysioNet 2022) and PhysioNet; CheXpert
(Irvin et al., AAAI 2019), CheXpert Plus (Chambon et al., 2024) and the CheXbert labeller (Smit
et al., EMNLP 2020), via Stanford AIMI; PadChest (Bustos et al., Medical Image Analysis 2020),
via BIMCV; FORA (Er et al., arXiv 2026), via Hugging Face; TorchXRayVision (Cohen et al., MIDL 2022); RAD-DINO (Pérez-García et al., Nature
Machine Intelligence 2025). Full references in [docs/DATASETS.md](docs/DATASETS.md).

## License

Code: MIT © 2020–2026 Emir Mutlu. Datasets keep their own licenses; model weights are released
for research and education only.
