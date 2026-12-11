# Pre-registration: one-time external test on PadChest

**Registered:** 10 December 2026, before any PadChest file was downloaded. Access was granted that
day through the BIMCV request form; only the list of file names and sizes on the download server
had been seen. No image, label or prediction of this test set had been seen.
**Status:** opened once, on 10 December 2026 at 23:48 UTC (commit 1dc4122). Result:
[reports/lockbox_padchest.md](../reports/lockbox_padchest.md); rule R2 fired. The README text is
section 7 of the [README](../README.md), filled in from
[lockbox_padchest_drafts.md](lockbox_padchest_drafts.md).
**Machine-readable plan:** [`configs/lockbox/padchest.yaml`](../configs/lockbox/padchest.yaml),
run by `pneumo lockbox` ([`src/pneumonia_cxr/lockbox.py`](../src/pneumonia_cxr/lockbox.py)); the
selection rules are code in [`src/pneumonia_cxr/data/padchest.py`](../src/pneumonia_cxr/data/padchest.py).

This replaces the [VinDr-CXR pre-registration](preregistration_vindr_cxr.md) as the project's
lock box. That test needs PhysioNet credentialing, and credentialing a student needs their
supervisor as a reference, which could not be arranged. The VinDr-CXR test stays registered and
unopened (see its Deviations section). The reasons for a lock box are the same and are not
repeated here: the four test sets are worn out by more than ten decisions, the best model has no
external result, and the last gains were as small as the measurement's own uncertainty.

## Data

**PadChest** (BIMCV; Bustos et al., *Medical Image Analysis* 2020): over 160,000 chest X-rays
of about 67,000 patients, reported at Hospital San Juan, Alicante, Spain, from 2009 to 2017. The
radiologists' reports were turned into labels (174 findings, 19 diagnoses); 27 % of the reports by
trained physicians and the rest by a neural-network labeller. The images are 16-bit PNGs in 52 zip
archives, about 1 TB in total.

* **Test population**, all fixed now and applied by `data.padchest.candidate_images`:
  * reports labelled by physicians (`MethodLabel == "Physician"`); the network's labels are not used;
  * frontal views (`Projection` PA, AP or AP_horizontal);
  * patients aged 18 or over at the study (study year minus birth year), so that "does the
    children's adaptation hurt adults" keeps its meaning;
  * at least one label, no `exclude` label, and not only `unchanged` (a report that says only
    "no change" does not say whether there is pneumonia);
  * **one image per patient**, drawn at random (seed 20261210), so that images are independent
    and the image-level bootstrap is valid.
* **Label.** Positive: the labels include `pneumonia` or `atypical pneumonia`. Negative: every
  other image, split into `no_finding` (the only label is `normal`) and `other` (any other finding).
* **Which archives.** Downloading all 1 TB is not practical. The archives are put in a random order
  (seed 20261211; it depends only on the archive numbers, not on the labels) and taken until the
  selected images contain at least **400 pneumonia cases**; every selected image in those archives
  is used. If all archives together hold fewer than 400, all are used; below 200 the test is called
  off. `pneumo padchest-select` reads only the labels file and prints the archive list and counts.
* **Why it is a fair test.** No model of this project was trained or tuned on PadChest, and no
  decision has used it. It is a new hospital, a new country and a new time period for all four
  models, and its pneumonia cases are ordinary (2009–2017, before COVID-19).
* **Caveat 1: RAD-DINO saw these images.** RAD-DINO was pre-trained without labels on a mix of
  public chest X-rays that includes PadChest (as it includes CheXpert and the NIH images behind
  RSNA). It never saw PadChest's labels, and our fine-tuning never saw PadChest, but familiarity
  with these images may favour the two RAD-DINO models. Comparisons that involve a RAD-DINO model
  are therefore read as an upper bound of its advantage. The comparison between the two ConvNeXt
  models is free of this, and is added for that reason.
* **Caveat 2: report-based labels.** Labels come from one radiologist's report, coded by
  physicians, not from a panel looking at the image. Some label noise is expected, as in CheXpert
  and RSNA; it lowers every model's AUROC and blurs differences, it does not favour one model.
* **Preprocessing** is the project's rule for 16-bit images: min-max to 8 bit, MONOCHROME1
  inverted (from the DICOM tag kept in the labels file), 256 px cache, then each model's input
  size. Unreadable files are excluded if they are at most 1 % of the selected images (the count is
  reported); above that, preparation stops. No model output is involved in this step.
* **Decoder checks before opening**, both without labels or models:
  1. median brightness of the MONOCHROME1 images and of the MONOCHROME2 images after decoding
     must differ by at most 0.15; a larger gap means the inversion rule is wrong and preparation
     stops;
  2. the account owner looks locally at a sheet of 24 random decoded images (no labels) and
     confirms they are upright chest X-rays with bone bright.
  A failed check is fixed and recorded under Deviations before the box is opened.
* **Data rules.** Everything runs locally. Only aggregate results are reported or committed. No
  image, label row, report or prediction row, and not the download link, leaves the computer or
  enters the repository or demo (PadChest Research Use Agreement: research use only, no
  redistribution, no sharing of the link).

## Models (frozen)

The same four checkpoints as the VinDr-CXR plan, with the same SHA-256 (in the plan file;
`pneumo lockbox` refuses to run if any model differs). No model is changed before or after.

| Key | Run | Backbone | Trained on | Saw PadChest images in pre-training |
|---|---|---|---|---|
| `released` | `multi_convnext_tiny` | ConvNeXt-Tiny, 224 px | Kermany, RSNA | no |
| `convnext_4site` | `multi4_convnext_tiny` | ConvNeXt-Tiny, 224 px | all four | no |
| `raddino_448` | `multi4_rad_dino_448` | RAD-DINO, 448 px | all four | yes, without labels |
| `best` | `vindr_from_multi4_rad_dino_448` | RAD-DINO, 448 px | all four, then VinDr-PCXR only | yes, without labels |

Each model keeps its own temperature and global decision threshold, chosen on the validation data
of its training hospitals; PadChest is a new hospital for all four.

## Questions

All comparisons are paired AUROC differences (a − b) on the same images.

| Name | a − b | Question |
|---|---|---|
| **Primary** | `best` − `released` | Is the best model better than the released model at a new hospital? |
| Secondary 1 | `raddino_448` − `convnext_4site` | Does RAD-DINO's advantage over ConvNeXt hold at a new hospital? |
| Secondary 2 | `best` − `raddino_448` | Does adapting the model to a children's hospital hurt it on adults? |
| Conditional | `raddino_448` − `released` | Used only by rule R2. |
| Descriptive | `convnext_4site` − `released` | Do the two added hospitals help at a new hospital? Neither model saw PadChest in any form. No rule uses it. |

**Statistics.** Image-level paired bootstrap (one image per patient), 2,000 resamples, seed
20261210, percentile 95 % CI. A comparison is **better** if its CI lies above 0, **worse** if below
0, and otherwise **no detectable difference**. No correction for multiple comparisons: the primary
question is the confirmatory one.

**Precision expected.** With at least 400 positives one model's AUROC has a 95 % CI of about
±0.02. Scaling the paired spreads measured on the existing test sets (as in the VinDr-CXR plan) to
400 positives, the smallest differences detected with 80 % power are about **0.03** for
`best` − `released`, **0.025** for `raddino_448` − `convnext_4site` and **0.004** for
`best` − `raddino_448`. A true gain below these may come out as "no detectable difference"; that
is a limit of the test, not evidence of no gain, and will be reported that way.

## Additional measurements (descriptive; no decision depends on them)

For each model: AUROC of pneumonia against `no_finding` images only; sensitivity, specificity, PPV
and NPV at the model's global threshold; simulated local calibration with 200 or 500 of the
hospital's own labelled images (Platt scaling and a threshold for 90 % sensitivity, 200 repeats,
seed 20261210), as in the demo's calibration panel; calibration error with the model's own
temperature, after local Platt scaling, and with a temperature fitted on the test set (upper bound
only); subgroups with at least 10 positives and 10 negatives by sex, age band (<40, 40–59, 60+),
stored polarity and manufacturer; and look-alike negatives: AUROC of pneumonia against the
negatives carrying each other label, for labels with at least 50 such negatives.

## Decisions

The same rules as the VinDr-CXR plan, applied by `lockbox.decide`. Every rule that fires is reported.

| Rule | When | Action |
|---|---|---|
| R1 | Primary **better** and Secondary 2 **not worse** | Adopt `best` as the final model and write it up. |
| R2 | Secondary 2 **worse** | For new adult hospitals recommend `raddino_448` if the conditional comparison is **better**, otherwise the released model; use `best` only for children's hospitals. |
| R3 | Secondary 1 **not better** | RAD-DINO's advantage is not confirmed; reconsider the release plan (the 4-hospital ConvNeXt stays a candidate). |
| R4 | Primary **not better** | The README reports the gains only for the training hospitals and makes no "better at new hospitals" claim. |

Because of caveat 1, whenever R1 fires the write-up says that RAD-DINO had seen PadChest's
images, and reports the descriptive ConvNeXt comparison beside it.

**What will not be done:** no model is retrained, fine-tuned, recalibrated or re-thresholded
because of these results; no other run is picked afterwards as "the best" from PadChest numbers
(others may be scored later only as clearly labelled exploratory results); the test set is opened
once, and PadChest then counts as used for any later decision.

## Procedure

1. Download only `PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz` into `data/raw/padchest/`.
2. `pneumo padchest-select`: the archives to download and the counts (labels only).
3. Download those archives into `data/raw/padchest/`. `pneumo prepare padchest` caches each archive
   it finds (an archive may be deleted once cached) and, when all are cached, builds the test set,
   runs decoder check 1 and writes the contact sheet for check 2. It prints only counts.
4. `pneumo lockbox configs/lockbox/padchest.yaml`, which refuses to run if the box was opened, if
   any model already has PadChest predictions, if any checkpoint differs from the plan, or if
   `src/`, `configs/lockbox/` or `docs/` has uncommitted changes. It records the commit, the time of
   opening and the plan's hash.
5. Commit `reports/lockbox_padchest.json` and `.md` (aggregate only), mark this document opened, and
   write the README section from those files, whatever they show, using the texts fixed in advance in
   [lockbox_padchest_drafts.md](lockbox_padchest_drafts.md).

Code safeguards: `padchest` is listed in `paths.HOLDOUT_SOURCES`; training configs that name it
are refused, and `pneumo evaluate` cannot score it; only `pneumo lockbox` can.

## Deviations

None so far. Notes from preparation on 11 December 2026, written before opening:

* All eight selected archives were read and no selected image was unreadable (0 of 12,976). The
  test set matches the selection exactly: 12,976 patients, 402 with pneumonia, 4,627 with no
  finding, 7,947 with another finding.
* Every selected image is stored as MONOCHROME2, so decoder check 1 had no MONOCHROME1 group to
  compare against (gap 0.0 by construction) and could not have detected a polarity error. Check 2,
  the contact sheet, is the only polarity check that applies.
* Check 2 passed: the account owner looked at the sheet locally and gave the go-ahead. All 24
  images are upright frontal chest X-rays with bone bright and lungs dark; none is inverted,
  rotated, lateral or blank. A few carry a side marker or black borders from the original image.
