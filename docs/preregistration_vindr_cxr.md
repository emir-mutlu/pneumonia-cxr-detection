# Pre-registration: one-time external test on VinDr-CXR

**Registered:** 5 December 2026, before the data were downloaded. On that date this project's
PhysioNet account had no access to VinDr-CXR (it needs credentialing and CITI training), so no
image, label or prediction of this test set had been seen.
**Status:** not opened; postponed on 10 December 2026 (see [Deviations](#deviations)). The
project's lock box is now the [PadChest test](preregistration_padchest.md).
**Machine-readable plan:** [`configs/lockbox/vindr_cxr.yaml`](../configs/lockbox/vindr_cxr.yaml),
run by `pneumo lockbox` ([`src/pneumonia_cxr/lockbox.py`](../src/pneumonia_cxr/lockbox.py)).

This is a "lock box" test: the test set is opened once, and the questions, statistics and
decisions are fixed here before anyone sees it. Any change to this plan before opening is listed
under [Deviations](#deviations) with its date and reason.

## Why this test

1. **The four test sets are worn out.** More than ten decisions were made while looking at the
   same four test sets (Kermany, RSNA, VinDr-PCXR, CheXpert). Each decision was honest on its own
   (a rule set in advance, validation data, a paired confidence interval). But choosing the
   best-looking of many candidates makes that candidate's numbers slightly optimistic. The last
   two steps (448 px input, VinDr-PCXR fine-tune) were accepted by looking at the VinDr-PCXR test
   set, so the numbers there are the most likely to be inflated.
2. **The best model has no external test.** The best model learnt from all four hospitals. The
   project's main claim, "it works at a hospital it has never seen", was measured only for the
   released model (VinDr-PCXR AUROC 0.746, CheXpert 0.763). The best model's 0.851 and 0.875
   were measured on other patients of hospitals it trained on. The two sets of numbers are not
   comparable, and how the best model does at a new hospital is unknown.
3. **The gains have become small.** The last steps added between +0.001 and +0.007 AUROC, the
   same size as the measurement's own uncertainty. More tuning now risks fitting the test sets
   rather than improving the model.
4. **The write-up needs this number.** Whatever the README calls the "best model" should come
   with an honest external result.

## Data

**VinDr-CXR v1.0.0**, PhysioNet (credentialed access), **test split only**: 3,000 adult
postero-anterior chest X-rays from Hospital 108 and Hanoi Medical University Hospital, each
labelled by the consensus of five radiologists (three readers, then two senior reviewers). The
dataset paper reports 246 images with pneumonia; `pneumo prepare vindr_cxr` confirms the count.
The 15,000-image training split is not downloaded.

* **Label.** Positive: the global label `Pneumonia` (the radiologists' impression). Negative:
  every other image. Negatives are further split into `no_finding` (only `No finding` marked)
  and `other` (tuberculosis, lung tumour, COPD, effusion, ...), as for VinDr-PCXR.
* **Why it is a clean test.**
  * It is in no training set of this project, and no decision has used it.
  * It is not in RAD-DINO's pre-training data (MIMIC-CXR, CheXpert, NIH ChestX-ray, PadChest,
    BRAX), unlike CheXpert and RSNA (NIH images), which are therefore not clean tests for RAD-DINO.
  * It comes from two hospitals none of the models has seen.
* **Caveat: close to a training site.** VinDr-CXR and VinDr-PCXR come from the same country and
  the same data team (VinBigData), with the same labelling platform and de-identification
  pipeline. VinDr-PCXR is a training site of three of the four models (not of the released
  one). If those models do well here, part of the gain may come from similar scanners and
  processing in Vietnam rather than from generality. This test cannot separate the two; the
  write-up will say so, and the primary comparison should be read with this in mind, as it
  favours the models trained on VinDr-PCXR.
* **Preprocessing** is identical to every other hospital: stored DICOM window, MONOCHROME1
  inverted, 8 bit, 256 px cache, then each model's input size. Files that cannot be decoded are
  excluded if they are at most 1 % of the test set (the count is reported); above that,
  preparation stops and the decoder is fixed first. No model output is involved in this step.
* **Data rules.** Everything runs locally. Only aggregate results are reported or committed.
  No image, label row or prediction row leaves the computer or enters the repository or demo.

## Models (frozen)

The SHA-256 of every checkpoint is in the plan file; `pneumo lockbox` refuses to run if any
model differs from it. No model is changed in any way before or after the test.

| Key | Run | Backbone | Trained on | Known test AUROC (VinDr-PCXR / CheXpert) |
|---|---|---|---|---|
| `released` | `multi_convnext_tiny` | ConvNeXt-Tiny, 224 px | Kermany, RSNA | 0.746 / 0.763 (both external) |
| `convnext_4site` | `multi4_convnext_tiny` | ConvNeXt-Tiny, 224 px | all four | 0.817 / 0.842 (both in-distribution) |
| `raddino_448` | `multi4_rad_dino_448` | RAD-DINO, 448 px | all four | 0.844 / 0.875 (both in-distribution) |
| `best` | `vindr_from_multi4_rad_dino_448` | RAD-DINO, 448 px | all four, then VinDr-PCXR only | 0.851 / 0.875 (both in-distribution) |

Each model keeps its own temperature and global decision threshold, both chosen on the
validation data of its training hospitals. VinDr-CXR is a new hospital for all four, so all
four use their global threshold (no per-hospital threshold).

## Questions

All comparisons are paired AUROC differences (a − b) on the same 3,000 images.

| Name | a − b | Question |
|---|---|---|
| **Primary** | `best` − `released` | Is the best model better than the released model at a new hospital? |
| Secondary 1 | `raddino_448` − `convnext_4site` | Does RAD-DINO's advantage over ConvNeXt hold at a new hospital? (Same four hospitals, same recipe, different backbone.) |
| Secondary 2 | `best` − `raddino_448` | Does adapting the model to a children's hospital hurt it on adults? |
| Conditional | `raddino_448` − `released` | Used only by rule R2, to choose the model for adult hospitals. |

**Statistics.** Image-level paired bootstrap (VinDr-CXR has no patient identifiers), 2,000
resamples, seed 20261205, percentile 95 % CI. A comparison is **better** if its CI lies above 0,
**worse** if below 0, and otherwise **no detectable difference**. There is no correction for
multiple comparisons: the primary question is the confirmatory one, and the secondary ones are
read with that in mind.

**Precision expected.** With about 246 positives, one model's AUROC has a 95 % CI of about
±0.027. For paired differences, the spread of each pair on the existing VinDr-PCXR and CheXpert
test sets, scaled to 246 positives, gives these smallest differences detected with 80 % power:

| Comparison | Smallest reliably detected difference |
|---|---|
| `best` − `released` | about 0.04 |
| `raddino_448` − `convnext_4site` | about 0.03 |
| `best` − `raddino_448` | about 0.005 |

So the test can show a large gain of the best model over the released one, but a true gain
below about 0.04 may come out as "no detectable difference". That is a limit of a 3,000-image
test set, not evidence of no gain, and it will be reported that way.

## Additional measurements (descriptive; no decision depends on them)

For each of the four models:

1. AUROC of pneumonia against `no_finding` images only.
2. Sensitivity, specificity, PPV and NPV at the model's global threshold, i.e. what a new
   hospital gets with no local adjustment.
3. **Local calibration with the hospital's own labels**, simulated as the demo's calibration
   panel does it. A random sample of 200 or 500 images plays the hospital's labelled set; Platt
   scaling and a threshold for 90 % sensitivity are fitted on it and measured on the remaining
   images, against the global threshold on the same images. 200 repeats per size, seed 20261205.
   Reported as medians with 2.5–97.5 percentiles, plus the share of repeats that reach 90 %
   sensitivity.
4. **Calibration error (ECE)** with the model's own temperature; after local Platt scaling (from
   item 3); and with a temperature fitted on the test set itself, as an upper bound only.
5. Subgroups with at least 10 positives and 10 negatives: sex, age band (<40, 40–59, 60+), pixel
   polarity, and manufacturer if the DICOM tag was kept.
6. Look-alike negatives: AUROC of pneumonia against the negatives carrying each other label
   (at least 20 of each), to see which findings cause false alarms.

## Decisions

Fixed now, applied by `lockbox.decide`. Every rule that fires is reported.

| Rule | When | Meaning | Action |
|---|---|---|---|
| R1 | Primary **better** and Secondary 2 **not worse** | The improvements carry over to a new hospital | Adopt `best` as the final model and write it up. |
| R2 | Secondary 2 **worse** | The children's-hospital adaptation over-specialised the model | For new adult hospitals recommend `raddino_448` if the conditional comparison is **better**, otherwise the released model; use `best` only for children's hospitals. |
| R3 | Secondary 1 **not better** | RAD-DINO's gain was specific to the training hospitals | Reconsider the release plan; the 4-hospital ConvNeXt stays a candidate. |
| R4 | Primary **not better** | The improvements are not shown at a new hospital | The README reports the gains only for the training hospitals and makes no "better at new hospitals" claim. |

**What will not be done**

* No model is retrained, fine-tuned, recalibrated or re-thresholded because of these results.
* No other run is picked afterwards as "the best" from VinDr-CXR numbers. Other runs may be
  scored later only as clearly labelled exploratory results, never for a decision.
* The test set is opened once. Afterwards VinDr-CXR counts as used: any later decision informed
  by it is no longer external, and a new hold-out would be needed for the next claim.

## Procedure

1. **Access (the account owner).** PhysioNet credentialing, the CITI "Data or Specimens Only
   Research" course, and the VinDr-CXR data use agreement.
2. **Download only the test images and labels** with the official client, which checks every
   file's SHA-256:
   `physionet download vindr-cxr --version 1.0.0 --include "test/*" --include "annotations/*" --include SHA256SUMS.txt --jobs 8 --output data/raw/vindr-cxr`
   (preview first with `--dry-run`).
3. `pneumo prepare vindr_cxr`: decode and cache the images. It prints only counts.
4. `pneumo lockbox configs/lockbox/vindr_cxr.yaml`. The command refuses to run if:
   * `reports/lockbox_vindr_cxr.json` exists (the box was opened);
   * any model already has VinDr-CXR predictions (the box was opened another way);
   * any checkpoint's SHA-256 differs from the plan;
   * `src/`, `configs/lockbox/` or `docs/` has uncommitted changes.

   It records the commit, the time of opening and the plan's hash in the result.
5. Commit `reports/lockbox_vindr_cxr.json` and `.md` (aggregate only) and mark this document
   opened. Write the README section from those files, whatever they show.

Code safeguards: `vindr_cxr` is listed in `paths.HOLDOUT_SOURCES`. Training configs that name it
are refused, and `pneumo evaluate` cannot score it; only `pneumo lockbox` can.

## Deviations

* **10 December 2026: postponed, not opened.** PhysioNet credentialing for a student needs
  their supervisor as a reference, and no supervisor could be arranged. No VinDr-CXR file was
  downloaded and the plan above is unchanged. The same four frozen models are tested instead
  on PadChest, pre-registered the same day in [preregistration_padchest.md](preregistration_padchest.md).
  If access is obtained later, this test can still be opened as written, as a second
  external test; its rules stay as registered here, whatever PadChest shows.
