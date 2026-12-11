# Pre-registration: RAD-DINO 448 trained on public data only, as a candidate for the demo

**Registered:** 11 December 2026, before training. No model of this recipe had been trained and no
prediction of it existed.
**Status:** registered; not yet trained.
**Machine-readable plan:** [`configs/compare/public_rad_dino.yaml`](../configs/compare/public_rad_dino.yaml),
run by `pneumo compare` ([`src/pneumonia_cxr/compare.py`](../src/pneumonia_cxr/compare.py)); the
training recipe is [`configs/multi_rad_dino_448.yaml`](../configs/multi_rad_dino_448.yaml).

## Why

The browser demo serves the released model, a ConvNeXt-Tiny trained on the two public hospitals
(Kermany, RSNA). Every better model of this project learnt from restricted data (VinDr-PCXR,
CheXpert), so it cannot be published. The best of them, RAD-DINO fine-tuned at 448 px on all four
hospitals, beat the 4-hospital ConvNeXt on every test set and again in the PadChest lock box. This
plan asks whether RAD-DINO trained on the **same two public hospitals as the released model** is
good enough, and light enough, to replace the demo's ConvNeXt. The question has two parts, and the
model is adopted only if both are answered yes:

* **Accuracy (rule A):** paired against the released model on the four test sets.
* **Browser feasibility (rule B):** download size, speed in the visitor's browser, and agreement
  between the browser model and the evaluated PyTorch model.

## Licence check

`microsoft/rad-dino` on Hugging Face, checked on 11 December 2026 at revision
`110cbc18d5133582e320b43d53bf5c44e410c936` (last changed 12 May 2026). The local Hugging Face cache
holds the same revision, so the weights used here are the ones checked.

* The repository's `LICENSE` file is the **MIT licence** (Copyright (c) Microsoft Corporation). The
  card's metadata says `license_name: mit` and its text says the model is shared for research
  purposes only and is not meant for clinical practice. (Older revisions of the card named a
  research-only Microsoft licence; the current one is MIT.)
* MIT allows modifying and redistributing the weights, so a fine-tuned model may be shared, provided
  the copyright and permission notice goes with it. The demo already says it is for research and
  education and not a medical device, which matches the card.
* RAD-DINO was pre-trained without labels on 882,775 images from MIMIC-CXR, CheXpert, NIH-CXR,
  PadChest and BRAX. That data was Microsoft's to use; this project adds only Kermany and RSNA, the
  same public data as the released model. No restricted data enters the candidate.

## Candidate and comparator

| | Candidate `multi_rad_dino_448` | Comparator `multi_convnext_tiny` (released, frozen) |
|---|---|---|
| Backbone | RAD-DINO ViT-B/14, 86.3 M parameters | ConvNeXt-Tiny (ImageNet-22k), 27.8 M parameters |
| Input | 448 px (32 × 32 patches; upsampled from the 256 px cache) | 224 px |
| Head | mean of the patch tokens → LayerNorm → linear | the same form |
| Trained on | Kermany + RSNA (train splits) | Kermany + RSNA (train splits) |
| Recipe | AdamW, lr 5e-5, layer decay 0.75, weight decay 0.05, drop path 0.1, batch 32, up to 10 epochs, early stopping on mean validation AUROC (patience 3), bf16, gradient checkpointing, seed 42 | as released |
| Checkpoint | SHA-256 recorded by `pneumo compare` | SHA-256 `98681809…79f1a` (checked by `pneumo compare`) |

The recipe is the one that worked for the 4-hospital RAD-DINO 448 (`configs/physionet/multi4_rad_dino_448.yaml`),
with only the two public sources. Temperature, the global threshold and one threshold per training
hospital are chosen on validation data by the training code, as for every run. Expected training
time: about 26 minutes per epoch (24,928 images, 779 steps at about 1.9 s; the 4-hospital run took
37 minutes for 37,149 images), so 2.5 to 4.5 hours.

## Test sets

The four test sets of `pneumo evaluate`, scored once by the candidate.

| Test set | Images (pneumonia) | Patients | Role | Seen by RAD-DINO in pre-training |
|---|---|---|---|---|
| Kermany (Guangzhou, children) | 624 (390) | 427 | training hospital | no |
| RSNA (NIH ChestX-ray14 images) | 6,133 (1,548) | 2,446 | training hospital | **yes §**, through NIH ChestX-ray14 |
| VinDr-PCXR (Hanoi, children) | 1,397 (170) | 1,397 | external, clean | no |
| CheXpert (Stanford, adults) | 1,615 (616) | 1,615 | external | **yes §**, images without labels |

**Never scored:** PadChest, whose lock box was opened once on 11 December 2026 and is spent, and
VinDr-CXR, an unopened lock box. Both are in `paths.HOLDOUT_SOURCES`, so training refuses them and
`pneumo evaluate` cannot score them; `pneumo compare` also refuses a candidate that has any
predictions for them. The candidate therefore has no PadChest result and will never get one.

## Priors (written before training)

1. **Frozen probe, same two hospitals** (logistic regression on frozen RAD-DINO features,
   3 December 2026): VinDr-PCXR 0.790 at 224 px and 0.804 at 448 px, against 0.746 for the released
   ConvNeXt; CheXpert 0.713 against 0.763. Expected direction: **better on VinDr-PCXR, possibly
   worse on CheXpert.**
2. **Same recipe, four hospitals:** fine-tuned RAD-DINO 448 beat the 4-hospital ConvNeXt by +0.002
   (Kermany, no detectable difference), +0.015 (RSNA), +0.028 (VinDr-PCXR) and +0.033 (CheXpert), and
   by +0.039 in the PadChest lock box. Fine-tuning beat the frozen probe on CheXpert (0.875 against
   0.837) and matched it on VinDr-PCXR (0.844 against 0.842). Those models learnt from the
   restricted hospitals, so this shows what the backbone can do, not what the public-only candidate
   will do.
3. **Kermany** is saturated (0.990): expect no detectable difference. **RSNA:** expect a small gain
   (+0.005 to +0.015), but RAD-DINO had seen these images.
4. **Noise:** a single seed. RAD-DINO's retraining SD (224 px, four hospitals, three seeds): Kermany
   0.0001, RSNA 0.0011, VinDr-PCXR 0.0025, CheXpert 0.0023; the ConvNeXt's is unmeasured. The paired
   bootstrap CIs below are wider than this retraining noise.
5. **Overall:** I expect rule A to pass with a probability of about one half. The likeliest pass is
   through VinDr-PCXR; the likeliest failure is CheXpert getting worse.
6. **Browser:** at 448 px the ViT has 1,024 patch tokens and needs about 107 GMACs per image, about
   24 times ConvNeXt-Tiny at 224 px (4.5 GMACs). The released model takes about 0.4 s per image in
   the demo (single-threaded WASM), so expect roughly 4 to 10 s per image: **gate B2 will probably
   fail.** The fp16-stored ONNX should be about 173 MB (released: 57 MB), within gate B1.

## Statistics

Per test set, AUROC(candidate) − AUROC(released) on the same images, with a **patient-clustered
paired bootstrap** (a drawn patient brings all of their images), 2,000 resamples, seed 20261211,
percentile 95 % CI. Verdict: **better** if the CI lies above 0, **worse** if below 0, otherwise **no
detectable difference**. There is no correction for multiple comparisons. With four test sets, the
chance that at least one shows "better" by chance when nothing differs is up to about 10 %;
requiring the gain on one of the two unseen test sets (rule A) lowers it to about 5 %.

**Precision expected.** Scaling from the paired spreads of the 4-hospital RAD-DINO against the
4-hospital ConvNeXt (recomputed with this code, which reproduced the earlier CIs), the smallest
differences detected with 80 % power are about 0.005 (Kermany), 0.008 (RSNA), 0.033 (VinDr-PCXR)
and 0.020 (CheXpert). A smaller true difference may come out as "no detectable difference"; that
is a limit of the test sets and will be reported that way.

## Decision rules

**Rule A (accuracy):** the candidate is **better** on at least one test set, **worse** on none, and
at least one of the "better" test sets is one whose images RAD-DINO did not see in pre-training
(Kermany or VinDr-PCXR). This is the project's rule ("better somewhere, worse nowhere") with one
addition: a gain only on RSNA or CheXpert could come from having seen those very images in
pre-training, so it cannot carry the decision alone.

**Rule B (browser gates), all must pass:**

| Gate | Measurement | Passes if |
|---|---|---|
| B1 size | `pneumo export-browser`: fp16-stored ONNX with the probability and closed-form Grad-CAM outputs | ≤ 200 MB |
| B2 speed | median analysis time per image in the local static build of the demo (`BrowserEngine.analyse`: Pillow-identical resize, ONNX Runtime Web, single-threaded WASM as the Space is served today, heat map included), on the same 50 public RSNA **validation** images for both models, in the same browser session, after one warm-up image | ≤ 5 × the released model's median |
| B3 agreement | all public validation images (Kermany 750, RSNA 3,105): the browser ONNX run by ONNX Runtime on the serving pipeline (`preprocess_for_model`) against the PyTorch scores of the evaluation pipeline (`pneumo evaluate`'s transforms, bf16 autocast) | AUROC differs by ≤ 0.002 on each validation set, and the decision at the global threshold is the same for ≥ 99.5 % of images |
| B4 heat map | closed-form Grad-CAM against autograd Grad-CAM (the export's own assertion) | max difference ≤ 1e-4 |

No test image is used for the browser check.

**Decision:**

| Rule A | Rule B | Then |
|---|---|---|
| passed | all gates pass | Recommend switching the demo to the candidate. The switch itself (a new model repository, RAD-DINO's MIT notice, README, model card and Hugging Face cards, and calibration profiles reset because they are tied to the model) waits for the account owner's explicit yes. |
| passed | a gate fails | Do not switch now. Report which gate failed and what could fix it (for example multi-threaded WASM through cross-origin isolation, WebGPU, or distilling the candidate into a ConvNeXt); each needs its own check. |
| not passed | any | Keep the ConvNeXt; report the result as a negative result. |

## Additional measurements (descriptive; no decision depends on them)

* The candidate against the same recipe trained on all four hospitals (`multi4_rad_dino_448`):
  what the restricted hospitals add.
* `pneumo evaluate`'s per-test-set metrics: sensitivity and specificity at the thresholds, subgroups,
  calibration error, and the look-alike negatives on CheXpert.
* Grad-CAM pointing game against the RSNA radiologists' boxes (`pneumo explain`; released model
  0.765), since the demo shows the heat map.
* Validation AUROC by epoch, training time, and ONNX Runtime latency on the CPU in Python.
* If it can be set up locally: the browser time with four WASM threads under cross-origin isolation
  (a header change the Space could adopt), for both models.

## What will not be done

* No second seed, other hyperparameters, longer training or threshold changes to rescue a rule that
  fails. Any later variant gets its own pre-registration and is reported as a new attempt.
* No scoring on PadChest or VinDr-CXR, now or later.
* No push and no deployment without the account owner's explicit yes, whatever the result.
* If training crashes or is interrupted, it is restarted with the same config and noted under
  Deviations.

## Procedure

1. Commit this document, both config files and `pneumo compare` before training.
2. `pneumo train configs/multi_rad_dino_448.yaml`.
3. `pneumo evaluate runs/multi_rad_dino_448` (the four test sets above).
4. `pneumo compare configs/compare/public_rad_dino.yaml`, which writes
   `reports/compare_public_rad_dino.json` and `.md` (aggregates only).
5. Browser check (gates B1 to B4) on validation images and the local static build.
6. Write up the result, whatever it shows, and commit it. Deploy nothing.

## Deviations

None so far.
