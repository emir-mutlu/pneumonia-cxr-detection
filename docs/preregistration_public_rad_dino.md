# Pre-registration: RAD-DINO 448 trained on public data only, as a candidate for the demo

**Registered:** 11 December 2026, before training. No model of this recipe had been trained and no
prediction of it existed.
**Status:** trained, scored and compared once on 11 December 2026; the result is at the
[end of this document](#result-11-december-2026). Nothing was deployed.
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

None from the registered training, scoring, comparison or gates. Three tools were written during
the procedure, without changing any rule: `scripts/check_browser_model.py` (gates B1, B3 and B4;
committed in `b1848d1` before `pneumo compare` ran),
`scripts/time_browser_demo.mjs` (gate B2) and `scripts/summarise_browser_check.py` (applies the
plan's limits). The plan did not name a browser for gate B2; it was timed in headless Microsoft
Edge, a Chromium browser, because a page in a window that is not in view gets its timers slowed.

## Result (11 December 2026)

**Training.** Once, with the registered recipe and seed. Early stopping after epoch 7; best epoch 4
(validation AUROC Kermany 0.998, RSNA 0.911); 3.1 hours on the laptop's RTX 3060 (6 GB).
Temperature 1.236, global threshold 0.313 (Kermany 0.174, RSNA 0.227).

| Epoch | 1 | 2 | 3 | **4** | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Validation AUROC, Kermany | 0.9963 | 0.9977 | 0.9981 | **0.9975** | 0.9976 | 0.9978 | 0.9977 |
| Validation AUROC, RSNA | 0.9028 | 0.9080 | 0.9082 | **0.9108** | 0.9094 | 0.9059 | 0.9019 |

**Scoring.** `pneumo evaluate` once on the four test sets, then `pneumo compare` once, at commit
`b1848d1`: [reports/compare_public_rad_dino.md](../reports/compare_public_rad_dino.md). The
candidate has no PadChest or VinDr-CXR score.

### Rule A (accuracy): passed

| Test set | Released ConvNeXt-T | Candidate | Difference [95 % CI] | Verdict |
|---|---|---|---|---|
| Kermany | 0.990 | 0.995 | +0.005 [+0.002, +0.010] | better |
| RSNA § | 0.890 | 0.899 | +0.009 [+0.004, +0.014] | better |
| VinDr-PCXR | 0.746 | 0.808 | +0.063 [+0.029, +0.096] | better |
| CheXpert § | 0.763 | 0.802 | +0.039 [+0.026, +0.054] | better |

§ RAD-DINO saw these images, without labels, in its pre-training.

Better on all four test sets and worse on none. Two of the gains are on test sets whose images
RAD-DINO had not seen (Kermany and VinDr-PCXR), so the rule's extra condition holds as well.

### Rule B (browser): not passed

| Gate | Result | Limit | Verdict |
|---|---|---|---|
| B1 size | 174.1 MB (released model 56.5 MB) | ≤ 200 MB | pass |
| B2 speed | median 7.06 s per image against 0.39 s for the released model: **18.0 ×** | ≤ 5 × | **fail** |
| B3 agreement | AUROC difference below 0.00001 on both validation sets; the same decision for 100 % of the 750 Kermany and 99.74 % of the 3,105 RSNA images | ≤ 0.002; ≥ 99.5 % | pass |
| B4 heat map | largest difference 5.4e-7 on 16 validation images (6.4e-7 on the export's random inputs) | ≤ 1e-4 | pass |

Gate B2 was timed in headless Microsoft Edge 158 on the laptop (Windows 11, 16 logical cores), on
the local static builds of both models made by `scripts/check_browser_model.py` and served from
localhost, with ONNX Runtime Web 1.31.1 from jsDelivr in single-threaded WASM (no cross-origin
isolation, as the Space is served today). The released model ran first and then the candidate, in
one browser session, each on the same 50 RSNA validation PNGs (byte-identical) after one warm-up
image. The time is `BrowserEngine.analyse` from call to result: decoding, the Pillow-identical
resize, ONNX Runtime and the heat map. Per image the candidate took 6.8 to 7.9 s and the released
model 0.38 to 0.43 s. For both models the browser's probabilities matched Python's ONNX Runtime
within 5e-7. In B3 the released model, checked the same way, agrees to the same degree (100 % and
99.77 % of decisions). Aggregates:
[reports/browser_check_public_rad_dino.json](../reports/browser_check_public_rad_dino.json).

### Decision: keep the ConvNeXt for now

Rule A passed and gate B2 failed, so the registered table says: **do not switch the demo now.** The
candidate is more accurate on every test set, but in a visitor's browser it takes about 7 s per
X-ray, 18 times as long as the released model.

What could fix it; each needs its own pre-registered check:

* **Four WASM threads.** Measured here as a descriptive extra (below): 2.07 s per image for the
  candidate and 0.13 s for the released model, with a local server sending the cross-origin
  isolation headers. Threads alone do not close the gap: under the same headers the candidate is
  still 16 times slower, and 5.3 times today's single-threaded demo. Hugging Face Spaces can send
  these headers (`custom_headers` in the Space's README), which would speed up the released model
  as well.
* **WebGPU** in ONNX Runtime Web, where the browser has it, with WASM as the fallback.
* **A smaller input.** The same backbone at 224 px has a quarter of the patch tokens (the frozen
  probe reached 0.790 on VinDr-PCXR at 224 px, against 0.804 at 448 px).
* **Distillation** into a ConvNeXt-Tiny that learns the candidate's outputs on the same public
  images: today's browser cost and part of the accuracy gain.

Whichever route is taken, the heat map needs a look first: the candidate's Grad-CAM finds the
radiologists' boxes less often than the released model's (pointing game 0.50 against 0.77, below).

### Priors against the result

1. VinDr-PCXR better: **right** (0.808; the frozen probe had 0.804). CheXpert possibly worse:
   **wrong**. Fine-tuning took CheXpert from the frozen probe's 0.713 to 0.802, above the released
   model's 0.763.
2. Kermany with no detectable difference: **wrong**, +0.005 [+0.002, +0.010]; RSNA +0.005 to
   +0.015: **right**, +0.009.
3. Rule A passing with a probability of about one half: it passed, on all four test sets rather
   than through VinDr-PCXR alone.
4. Browser: 174.1 MB against the expected 173 MB, and 7.1 s per image against the expected 4 to
   10 s: gate B2 failed, as expected.

### Descriptive measurements (no decision depends on them)

* **What the restricted hospitals add.** Against the same recipe trained on all four hospitals
  (`multi4_rad_dino_448`, local only): the same on Kermany (+0.002 [−0.000, +0.005]) and RSNA
  (+0.000 [−0.002, +0.003]), lower on VinDr-PCXR (−0.036 [−0.056, −0.015]) and CheXpert (−0.073
  [−0.088, −0.058]), the two hospitals whose training images only the 4-hospital model learnt
  from. A hospital's own images are still worth 0.04 to 0.07 AUROC on its test set.
* **Operating points** (sensitivity / specificity; `pneumo evaluate`):

  | Test set | Candidate, its hospital threshold | Candidate, global threshold 0.313 | Released, threshold 0.576 |
  |---|---|---|---|
  | Kermany | 0.992 / 0.915 (0.174) | 0.985 / 0.927 | 0.995 / 0.838 |
  | RSNA | 0.859 / 0.774 (0.227) | 0.787 / 0.835 | 0.691 / 0.878 |
  | VinDr-PCXR | | 0.129 / 0.989 | 0.071 / 0.993 |
  | CheXpert | | 0.631 / 0.811 | 0.404 / 0.893 |

  On VinDr-PCXR both models miss most cases at their global thresholds; the demo's calibration
  panel (a local threshold from a hospital's own X-rays) exists for this.
* **Calibration error (ECE):** Kermany 0.015 (released 0.068), RSNA 0.021 (0.068), VinDr-PCXR 0.086
  (0.083), CheXpert 0.106 (0.095).
* **Look-alike negatives on CheXpert** (AUROC of pneumonia against the negatives with each finding):
  the candidate separates pneumonia better from 11 of the 12 findings, for example edema 0.65
  (released 0.60), pleural effusion 0.67 (0.61), lung opacity 0.71 (0.66) and consolidation 0.55
  (0.51); for "pleural other" (21 images) both have 0.74. At its lower threshold it also flags
  more of them (edema 40 % against 22 %).
* **Grad-CAM pointing game** on the 1,548 pneumonia images of the RSNA test set: the strongest
  point of the candidate's heat map lies inside a radiologist's box for **50.3 %** of them
  (released model 76.5 %; a random point 12.2 %), and 29.8 % of the map's energy lies inside the
  boxes (released 48.1 %; a uniform map 12.2 %). For the images the model calls positive: 59.9 %
  (released 86.6 %). The candidate's heat map is on a 32 × 32 patch grid, the ConvNeXt's on 7 × 7;
  why it points at the boxes less often was not examined here.
* **ONNX Runtime in Python on the CPU** (batch 1, median of 30 runs, 16 logical cores): 476 ms for
  the candidate against 23 ms for the released model.
* **Four WASM threads** under cross-origin isolation (a local server sending COOP `same-origin`
  and COEP `credentialless`; ONNX Runtime Web from jsDelivr worked under these headers), timed
  right after gate B2 in the same browser session: 2.07 s per image for the candidate and 0.13 s
  for the released model (single-threaded: 7.06 s and 0.39 s). Loading the model from localhost
  took 8.5 s and 3.4 s (single-threaded pages); over the internet the download comes on top.
