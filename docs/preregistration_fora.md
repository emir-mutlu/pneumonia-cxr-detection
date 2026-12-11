# Pre-registration: one-time external test on FORA

**Registered:** 11 December 2026, before any FORA image was fetched. The account owner accepted the
dataset's Hugging Face terms that day. Only the public dataset card, the label table, the splits
file and the per-image metadata (207 MB at revision `42772df`) had been downloaded, and only
aggregate counts of the tables were looked at ([data search, "FORA label counts"](data_search.md#fora-label-counts)). No image, report or
prediction of this test set had been seen. The commit that adds this file is the registration; if it
is made public before the box is opened, this header will say when and where.
**Status:** opened once, on 11 December 2026 at 17:40 UTC (commit 2b76123). Result:
[reports/lockbox_fora.md](../reports/lockbox_fora.md); rules F1 and F4 fired (F4: the advice to
use the adapted model for children's hospitals is withdrawn). The README text is section 9 of the
[README](../README.md), filled in from [lockbox_fora_drafts.md](lockbox_fora_drafts.md). The
registration was not made public before opening: it and every later commit up to the opening had
not been pushed when the box was opened, so their order and commit times are the only record of
the sequence.
**Machine-readable plan:** [`configs/lockbox/fora.yaml`](../configs/lockbox/fora.yaml), run by
`pneumo lockbox` ([`src/pneumonia_cxr/lockbox.py`](../src/pneumonia_cxr/lockbox.py)); the selection
rules are code in [`src/pneumonia_cxr/data/fora.py`](../src/pneumonia_cxr/data/fora.py).

## Why

The [PadChest lock box](preregistration_padchest.md) is spent: it was opened once on 10 December
2026 and rule R2 fired. Its answers hold for adults at one Spanish hospital whose images RAD-DINO
had seen in its self-supervised pre-training. Two questions are still open:

1. **The demo candidate.** RAD-DINO 448 trained on the two public hospitals only
   ([stage 3](preregistration_public_rad_dino.md)) was better than the released ConvNeXt on all four
   of the project's test sets, but it is 18 times slower in a visitor's browser, so the demo kept the
   ConvNeXt. Those four test sets have been used for many decisions, and RAD-DINO had seen two of
   them in pre-training. Before any work goes into making it fast, its gain should be confirmed at a
   hospital it never saw.
2. **Children.** After PadChest the VinDr-PCXR-adapted model (`best`) is recommended for children's
   hospitals only. That recommendation was never tested on children at a new hospital.

FORA answers both: a new country, children and adults, and images that no model of this project and
no part of RAD-DINO's pre-training has seen.

## Data

**FORA** (Istanbul Medipol University hospitals, Turkey; Er et al. 2026; Hugging Face
`Forithmus/FORA`, revision `42772df`): 302,772 radiographs of 193,667 patients from routine care,
2008–2026, newborns to older adults. The images are stored at their native size as 16-bit lossless
JPEG-LS files in 392 ZIP archives (98 batches of four, 1.80 TB). The providers translated the
reports into English and had a language model (Gemma-4-31B-it) extract 311 findings from them:
asserted (1), uncertain (−1), denied (0) or not mentioned (empty). The images carry no absolute dates.

* **Test population**, all fixed now and applied by `data.fora.select_test_set`:
  * all 98 batches and both of FORA's own splits (this project never trains on FORA);
  * **eligible image**: frontal (PA, AP, or frontal of unknown projection), the patient's age
    recorded, and a report that gave at least one label (a report with no label says nothing about
    pneumonia). Every anatomy (chest, chest-abdomen), processing state (original, post-processed,
    derived) and modality (CR, DX) is kept and reported as a subgroup;
  * **class of an image**, from its study's labels:
    * *excluded*, if a COVID-19 pneumonia pattern, chronic eosinophilic pneumonia, cryptogenic
      organising pneumonia, exogenous lipoid pneumonia, radiation pneumonitis or a parapneumonic
      effusion is asserted or uncertain. COVID-19 is a different question (the models learnt from
      pneumonia before COVID-19), the next three are not infectious pneumonia, and a parapneumonic
      effusion implies pneumonia without naming it;
    * otherwise *pneumonia*, if "Pneumonia" or an infectious subtype (lobar, broncho-, round,
      necrotising, aspiration, viral pattern without COVID-19, pneumocystis) is asserted;
    * *uncertain*, if one of them is uncertain and none is asserted;
    * *negative* otherwise, including reports that deny pneumonia;
  * **one image per patient**: excluded images are dropped, the patient's class is the highest of
    their remaining images (pneumonia > uncertain > negative), and one image of that class is drawn
    at random (seed 20261211). Images are then independent and the image-level bootstrap is valid;
  * **age group** at that image: **children** (under 18) and **adults** (18 or over), analysed
    separately;
  * **uncertain patients are left out** and not downloaded;
  * **case-control sampling**: every pneumonia patient is kept, and **4,000 negative patients per
    group** are drawn at random (seed 20261212). Each negative carries a sampling weight (negatives
    available ÷ negatives drawn), so that the hospital's own prevalence, and PPV and NPV at that
    prevalence, can be stated;
  * negatives are split into `no_finding` (the report asserts a normal study) and `other`;
  * **call-off**: a group with fewer than **200** pneumonia patients is not tested; if both have
    fewer, the test is called off.
* **Expected size**, counted from the labels and metadata only before this registration: children
  about 458 pneumonia patients (1,641 uncertain left out, 39,054 negatives to draw from), adults
  about 339 (1,709; 142,776). That is about 8,800 images and, from the pixel counts in the
  metadata, about 47 GB to fetch. `pneumo fora-select` prints the exact counts.
* **Why case-control.** Pneumonia is asserted in 0.44 % of FORA's studies. A random sample holding
  as many cases would have to take nearly every eligible patient: about 186,000 images, over 1 TB.
  AUROC, sensitivity and specificity do not depend on the share of cases, so sampling the negatives
  leaves them unbiased. PPV and NPV are
  reported at the hospital's own prevalence (from the weights). Calibration error is measured on the
  enriched set and is descriptive only.
* **Why it is a fair test.** No model of this project was trained or tuned on FORA, and no decision
  has used it. It is a new hospital, a new country and new scanners for all five models. The
  dataset was released on 25 November 2026, after RAD-DINO was pre-trained (on MIMIC-CXR, CheXpert,
  NIH ChestX-ray14, PadChest and BRAX), so unlike PadChest no model has seen these images. The label
  counts above set the call-off line and the number of negatives; they involve no image and no
  model output. The account owner chose the positive definition, the COVID-19 rule, the number of
  negatives and the primary question on 11 December 2026, from options laid out with these counts.
* **Caveat 1: labels mined by a language model.** The labels come from machine-translated reports
  read by a language model, so they are noisier than PadChest's physician-coded labels. Label noise
  lowers every model's AUROC and blurs differences; it is not expected to favour one model.
* **Caveat 2: "pneumonia" is rarely written.** FORA's radiologists assert consolidation eight times
  as often as pneumonia. A positive here is a report that named pneumonia; some pneumonia described
  only as consolidation or opacity will sit among the negatives. The look-alike table (below) shows
  how much of each model's error comes from these.
* **Caveat 3: projection.** Sick patients, and young children, are often X-rayed lying down (AP).
  View is reported as a subgroup.
* **Caveat 4: undated images.** 2008–2026 includes the COVID-19 years. Reports with a COVID-19
  pattern are excluded, but undiagnosed COVID-19 may remain among the positives.
* **Preprocessing.** JPEG-LS decoded with `imagecodecs`; the scanner's display window (recorded for
  every frontal image, in the released pixel values) applied, as the project does for DICOM files
  with a stored window; then min-max to 8 bit, the 256 px cache, and each model's input size. No
  inversion: the providers already inverted MONOCHROME1 images. Unreadable images (a failed decode,
  or a member missing from its archive) are excluded if they are at most 1 % of the selected images
  (the count is reported); above that, preparation stops. No model output is involved in this step.
* **Fetching.** The archives are never downloaded whole. `pneumo fora-fetch` reads each needed
  archive's index and then each selected image with one HTTP Range request, at the fixed revision,
  from the signed file-server link the Hub redirects to (resolved again when it expires). It checks
  each image's CRC-32 and writes only the selected images. Reports are never downloaded.
* **Decoder checks before opening**, both without labels or models:
  1. median brightness of the images the providers inverted from MONOCHROME1 and of those stored as
     MONOCHROME2 must differ by at most 0.15 after decoding; a larger gap means the decoding is wrong
     and preparation stops. FORA's metadata has both kinds (`pneumo fora-select` counts them among
     the selected images), so unlike at PadChest this check can catch an error;
  2. the account owner looks locally at a sheet of 24 random decoded images (no labels) and
     confirms they are upright chest X-rays with bone bright.
  A failed check is fixed and recorded under Deviations before the box is opened.
* **Data rules.** Everything runs locally. Only aggregate results are reported or committed. No
  image, label row, metadata row, report or prediction row, and no signed link, leaves the computer
  or enters the repository or demo (CC BY-NC-SA 4.0 plus the gate's terms: research and education
  only, no redistribution of the dataset or any part of it).

## Models (frozen)

Five checkpoints, with their SHA-256 in the plan; `pneumo lockbox` refuses to run if any differs.
Four are the PadChest lock box's checkpoints and `raddino_public` is the stage 3 candidate, with
the same hashes. No model is changed before or after.

| Key | Run | Backbone | Trained on | Saw FORA in any form |
|---|---|---|---|---|
| `released` | `multi_convnext_tiny` | ConvNeXt-Tiny, 224 px | Kermany, RSNA | no |
| `raddino_public` | `multi_rad_dino_448` | RAD-DINO, 448 px | Kermany, RSNA | no |
| `convnext_4site` | `multi4_convnext_tiny` | ConvNeXt-Tiny, 224 px | all four | no |
| `raddino_448` | `multi4_rad_dino_448` | RAD-DINO, 448 px | all four | no |
| `best` | `vindr_from_multi4_rad_dino_448` | RAD-DINO, 448 px | all four, then VinDr-PCXR only | no |

"All four" are the training splits of Kermany, RSNA, VinDr-PCXR and CheXpert. Each model keeps its
own temperature and global decision threshold, chosen on the validation data of its training
hospitals; FORA is a new hospital for all five.

## Questions

All comparisons are paired AUROC differences (a − b) on the same images, **within each age group**.

| Name | a − b | Question |
|---|---|---|
| **Primary** | `raddino_public` − `released` | Is the public-data RAD-DINO 448 better than the released model at a new hospital it never saw? |
| Secondary 1 | `best` − `raddino_448` | Children: does the adaptation to Vietnamese children help children at a new hospital? Adults: it hurt adults at PadChest; does it here, without pre-training overlap? |
| Secondary 2 | `raddino_448` − `convnext_4site` | Does RAD-DINO's advantage over ConvNeXt (same four hospitals) hold at a hospital outside its pre-training? |
| Descriptive | `raddino_448` − `raddino_public` | Do the two restricted hospitals help RAD-DINO at a new hospital? |
| Descriptive | `convnext_4site` − `released` | Do they help ConvNeXt? |
| Descriptive | `best` − `released` | PadChest's primary question, for comparison. |

No rule uses the descriptive comparisons, or Secondary 1 for adults (PadChest already decided that).

**Statistics.** Within each group: image-level paired bootstrap (one image per patient), 2,000
resamples, seed 20261211, percentile 95 % CI. A comparison is **better** if its CI lies above 0,
**worse** if below 0, and otherwise **no detectable difference**. The primary question is asked once
per group; rule F1 needs "better" in at least one group, so if the candidate were no better in
either, a false F1 would have a chance of about 5 % (two one-sided chances of 2.5 %). No further
correction.

**Precision expected.** One model's AUROC has a 95 % CI of about ±0.025 for children (about 458
cases) and ±0.03 for adults (about 339). Scaling to these numbers the paired spreads of the same
pairs of models measured earlier (on VinDr-PCXR for children; for adults on CheXpert for the primary
pair and on PadChest for the others), the smallest differences detected with 80 % power are about **0.03** for the primary question in either
group, **0.02** (children) and **0.024** (adults) for Secondary 2, and **0.004** (children) and
**0.0025** (adults) for Secondary 1. More negatives would barely help: the number of cases sets the
precision. A true gain below these may come out as "no detectable difference"; that is a limit of
the test, not evidence of no gain, and will be reported that way.

**Expectations, written before opening.** The candidate's gain over the released model was +0.063
on Vietnamese children and +0.039 on Stanford adults; at PadChest the four-hospital RAD-DINO gained
+0.055 over the released model. If the gain transfers, it is above what this test can detect. The
adaptation helped children at its own hospital (VinDr-PCXR) and changed PadChest adults' AUROC by
only −0.003; whether it helps children at another hospital is open.

## Additional measurements (descriptive; no decision depends on them)

For each group and model: AUROC of pneumonia against `no_finding` images only; sensitivity and
specificity at the model's global threshold, and PPV and NPV at the hospital's own prevalence;
calibration error with the model's own temperature, without it, and with a temperature fitted on the
test set (upper bound only); subgroups with at least 10 positives and 10 negatives by sex, age band
(<2, 2–5, 6–17, 18–39, 40–64, 65+ years), manufacturer, view, anatomy, modality and processing
state; look-alike negatives: AUROC of pneumonia against the negatives carrying each other asserted
finding, and against negatives whose report denies pneumonia, for those with at least 50 such
negatives in the group; and simulated local calibration with 200 or 500 of the hospital's own
labelled images (Platt scaling and a threshold for 90 % sensitivity, 200 repeats, seed 20261211), as
in the demo's calibration panel. The local samples come from the case-control set, so they hold
more cases than a random sample of the hospital's X-rays would; the report says so.

## Decisions

Applied by `lockbox.decide_fora`. Every rule that fires is reported; a called-off group takes part
in none.

| Rule | When | Action |
|---|---|---|
| F1 | Primary **better** in at least one group and **worse** in none | Keep `raddino_public` as the demo candidate; the next step is a pre-registered fix for its browser speed. Any claim of better accuracy at new hospitals is limited to the groups where it was better. |
| F2 | Primary **worse** in any group | Drop it as the demo candidate (a demo model must not be worse for any age group); the released ConvNeXt stays. |
| F3 | Otherwise (no detectable difference in every tested group) | Drop it as the demo candidate: its advantage is not confirmed outside the earlier test sets; the released ConvNeXt stays and the README says so. |
| F4 | Children tested | Secondary 1 **better** for children: keep recommending `best` for children's hospitals. Otherwise: withdraw that recommendation and recommend `raddino_448` for children as for adults. |
| F5 | Secondary 2 **not better** in a group | RAD-DINO's advantage is not confirmed for that group at a hospital outside its pre-training; the four-hospital ConvNeXt stays a candidate for it. |

`best` and `raddino_448` learnt from restricted data and stay local whatever the result; F4 and F5
change only what the README recommends.

**What will not be done:** no model is retrained, fine-tuned, recalibrated or re-thresholded
because of these results; no threshold is chosen on FORA; no other run is picked afterwards as "the
best" from FORA numbers (others may be scored later only as clearly labelled exploratory results);
no model is trained on FORA; the test set is opened once, and FORA then counts as used for any later
decision.

## Procedure

1. Download only `labels/`, `metadata/` and `splits.csv` at revision `42772df` into
   `data/raw/fora/` (done before this registration).
2. `pneumo fora-select`: counts and the download size (labels and metadata only).
3. Install the JPEG-LS decoder (`pip install imagecodecs`) and `pneumo fora-fetch`: fetches the
   selected images (resumable; about 47 GB).
4. `pneumo prepare fora`: decodes and caches the images, runs decoder check 1 and writes the contact
   sheet for check 2. It prints only counts. The account owner then does check 2.
5. The README texts for every outcome are written and committed before opening, as for PadChest
   (`docs/lockbox_fora_drafts.md`).
6. `pneumo lockbox configs/lockbox/fora.yaml`, which refuses to run if the box was opened, if any
   model already has FORA predictions, if any checkpoint differs from the plan, or if `src/`,
   `configs/lockbox/` or `docs/` has uncommitted changes. It records the commit, the time of opening
   and the plan's hash.
7. Commit `reports/lockbox_fora.json` and `.md` (aggregate only), mark this document opened, and
   write the README section from those files, whatever they show, using the texts fixed in advance.

Code safeguards: `fora` is listed in `paths.HOLDOUT_SOURCES`; training configs that name it are
refused, `pneumo evaluate` cannot score it and `pneumo compare` refuses it; only `pneumo lockbox`
can. `pneumo prepare fora` reads the labels only to select and store them; no model is involved.

## Deviations

One, made before opening and without labels or model outputs: the descriptive subgroup *black
area*, added after decoder check 2 (last note below). No decision depends on it. Notes written
before opening:

* **Selection**, 11 December 2026, before any image was fetched (`pneumo fora-select`, tables
  only): 8,797 patients, one image each. Children 4,458: 458 with pneumonia, 1,288 with no finding,
  2,712 with another finding (1,641 uncertain patients left out; 4,000 negatives drawn from 39,065).
  Adults 4,339: 339 with pneumonia, 1,490 with no finding, 2,510 with another finding (1,707
  uncertain left out; 4,000 negatives drawn from 142,767). Neither group is called off. The
  providers inverted 1,492 of the selected images from MONOCHROME1, so decoder check 1 compares two
  real groups. The selected images lie in all 392 archives; the estimated download is 46.6 GB. The
  pneumonia counts equal the expected counts above; the others differ from them by at most 11
  patients, because the expected counts came from an earlier counting script, not from `data.fora`.
* **Preparation**, 11 December 2026 (`pneumo fora-fetch`, then `pneumo prepare fora`): all 8,797
  selected images were fetched (none missing from its archive, no failed download; about 47 GB)
  and decoded; none was unreadable, so the test set matches the selection exactly. Children:
  median age 3 years; 1,918 PA, 972 AP and 1,568 frontal of unknown projection; 267 chest-abdomen.
  Adults: median age 40; 4,162 PA, 167 AP and 10 unknown; 1,018 chest-abdomen. Machines: Siemens
  5,588, Fujifilm 1,492, Philips 1,491, Konica Minolta 226.
* **Decoder check 1 passed**: median brightness 0.43 for the 1,492 images inverted from MONOCHROME1
  and 0.48 for the 7,305 others (gap 0.05, limit 0.15). The inverted images are exactly the
  Fujifilm images (and exactly the post-processed ones), so the check also compares machines. It
  is weak here: had all Fujifilm images been shown with the wrong polarity, their median would be
  about 1 − 0.43 = 0.57, a gap of about 0.09, still under the limit. So check 2 is the polarity
  check that counts. As an extra, label-free check (no rule changes), a second sheet shows 24
  random Fujifilm images only (`data/processed/fora_contact_sheet_inverted.png`).
* **Decoder check 2 passed**, 11 December 2026: the account owner looked locally at the first sheet
  (24 random test images) and found every image upright and frontal, with bone bright. They flagged
  one child's image as tilted. That is positioning, not decoding: its decoded size equals the
  metadata, and the lower edge of its exposed area is a straight line tilted by about 3.5° (the
  child and the X-ray field lay at a slight angle to the plate), which no decoder produces. A
  label-free measurement of all 48 tiles of both sheets found the spine brighter than the lung
  fields in every one. Over the whole test set this crude check (a central strip of the cached
  image against two side strips) holds for 99.4 % of Siemens, 99.9 % of Philips, 97.9 % of
  Fujifilm and 95.1 % of Konica Minolta images (VinDr-PCXR test set 99.6 %, RSNA 96.9 %).
* **Black area**, seen on both sheets: Fujifilm and Konica Minolta store the plate's unexposed area
  as black, so a small child can sit inside a large black field. More than 40 % of the cached image
  is black (at most 8 of 255) in 682 of the 4,458 children's images (15.3 %) and 7 of the 4,339
  adults' (0.2 %); by machine, over both groups, Fujifilm 33 % (498 of 1,492), Konica Minolta 49 %
  (110 of 226), Philips and Siemens 1 %. In random samples of 3,000 training images of each training
  source the share is at most 0.6 % (Kermany 0 %, RSNA 0.6 %, CheXpert 0 %, VinDr-PCXR 0.3 %), so
  the models have hardly seen such images. The images are kept as stored: nothing is cropped or
  left out, because the test measures the models on this hospital's images as they come. With the
  account owner's agreement, `pneumo prepare fora` now marks each image's black area as *large*
  (more than 40 % black) or *small* (`data.fora.black_area`; preparation was run again, all else
  unchanged: 8,797 images, none unreadable, polarity gap 0.05), `fora_subgroup_metrics` reports
  the two as a subgroup like the others (at least 10 positives and 10 negatives), and the README
  drafts gained one descriptive sentence about it. No decision depends on it.
