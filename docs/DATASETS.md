# Datasets

Two public chest X-ray datasets from different hospitals, countries and age groups train the
released model. Two access-controlled datasets test it on hospitals it never saw: children in
Vietnam (VinDr-PCXR, see [below](#third-hospital-vindr-pcxr-external-test-only)) and adults at
Stanford (CheXpert, see [below](#fourth-hospital-chexpert-external-test-only)). None is
redistributed in this repository; `pneumo download` fetches the public ones and
`pneumo prepare` builds the cached arrays and splits.

| | Kermany (Guangzhou) | RSNA Pneumonia Challenge 2018 |
|---|---|---|
| Population | Children aged 1–5, Guangzhou Women and Children's Medical Center, China | Adults (median age 49), NIH Clinical Center, USA |
| Images | 5,856 JPEG | 29,684 DICOM (1024 × 1024) |
| Patients | 3,288 (from file names) | 12,233 (recovered via the NIH mapping) |
| Labels | Normal / Pneumonia (bacterial, viral) | Lung Opacity (with boxes) / No Lung Opacity–Not Normal / Normal |
| Positive class here | Pneumonia (73 %) | Lung Opacity (24 %) |
| Extra metadata | – | sex, age, view position (PA/AP), radiologist bounding boxes |
| Size on disk | 1.2 GB | 4.0 GB |
| License | CC BY 4.0 | RSNA terms of use (research, education, commercial use with attribution) |
| Source | [Mendeley Data V2](https://data.mendeley.com/datasets/rscbjbr9sj/2), mirrored at [hf-vision/chest-xray-pneumonia](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) | [RSNA download site](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018) |

## Splits (patient-level, stratified, seed 42)

**Kermany** – the official 16-image validation set is too small to select a model or a
threshold, so the official train + validation images are pooled and re-split *by patient*
(85 / 15). The official test set is kept unchanged.

| split | images | patients | pneumonia | normal |
|---|---:|---:|---:|---:|
| train | 4,482 | 2,432 | 3,333 | 1,149 |
| val | 750 | 429 | 550 | 200 |
| test (official) | 624 | 427 | 390 | 234 |

**RSNA** – 70 / 10 / 20 split on the NIH patient id.

| split | images | patients | lung opacity | not normal | normal |
|---|---:|---:|---:|---:|---:|
| train | 20,446 | 8,563 | 4,796 | 8,732 | 6,918 |
| val | 3,105 | 1,224 | 762 | 1,363 | 980 |
| test | 6,133 | 2,446 | 1,548 | 2,693 | 1,892 |

## Data-quality findings

1. **RSNA "patientId" is an image id, not a patient id.** Joining the challenge data with
   RSNA's official mapping to the NIH ChestX-ray14 file names (`00012773_000.png` →
   patient `00012773`) shows that the 29,684 images come from only **12,233 patients**;
   4,781 patients have more than one image (up to 74), and **75 % of all images belong to
   such patients**. A split on the Kaggle `patientId` therefore puts the same person in
   train and test. All RSNA splits here use the NIH patient id.
2. **Kermany has 2.6 images per pneumonia patient on average** (up to 31). Image-level
   random splits, which are common in public notebooks, leak patients across splits.
3. **Kermany official train/test share 170 `personN` ids**, but images with the same id are
   no more similar to each other than random pairs (mean normalised cross-correlation 0.520
   vs 0.517), so the numbering restarts per folder rather than indicating real leakage. The
   official test set is therefore kept as is.
4. **Many Hugging Face "pneumonia" datasets are copies of Kermany** under new names (for
   example sets advertised as African or multimodal reuse the `IM-xxxx` / `personN` file
   names). Combining such sets with Kermany would silently duplicate test images into
   training, so only the two independent sources above are used.
5. **RSNA age has impossible values** (max 412 years); ages above 110 are treated as unknown
   in subgroup analysis.

## Third hospital: VinDr-PCXR (external test only)

| | VinDr-PCXR v1.0.0 |
|---|---|
| Population | Children under 10 (median age 1 year), Phu Tho Obstetric & Pediatric Hospital, Vietnam, 2020–2021 |
| Images | 9,125 DICOM (official split: 7,728 train, 1,397 test); no patient identifiers |
| Labels | One pediatric radiologist per image; 15 image-level columns (No finding + 14 diagnoses) |
| Positive class here | Pneumonia, Broncho-pneumonia or Pleuro-pneumonia (12 % of the test set) |
| Negatives | No finding, or only other diagnoses (bronchitis, bronchiolitis, …) as hard negatives |
| X-ray systems | Manufacturer tags removed. 8,824 images (96.7 %) come from a main system storing inverted pixels (MONOCHROME1, 12-bit, mostly uncompressed or JPEG Lossless); 301 (3.3 %) come from other systems (MONOCHROME2, 8–14-bit, several pixel spacings). Pneumonia share: 11 % vs 44 %. Recorded per image as `photometric`, `transfer_syntax`, `bits_stored`. |
| Size on disk | 23.4 GB ZIP, 34.1 GB extracted |
| License | PhysioNet Restricted Health Data License 1.5.0: sign the data use agreement; research use only; never redistributed |
| Source | [physionet.org/content/vindr-pcxr](https://physionet.org/content/vindr-pcxr/1.0.0/) |

For the released model it is **only an external test set**: that model was not trained, selected,
calibrated or thresholded on it. The official test split is kept; 15 % of the official training
split is held out as validation for the experiments that do train on it (the three-hospital model
and the leave-one-hospital-out runs, none of them released). Without patient ids, every image is
treated as its own patient (image-level CIs).

| split | images | pneumonia | no finding | other diagnoses only |
|---|---:|---:|---:|---:|
| train | 6,569 | 782 | 4,376 | 1,411 |
| val | 1,159 | 138 | 767 | 254 |
| test (official) | 1,397 | 170 | 907 | 320 |

How to get it: sign the DUA on the project page, use "Download the ZIP file" in its Files
section (PhysioNet's server delivers ≈0.6 MB/s, so ≈11 h), then run
`pneumo physionet-import <zip> --project vindr-pcxr`, which extracts the archive safely and checks
all 9,130 files against `SHA256SUMS.txt`, and `pneumo prepare vindr_pcxr`. Only aggregate metrics
from this dataset appear in this repository.

## Fourth hospital: CheXpert (external test only)

| | CheXpert, images from CheXpert Plus |
|---|---|
| Population | Adults at Stanford Hospital, USA, inpatient and outpatient studies 2002–2017; the training set has 223,414 images of 64,540 patients |
| Images used | 8,075 frontal PNG images, **one per patient**: all 3,081 patients with a pneumonia-positive frontal image (one positive image each) plus 5,000 random other patients (one random frontal image each). 5 selected images are absent from CheXpert Plus and 1 is corrupt at the source, which leaves 3,079 + 4,996 |
| Labels | Automatic, from the radiology reports (CheXbert labeller, `train_cheXbert.csv`): 14 observations, each positive, negative, uncertain or not mentioned |
| Positive class here | Pneumonia = 1: 38 % of the selection (enriched; 2.1 % of all frontal images with a definite label). Images with uncertain pneumonia (−1) are excluded |
| Negatives | No Finding (786 images), or other observations only (4,210), such as consolidation, edema, effusion or atelectasis: hard negatives |
| Extra metadata | sex (4,608 male, 3,467 female), age (median 62), view (6,093 AP, mostly bedside; 1,982 PA) |
| Download | Only the selected files: 27.2 GB of PNG (≈3.4 MB each, 8-bit, ≈2,800 × 2,300) instead of the 471 GB archive, cached at 256 px (0.5 GB) |
| License | Stanford University Dataset Research Use Agreement: personal, non-commercial research use; never redistributed |
| Source | Labels: [CheXpert on Stanford AIMI](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays). Images: [CheXpert Plus on Stanford Redivis](https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x) |

For the released model and every other run it is an external test: none of them was trained,
selected, calibrated or thresholded on it. Two exceptions. The 4-hospital experiments
(`configs/physionet/multi4_*.yaml`, not released) train on its training split and take early
stopping and their own CheXpert threshold from its validation split. And the
DenseNet-121's chest X-ray pre-training (TorchXRayVision CheXpert weights) used CheXpert's
training images, which this selection is drawn from, with their labels; its CheXpert results
are therefore marked § and not counted as external. Enrichment changes PPV and NPV, but not
AUROC, sensitivity or specificity. Evaluation also reads the labeller's other findings
(edema, effusion, consolidation, …) from `train_cheXbert.csv` to show which of them the models
confuse with pneumonia.

| split (patient-level, seed 42) | images (= patients) | pneumonia | no finding | other findings only |
|---|---:|---:|---:|---:|
| train | 5,652 | 2,155 | 528 | 2,969 |
| val | 808 | 308 | 80 | 420 |
| test | 1,615 | 616 | 178 | 821 |

How to get it: register on Stanford AIMI and accept the research use agreement, download
`train_cheXbert.csv` (23 MB) from the CheXpert page into `data/raw/chexpert/`, request access to
CheXpert Plus on Redivis, `pip install redivis` (it asks you to sign in once in the browser),
then `pneumo prepare chexpert`. It downloads only the selected images (≈75 min at 6 MB/s),
checks each file's MD5, saves progress every 500 images and resumes where it stopped. Only
aggregate metrics from this dataset appear in this repository.

Optional, for training only: `pneumo prepare chexpert --chexpert-hard-negatives 10000` adds
9,993 further patients without pneumonia, none of them in the selection above, whose report
flags at least one finding that can look like pneumonia (lung opacity, consolidation, edema,
pleural effusion or atelectasis): one random such frontal image each, 34.9 GB more (≈2 h; the
8,075 cached images are reused, not downloaded again). They join the training split only, so
validation and test stay as above, and only configs with `hard_negatives: true` use them
(`configs/physionet/multi4_hardneg_*.yaml`; both results are negative, see the README).

## Hold-out: PadChest (pre-registered, opened once)

| | PadChest (BIMCV), a pre-registered subset |
|---|---|
| Population | Adults (18+) at Hospital San Juan, Alicante, Spain, 2009–2017; frontal views; one image per patient |
| Images | 16-bit PNG in 52 zip archives (about 1 TB); only the archives chosen by the pre-registered rule are downloaded |
| Labels | Report labels coded by trained physicians (27 % of reports); the neural-network labels are not used |
| Positive class here | `pneumonia` or `atypical pneumonia` |
| Negatives | `normal` only, or any other finding (hard negatives) |
| License | PadChest Research Use Agreement: research use only, no redistribution of the data or the download link |
| Source | Request form on the [BIMCV PadChest page](https://bimcv.cipf.es/bimcv-projects/padchest/) |

This is the project's lock box: a test set opened once, by
`pneumo lockbox configs/lockbox/padchest.yaml`, for four frozen models, with the selection
rules, questions and decision rules fixed before any file was downloaded. The full plan is in
[preregistration_padchest.md](preregistration_padchest.md). The rule chose archives 0, 3, 5, 7, 9,
11, 12 and 54 (183 GB): 12,976 patients, 402 with pneumonia, 4,627 with no finding and 7,947 with
another finding, none unreadable. It was opened on 10 December 2026 at 23:48 UTC; the result is in
[reports/lockbox_padchest.md](../reports/lockbox_padchest.md) and section 7 of the
[README](../README.md). It is listed in
`paths.HOLDOUT_SOURCES`: training configs that name it are refused, and `pneumo evaluate` does
not score it. RAD-DINO saw PadChest images (without labels) in its pre-training, so evaluation
marks them as seen in pre-training for RAD-DINO models. With the link BIMCV gives after the
request form (never shared or committed), download
`PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz` into `data/raw/padchest/`, then:

```
pneumo padchest-select      # the archives to download, by the pre-registered rule
pneumo prepare padchest     # caches each archive found; an archive may be deleted once cached
```

## Hold-out: FORA (pre-registered, opened once)

| | FORA, a pre-registered subset |
|---|---|
| Population | Children and adults at Istanbul Medipol University hospitals, Turkey, 2008–2026; frontal views; one image per patient; children (under 18) and adults analysed separately |
| Images | 16-bit lossless JPEG-LS in 392 ZIP archives (1.8 TB); only the selected images are read out of the remote archives, one HTTP Range request each (about 47 GB) |
| Labels | 311 findings extracted by a language model from the translated radiology reports: asserted, uncertain or denied |
| Positive class here | Pneumonia or an infectious subtype asserted; uncertain pneumonia is left out; a COVID-19 pattern, a non-infectious pneumonia or a parapneumonic effusion puts a study in neither class |
| Negatives | Normal study, or any other finding (hard negatives); 4,000 patients per age group drawn at random |
| License | CC BY-NC-SA 4.0 plus the Hugging Face gate's terms: research and education only, no redistribution of the dataset or any part of it |
| Source | [Forithmus/FORA](https://huggingface.co/datasets/Forithmus/FORA) (gated), revision `42772df` |

A second lock box, opened once by `pneumo lockbox configs/lockbox/fora.yaml` for five frozen
models: PadChest's four and the public-data RAD-DINO 448. The selection rules, questions and
decision rules were fixed before any image was fetched; the full plan is in
[preregistration_fora.md](preregistration_fora.md). The rule selected 8,797 patients, one frontal
X-ray each: 4,458 children (458 with pneumonia, 1,288 with no finding, 2,712 with another finding)
and 4,339 adults (339, 1,490 and 2,510), all fetched and none unreadable. It was opened on
11 December 2026 at 17:40 UTC; the result is in
[reports/lockbox_fora.md](../reports/lockbox_fora.md) and section 9 of the
[README](../README.md). It is listed in `paths.HOLDOUT_SOURCES`:
training configs that name it are refused, and `pneumo evaluate` does not score it. FORA is not
among RAD-DINO's pre-training sets. With the dataset's terms accepted on the Hugging Face account
logged in on this computer (`hf auth login`), download only the tables, then fetch and prepare the
selected images (the decoder is `imagecodecs`, in the `data` extra):

```
hf download Forithmus/FORA --repo-type dataset --revision 42772df7fa714cd35abd3c4245e3de9e44916f2f --include "labels/*" --include "metadata/*" --include splits.csv --local-dir data/raw/fora
pneumo fora-select          # the test set's counts and download size, from the tables only
pneumo fora-fetch           # the selected images only, out of the remote archives (resumable)
pneumo prepare fora         # decodes, checks polarity, caches; writes a contact sheet to check locally
```

## Hold-out: VinDr-CXR (pre-registered, postponed)

| | VinDr-CXR v1.0.0, test split only |
|---|---|
| Population | Adults at Hospital 108 and Hanoi Medical University Hospital, Vietnam; postero-anterior views |
| Images | 3,000 DICOM; the 15,000-image training split is not used or downloaded |
| Labels | Consensus of five radiologists per image: 22 findings with boxes and 6 global labels |
| Positive class here | The global label `Pneumonia` (246 images according to the dataset paper) |
| Negatives | `No finding` only, or other findings and diagnoses (tuberculosis, lung tumour, COPD, effusion, …): hard negatives |
| License | PhysioNet Credentialed Health Data License 1.5.0: credentialed account, CITI "Data or Specimens Only Research" training and the signed data use agreement; never redistributed |
| Source | [PhysioNet](https://physionet.org/content/vindr-cxr/1.0.0/) |

This is a second lock box, postponed because its access needs a supervisor's reference: a test set
opened once, by `pneumo lockbox configs/lockbox/vindr_cxr.yaml`,
for four frozen models, with the questions and decision rules fixed before the data were
downloaded. The reasons and the full plan are in
[preregistration_vindr_cxr.md](preregistration_vindr_cxr.md). It is listed in
`paths.HOLDOUT_SOURCES`: training configs that name it are refused, and `pneumo evaluate`
does not score it. Download only the test images and labels with the official PhysioNet
client (`pip install physionet`, then `physionet login`):

```
physionet download vindr-cxr --version 1.0.0 --include "test/*" --include "annotations/*" --include SHA256SUMS.txt --jobs 8 --output data/raw/vindr-cxr
pneumo prepare vindr_cxr
```

## Preprocessing

Every image is converted to 8-bit grayscale, resized to 256 × 256 with anti-aliased bilinear
interpolation and stored in a memory-mapped `uint8` array (`data/processed/<source>_images.npy`).
For DICOM, the modality and stored display window (VOI LUT) are applied when present, as a
viewer would show the image, and MONOCHROME1 images are inverted. Other 16-bit data is min-max
scaled. VinDr-PCXR's 12-bit images carry such windows; part of them are JPEG-Lossless compressed
and need the `pylibjpeg` plugins (`pip install -e ".[data]"`). FORA's JPEG-LS images (decoded with
`imagecodecs`, in the same extra) come with the scanner's display window in their metadata; it is
applied before the min-max step. Models see 224 × 224 inputs in
[0, 1]; normalisation for each backbone happens inside the model, so the exported ONNX graph and
the API use exactly the same input.

## Required attribution

* Kermany D., Zhang K., Goldbaum M. (2018). *Labeled Optical Coherence Tomography (OCT) and
  Chest X-Ray Images for Classification.* Mendeley Data, V2. doi:10.17632/rscbjbr9sj.2 —
  and Kermany D. S. et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by
  Image-Based Deep Learning.* Cell 172(5), 1122–1131.
* NIH Clinical Center is the data provider of the RSNA images
  ([NIH download site](https://nihcc.app.box.com/v/ChestXray-NIHCC)). Wang X. et al. (2017).
  *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised
  Classification and Localization of Common Thorax Diseases.* IEEE CVPR, 3462–3471.
* Shih G. et al. (2019). *Augmenting the National Institutes of Health Chest Radiograph
  Dataset with Expert Annotations of Possible Pneumonia.* Radiology: Artificial
  Intelligence 1(1). doi:10.1148/ryai.2019180041 —
  [RSNA download site](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018).
* Pham H. H., Tran T. T., Nguyen H. Q. (2022). *VinDr-PCXR: An open, large-scale pediatric chest
  X-ray dataset for interpretation of common thoracic diseases* (version 1.0.0). PhysioNet.
  doi:10.13026/k8qc-na36 — and the standard PhysioNet citation: Pollard T. et al. (2026).
  *PhysioNet as a global platform for biomedical research.* Nature Health.
  doi:10.1038/s44360-026-00096-z.
* Nguyen H. Q., Pham H. H., Le T. L., Dao M., Lam K. (2021). *VinDr-CXR: An open dataset of chest
  X-rays with radiologist annotations* (version 1.0.0). PhysioNet. doi:10.13026/3akn-b287 — and
  Nguyen H. Q., Lam K., Le L. T. et al. (2020). *VinDr-CXR: An open dataset of chest X-rays with
  radiologist's annotations.* arXiv:2012.15029.
* Irvin J., Rajpurkar P., Ko M. et al. (2019). *CheXpert: A Large Chest Radiograph Dataset with
  Uncertainty Labels and Expert Comparison.* AAAI 33(01), 590–597. arXiv:1901.07031 — with
  Chambon P., Delbrouck J.-B., Sounack T. et al. (2024). *CheXpert Plus: Augmenting a Large Chest
  X-ray Dataset with Text Radiology Reports, Patient Demographics and Additional Image Formats.*
  arXiv:2405.19538 — and, for the labels, Smit A. et al. (2020). *CheXbert: Combining Automatic
  Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT.* EMNLP.
* Bustos A., Pertusa A., Salinas J.-M., de la Iglesia-Vayá M. (2020). *PadChest: A large chest
  x-ray image dataset with multi-label annotated reports.* Medical Image Analysis 66, 101797.
  doi:10.1016/j.media.2020.101797 — data from BIMCV (Medical Imaging Databank of the Valencia
  Region), used under the PadChest Research Use Agreement.
* Er S., Turkbey U., Gür A. et al. (2026). *Reliable and grounded reporting of any computed
  tomography scan with FORA.* arXiv:2611.32823 — data from Istanbul Medipol University hospitals,
  [Forithmus/FORA](https://huggingface.co/datasets/Forithmus/FORA) on Hugging Face, used under
  CC BY-NC-SA 4.0 and the dataset's access terms.
* Chest X-ray pre-trained weights: Cohen J. P. et al. (2022). *TorchXRayVision: A library of
  chest X-ray datasets and models.* MIDL. CheXpert weights: Irvin J. et al. (2019). AAAI.
* RAD-DINO weights: Pérez-García F., Sharma H., Bond-Taylor S. et al. (2025). *Exploring scalable
  medical image encoders beyond text supervision.* Nature Machine Intelligence 7, 119–130.
  doi:10.1038/s42256-024-00965-w — [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino).
