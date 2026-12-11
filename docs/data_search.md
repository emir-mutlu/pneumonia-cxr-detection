# Data search: more chest X-ray data with pneumonia labels

Working notes from 11 December 2026. Nothing was downloaded for the search. Every fact below was
read that day on the source page (dataset card, licence text or paper), which is linked with each
dataset. Later the same day FORA's label tables were downloaded and counted (no images; see
[FORA label counts](#fora-label-counts)).
The question was which other chest X-ray datasets with pneumonia labels this project could use,
under four constraints:

1. **Access** without PhysioNet credentialing or a supervisor's reference.
2. **Licence**: may a model trained on the data be published? Only then can the data train the
   released model; otherwise they can at most test models locally.
3. **Overlap** with the data already used (Kermany, RSNA and its parent NIH ChestX-ray14,
   CheXpert, VinDr-PCXR, PadChest, and the postponed VinDr-CXR lock box) and with RAD-DINO's
   pre-training sets (MIMIC-CXR, CheXpert, NIH-CXR, PadChest and BRAX, according to its
   [model card](https://huggingface.co/microsoft/rad-dino)).
4. **Labels**: a pneumonia label of known origin, with enough positives to estimate AUROC.

Verdicts: **(a)** could train the released model, **(b)** local test only, **(c)** not usable.

In short, no candidate has a pneumonia label that is both clean and shareable. The two large
new sets have non-commercial terms and labels mined from reports. The CC BY sets are small and
do not say how their labels were made.

## Ranked summary

| # | Dataset | Where, when, who | Pneumonia label | Access | Verdict |
|---|---|---|---|---|---|
| 1 | FORA | Istanbul Medipol University hospitals, Turkey, 2008–2026; newborns to older adults | Labels extracted from reports by a language model; "Pneumonia" is one of them, asserted in 0.36 % of studies ([counts](#fora-label-counts)) | Hugging Face form, approved automatically | (b) now; (a) only if the providers agree to a published model |
| 2 | ReXGradient-160K | 3 US health systems (79 sites); all ages | None: free-text reports only | Hugging Face form, approved automatically | (b) |
| 3 | PadChest, unused archives | Hospital San Juan, Alicante, Spain, 2009–2017; adults in this project | Physician-coded report labels (already in use) | BIMCV form (already granted once) | (b): a fresh test (stage 4) |
| 4 | Epic Chittagong | Bangladesh, 2025 | Normal / Pneumonia folders; labelling not described | Open download | (a) by licence, only after the checks below |
| 5 | ViX-Ray | Vietnam Military Hospital 175; mean age about 69 | None: Vietnamese radiologist reports | Open download | (b), low priority |

## 1. FORA (Turkey)

| | |
|---|---|
| Population | Routine care at Istanbul Medipol University hospitals, 2008–2026; "newborns to older adults"; 66,177 of the 286,561 studies are paediatric (under 18) |
| Size | 302,772 radiographs, 286,561 studies, 193,667 patients; 219,940 PA, 37,398 AP, 14,672 lateral and 30,762 other or unclassified frontal images |
| Images | Native matrix (median 2,540 × 2,631), 10–16-bit, stored as 16-bit lossless JPEG-LS (`.jls`) with MONOCHROME1 already inverted; 1.80 TB in 98 batches of 4 ZIP files, each batch holding whole patients, so a subset can be downloaded |
| Metadata | Age, sex, view, scanner manufacturer and model, pixel spacing, exposure; no absolute dates |
| Reports | Anonymised and translated from Turkish into English; clinical information, technique, comparison, findings, impression |
| Labels | 311 findings in 16 categories, extracted from the findings and impression by Gemma-4-31B-it in three passes (asserted 1, uncertain −1, denied 0, unmentioned empty); 129 findings have at least 50 positive training studies. Mined from reports, like CheXpert's labels |
| Pneumonia | A finding named "Pneumonia", plus subtypes such as "Bronchopneumonia" and "Lobar pneumonia". Rare: see [FORA label counts](#fora-label-counts) |
| Splits | By patient: training (173,865 patients) and validation (19,802 patients, in batches 01, 09, 15, 26, 33, 59, 60, 62, 68 and 85); no separate test split |
| Access | Hugging Face gate, approved automatically after first and last name, institution, role, e-mail and a terms checkbox; no reference or supervisor |
| Licence | CC BY-NC-SA 4.0 plus the gate's terms: academic, research and educational use only; no commercial use without permission; no redistribution of the dataset or any part of it; cite the paper; no claim of ownership or exclusive rights over the dataset or derivatives; derived data shared only within the privacy terms. Trained models are not mentioned; the providers publish their own chest X-ray model weights in the same repository |
| Overlap | None with the data used here (another country), and not among RAD-DINO's pre-training sets |
| Source | [Dataset card](https://huggingface.co/datasets/Forithmus/FORA) (revision `42772df`, 26 November 2026; released 25 November 2026). Er S., Turkbey U., Gür A. et al. (2026). *Reliable and grounded reporting of any computed tomography scan with FORA.* [arXiv:2611.32823](https://arxiv.org/abs/2611.32823) |

Why it ranks first: it is the only candidate that is large, recent and from a new country. It
covers both children and adults, records the scanner for every image (useful for per-machine
analysis, as with PadChest and the browser's per-machine profiles), and needs no reference.

Caveats:
- The labels were extracted by a language model from machine-translated reports, so they are
  noisier than PadChest's physician-coded labels.
- If FORA trained the released model: it is unsettled whether model weights count as adapted
  material under CC BY-NC-SA. If they do, the weights would have to be released under CC
  BY-NC-SA 4.0 instead of today's research-and-education-only terms. Ask the providers before
  publishing such a model.

### FORA label counts

Counted on 11 December 2026, after the owner accepted the terms, from the label table, the
splits and the per-image metadata only (207 MB at revision `42772df`; no image and no report was
downloaded). Aggregates only.

Study level, all 286,561 studies (a label comes from the study's report, so it applies to every
image of the study):

| Finding | Asserted | Uncertain | Denied |
|---|---:|---:|---:|
| Pneumonia | 1,021 | 4,141 | 9,537 |
| Bronchopneumonia | 185 | 406 | 1 |
| Viral pneumonia pattern (general, non-COVID) | 19 | 173 | 0 |
| Lobar pneumonia | 14 | 26 | 0 |
| Round pneumonia | 14 | 33 | 0 |
| COVID-19 pneumonia pattern | 12 | 82 | 1 |
| Consolidation | 8,479 | 1,325 | 89,507 |
| Lung opacity (airspace opacity, NOS) | 13,507 | 1,135 | 9,336 |
| Ground-glass opacity | 3,278 | 255 | 6 |
| No finding / normal study | 84,652 | 11 | 11 |

"Pneumonia" or an infectious subtype (lobar, broncho-, round, necrotising, aspiration, viral
pattern, pneumocystis) is asserted in 1,249 studies (0.44 %; in 228 of them only the subtype is
asserted), and asserted or uncertain in 6,039 (2.1 %).

Patients with at least one frontal image (PA, AP, or frontal of unknown projection), by age at
the examination:

| Split | Age | Patients | With an asserted pneumonia study | Asserted or uncertain | With a "no finding" study |
|---|---|---:|---:|---:|---:|
| Training | under 18 | 38,246 | 408 | 1,865 | 13,704 |
| Training | 18 or over | 133,427 | 310 | 1,882 | 50,753 |
| Validation | under 18 | 4,399 | 50 | 235 | 1,551 |
| Validation | 18 or over | 15,141 | 32 | 171 | 5,853 |
| Both | not recorded | 2,655 | 131 | 365 | 323 |

What this means for a test:
- The radiologists rarely name pneumonia: consolidation is asserted eight times as often. A
  positive here means that the report named pneumonia, and some pneumonia described only as
  consolidation or opacity will sit among the negatives. The pre-registration has to define
  positives and negatives with this in mind, for example by keeping uncertain studies out of the
  primary analysis and reporting the look-alikes separately, as for PadChest.
- The validation split alone is too small: 50 children and 32 adults with asserted pneumonia,
  below PadChest's call-off line of 200. This project never trains on FORA, so a test can draw
  from all 98 batches: about 460 children and 340 adults, close to PadChest's 402.
- Every batch holds positives, so whole batches would mean most of the 1.8 TB. The ZIPs are
  served from a CDN that accepts HTTP Range requests (checked with a HEAD request, nothing
  downloaded), so the selected images can be read out of the remote ZIPs one at a time, as
  `data/remote_zip.py` already does for CheXpert. Images average about 6 MB, so 10,000 images
  come to about 60 GB.

## 2. ReXGradient-160K (USA)

| | |
|---|---|
| Population | 3 US health systems with 79 medical sites; data given to Harvard by Gradient Health. The age table starts at 0–20; about half of the patients are 40–80 |
| Size | 273,004 images, 160,000 studies, 109,487 patients. Training: 140,000 studies (238,968 images, 95,716 patients). Validation: 10,000 (17,007, 6,964). Public test: 10,000 (17,029, 6,807). A private test of 10,000 studies is kept for the ReXrank benchmark |
| Images | PNG, downsampled to 25 % of the original size |
| Labels | None: reports with indication, comparison, findings and impression. A pneumonia label would have to be mined from the reports here |
| Years | Not stated |
| Access | Hugging Face gate, approved automatically after name, institution, e-mail and a checkbox that counts as signing the agreement |
| Licence | Non-Commercial Data Access and Use Agreement v.1 (7 April 2025): non-commercial research only, no clinical use; download only the part your project needs; never disclose or distribute the data to third parties; destroy outdated copies; you may have to confirm that the use agrees with your obligations to your institution; Massachusetts law. Trained models are not mentioned |
| Overlap | None known (a separate data provider), and not among RAD-DINO's pre-training sets |
| Source | [Dataset card and agreement](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K) (revision `b9277dd`). Zhang X. et al. (2025). *ReXGradient-160K: A Large-Scale Publicly Available Dataset of Chest Radiographs with Free-text Reports.* [arXiv:2505.00228](https://arxiv.org/abs/2505.00228) |

Use: download only the public test split, label pneumonia from its reports with a rule fixed in
advance, and test locally. The agreement does not mention models and forbids sharing the data,
so do not publish a model trained on it without asking first.

## 3. PadChest, archives not used yet (stage 4)

The lock box used 8 of PadChest's 52 archives and is spent. A new sample drawn from unused
archives by a rule fixed in advance, excluding every patient already in the opened test, would
give a fresh adult test at the same hospital. Access needs the BIMCV form again for the link,
and the same research use agreement applies (see [DATASETS.md](DATASETS.md)). Verdict (b).

## 4. Epic Chittagong (Bangladesh)

| | |
|---|---|
| Source | "Epic Chittagong, Bangladesh", 2025; uploaded from the National Institute of Textile Engineering and Research and the University of Dhaka |
| Size | 3,355 images. Training: 321 normal, 321 pneumonia. Test: 1,363 normal, 1,350 pneumonia |
| Labels | Two folders; who labelled the images, and how, is not stated |
| Age, sex, scanner | Not stated |
| Images | JPEG or PNG, grayscale, described as raw and unprocessed |
| Licence | CC BY 4.0 (attribution only): a model trained on it may be published with credit |
| Source | [Mendeley Data, version 4](https://data.mendeley.com/datasets/wndbd5r26y/4), doi:10.17632/wndbd5r26y.4, published 3 July 2026 |

Its licence is the cleanest of all the candidates, but little is known about where the images
and labels come from. Before any use:
- ask the authors who labelled the images;
- check for near-duplicates of Kermany and RSNA images (many "new" pneumonia sets reuse them;
  see finding 4 in [DATASETS.md](DATASETS.md));
- look for shortcuts that separate the two folders (devices, image sizes, text markers), using
  aggregate statistics only.

## 5. ViX-Ray (Vietnam)

| | |
|---|---|
| Source | Vietnam Military Hospital 175; collected under IRB approval |
| Size | 5,400 PA images (training 4,320, validation 540, test 540); mean age about 69–70 |
| Labels | None: findings and impressions in Vietnamese, written by certified radiologists. "Pulmonary infiltrates/consolidations" is among the most common diagnoses; no pneumonia count is given |
| Access | Open, no form |
| Licence | The card's text says CC BY-NC-SA 4.0; its metadata says CC BY-NC 4.0 |
| Overlap | Not one of the VinDr hospitals (Hospital 108 and Hanoi Medical University Hospital for VinDr-CXR; Phu Tho for VinDr-PCXR) |
| Source | [Dataset card](https://huggingface.co/datasets/MilitaryHospital175/VNMedical_bv175) (revision `28aa226`). [arXiv:2603.15513](https://arxiv.org/abs/2603.15513), LREC 2026 |

Small, adults only, and the labels would have to be mined from Vietnamese text. Worth it only if
the pneumonia count turns out to be large enough. Verdict (b), low priority.

## Not usable (c)

| Dataset | Why not | Source |
|---|---|---|
| TAIX-Ray: University Hospital Aachen, Germany; about 200,000 bedside radiographs of about 50,000 ICU patients, 2010–2024 | No pneumonia label: radiologists graded cardiomegaly, pulmonary congestion, pleural effusion, pulmonary opacities and atelectasis. Open, CC BY 4.0 | [Dataset card](https://huggingface.co/datasets/TLAIM/TAIX-Ray) (revision `7f43720`) |
| BIMCV-COVID19+: Valencian Region, Spain | COVID-19 patients only, and COVID-era data answer a different question (2026-12-09). Its research use agreement does encourage sharing model weights | [GitHub](https://github.com/BIMCV-CSUSP/BIMCV-COVID-19), [agreement](https://github.com/BIMCV-CSUSP/BIMCV-COVID-19/blob/master/BIMCV-COVID19%2B/LICENSE.md) |
| BIMCV "padchest-covid" | Subgroups of PadChest (pneumonia, infiltrates, controls), so it overlaps PadChest | Same GitHub README |
| VinBigData challenge on Kaggle | A part of VinDr-CXR (Hospital 108 and HMUH): training on it would end the postponed VinDr-CXR lock box's premise of an unseen hospital | [VinDr-CXR on PhysioNet](https://physionet.org/content/vindr-cxr/1.0.0/) |
| Pneumonia Chest X-ray Dataset (2023–2024): a hospital in Pakistan | 1,345 pneumonia images and no negatives: no AUROC, and a site with only positives would teach a site shortcut | [Mendeley Data](https://data.mendeley.com/datasets/8cm4ffk7b4/1) |
| Bhopal, India | 504 images (204 normal, 300 pneumonia) from several pathology labs; labelling not described | [Mendeley Data](https://data.mendeley.com/datasets/kpg5yz77gj) |
| RSUA: Airlangga University Hospital | 53 validated pneumonia images, converted from DICOM to BMP, together with COVID-19 images | [Mendeley Data](https://data.mendeley.com/datasets/2jg8vfdmpm) |
| Child Pneumonia: Sirajganj, Bangladesh | 282 smartphone photographs of radiographs | [Mendeley Data](https://data.mendeley.com/datasets/3tx8xymdsv/1) |
| Kilifi, Kenya: WHO reading standards in a pneumococcal vaccine study, 2006–2014 | Restricted, managed access through a data governance committee; a quantitative reliability dataset | [LSHTM Data Compass](https://datacompass.lshtm.ac.uk/id/eprint/1377/) |

## Ruled out on 9 December 2026 (not redone)

- PhysioNet's credentialed sets ([MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/)
  and everything derived from it, [BRAX](https://physionet.org/content/brax/1.1.0/), CAD-Chest,
  VinDr-CXR): credentialing needs a supervisor's reference. VinDr-CXR stays the postponed lock
  box ([preregistration_vindr_cxr.md](preregistration_vindr_cxr.md)).
- cxr-phone: phone photographs of MIMIC-CXR images shown on screens.
- [SIIM-FISABIO-RSNA COVID-19](https://www.kaggle.com/competitions/siim-covid19-detection) and
  sets of COVID-19 patients only: COVID-era data, a different question.
- [Open-i](https://openi.nlm.nih.gov/) (Indiana University): clean, but only a few dozen
  pneumonia cases.
- Sets derived from NIH ChestX-ray14, and compilations on Kaggle or Hugging Face: contaminated
  (RSNA is a subset of NIH; the compilations contain Kermany and RSNA images).
- PadChest: in use, and its lock box is spent (see section 3 for unused archives).

Out of scope: datasets built for one other disease (tuberculosis, nodules, pneumothorax,
fractures), teaching collections and image compilations. The earlier search found no public
Turkish chest X-ray dataset; FORA, released on 25 November 2026, is the first one found.

## Recommendation

1. **FORA first**, in steps that each need the owner's go-ahead:
   1. The owner accepts the terms on Hugging Face (approval is automatic).
   2. Download only the label tables and splits, no images. Count pneumonia-positive studies by
      split and age group, aggregates only. Done on 11 December 2026: see
      [FORA label counts](#fora-label-counts).
   3. The validation batches alone hold too few positives, so draw the test from all batches
      and fetch only the selected images. Pre-register the test before fetching any image. It
      would be the first test that includes both children and adults from one new hospital
      group, and the first adult test that RAD-DINO did not see during pre-training.
   4. Training the released model on FORA's training split only after the providers agree that
      such a model may be published, and under which licence.
2. **ReXGradient-160K public test** as a second external test (USA, several sites), after the
   same counting step and a labelling rule fixed in advance. Local only.
3. **PadChest's unused archives** (stage 4) if another test at the same Spanish hospital is
   wanted. For a new hospital, FORA is the better use of the effort.
4. **Epic Chittagong** only after its authors explain the labelling and the duplicate check
   passes.

Every new set follows the same rules as PadChest: it stays on this computer, only aggregate
results are published, its images never go into the repository, the demo or posts, and a test
is pre-registered before any image is downloaded. The released model stays the Kermany + RSNA
ConvNeXt until a candidate passes these steps.
