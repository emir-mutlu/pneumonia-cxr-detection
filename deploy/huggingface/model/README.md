---
license: other
license_name: research-and-education-only
license_link: https://github.com/emir-mutlu/pneumonia-cxr-detection/blob/main/LICENSE
library_name: onnx
pipeline_tag: image-classification
datasets:
  - hf-vision/chest-xray-pneumonia
metrics:
  - roc_auc
tags:
  - medical-imaging
  - chest-x-ray
  - pneumonia
  - grad-cam
  - explainable-ai
  - convnext
  - onnx
---

# Pneumonia detection from chest X-rays (ConvNeXt-Tiny, ONNX)

Binary classifier (pneumonia vs. no pneumonia) for frontal chest radiographs. The ONNX graph
includes input normalisation, temperature scaling and a closed-form **Grad-CAM**, so a single
forward pass returns both the calibrated probability and the explanation map. It runs in
ONNX Runtime on a server or in the browser.

**Live demo (runs in your browser):** [emir-mutlu/pneumonia-cxr-detection](https://huggingface.co/spaces/emir-mutlu/pneumonia-cxr-detection)
**Code, training and evaluation:** [github.com/emir-mutlu/pneumonia-cxr-detection](https://github.com/emir-mutlu/pneumonia-cxr-detection)

> **Not a medical device.** Research and education only; not for diagnosis, triage or treatment.

## Files

| File | Content |
|---|---|
| `model_browser.onnx` | inputs `image` float32 (N, 1, 224, 224) in [0, 1]; outputs `probability` (N,) and `cam` (N, 224, 224) in [0, 1] |
| `model_meta.json` | decision threshold (0.576), temperature, pre-processing sizes, test metrics |

Weights are stored in float16 and cast to float32 when the session is created. All computation
runs in float32, and test AUROC is identical to the float32 model.

## Pre-processing

Convert to 8-bit grayscale, then resize the whole image (no crop) to 256 × 256 and to
224 × 224 with anti-aliased bilinear interpolation (Pillow `BILINEAR`), and scale to [0, 1].
Predict pneumonia when `probability >= threshold` from `model_meta.json`.

```python
import json, numpy as np, onnxruntime as ort
from PIL import Image

meta = json.load(open("model_meta.json"))
img = Image.open("cxr.png").convert("L").resize((256, 256), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
x = (np.asarray(img, dtype=np.float32) / 255)[None, None]
prob, cam = ort.InferenceSession("model_browser.onnx").run(None, {"image": x})
print(prob[0], prob[0] >= meta["threshold"])
```

## Training data and evaluation

Fine-tuned from ConvNeXt-Tiny (ImageNet-22k) on 24,928 images. Two independent sources were
combined, with patient-level splits:

* Kermany et al. pediatric chest X-rays (Guangzhou, CC BY 4.0).
* RSNA Pneumonia Detection Challenge 2018 adult chest X-rays (NIH Clinical Center). This set's
  images map to only 12,233 patients; the splits use the true NIH patient id.

| Held-out test set | Images (patients) | AUROC (95 % CI) | Sensitivity | Specificity | ECE |
|---|---:|---|---:|---:|---:|
| Kermany, pediatric | 624 (427) | 0.990 (0.982–0.995) | 0.995 | 0.838 | 0.068 |
| RSNA, adult | 6,133 (2,446) | 0.890 (0.877–0.903) | 0.691 | 0.878 | 0.068 |
| VinDr-PCXR, pediatric, Vietnam (never seen in training) | 1,397 (n/a) | 0.746 (0.702–0.789) | 0.071 | 0.993 | 0.083 |
| CheXpert, adult, Stanford (never seen in training) | 1,615 (1,615) | 0.763 (0.738–0.784) | 0.404 | 0.893 | 0.095 |
| PadChest, adult, Spain (never seen in training; pre-registered, tested once) | 12,976 (12,976) | 0.779 (0.755–0.801) | 0.179 | 0.977 | 0.041 |
| FORA, pediatric, Turkey (never seen in training; pre-registered, tested once) | 4,458 (4,458) | 0.829 (0.810–0.848) | 0.341 | 0.944 | 0.051 |
| FORA, adult, Turkey (never seen in training; pre-registered, tested once) | 4,339 (4,339) | 0.941 (0.927–0.954) | 0.496 | 0.983 | 0.012 |

CIs come from a patient-clustered bootstrap (image-level for VinDr-PCXR, which has no patient
ids). The CheXpert test set is enriched to 38 % pneumonia. The PadChest test (3.1 % pneumonia)
was fixed in advance and run once, together with three research models; see section 7 of the
GitHub README. The FORA test (Istanbul Medipol University hospitals; every patient whose report
named pneumonia and 4,000 others per age group, so 10 % and 8 % pneumonia) was also fixed in
advance and run once, with four research models; see section 9. There a RAD-DINO 448 trained on
the same public data had a higher AUROC for both age groups: 0.905 for children and 0.967 for
adults (+0.076 and +0.026, both 95 % CIs above zero). It is not in the demo yet because it is still
about 18 times slower in the browser. Grad-CAM peaks fall inside radiologist boxes for 76.5 % of
RSNA test pneumonia images (random point: 12.4 %).

### Research variants (not released)

The same recipe trained with the two external hospitals' own data, with a threshold per
hospital, shows what local data buys: AUROC 0.992 / 0.883 / 0.817 / 0.842 on Kermany / RSNA /
VinDr-PCXR / CheXpert, with most of the Stanford gain coming from telling pneumonia apart from
edema, effusion and consolidation. RAD-DINO 448 trained on the same four hospitals is stronger
still: 0.993 / 0.898 / 0.844 / 0.875, and in the two pre-registered tests at hospitals it never
saw, 0.833 in Spain (this model: 0.779) and 0.909 / 0.968 for children / adults in Turkey (this
model: 0.829 / 0.941). Their weights are not released because they derive from restricted data.
The model in this repository is the public-data one in the table above.

## Limitations

* Two training hospitals only. At the four hospitals it never saw, AUROC is 0.746 (Vietnamese
  children), 0.763 (Stanford adults), 0.779 (Spanish adults) and 0.829 / 0.941 (Turkish children /
  adults), and the stored threshold finds only 7 %, 40 %, 18 % and 34 % / 50 % of pneumonia cases.
  Validate and recalibrate on local data before any use (`pneumo calibrate` in the GitHub
  repository, or "Your hospital" in the demo Space, which runs in the browser); simulated at all
  four, 500 local X-rays bring sensitivity back to about 90 %.
* One global threshold: sensitivity is much lower in adults (0.69) than in children (0.995).
  Lower still in patients aged 60+ and on PA views.
* AP (bedside) views carry more disease; part of the adult AUROC comes from view-related cues.
* Labels differ between sources (clinical pneumonia vs. radiographic lung opacity).

Full model card: [MODEL_CARD.md](https://github.com/emir-mutlu/pneumonia-cxr-detection/blob/main/MODEL_CARD.md).

## Citations

Kermany et al., Cell 2018 (doi:10.17632/rscbjbr9sj.2); Wang et al., ChestX-ray8, CVPR 2017;
Shih et al., Radiology: AI 2019 (doi:10.1148/ryai.2019180041); Liu et al., ConvNeXt, CVPR 2022.
External test sets: Pham, Tran & Nguyen, VinDr-PCXR, PhysioNet 2022 (doi:10.13026/k8qc-na36);
Irvin et al., CheXpert, AAAI 2019, with CheXpert Plus (Chambon et al., 2024); Bustos et al.,
PadChest, Medical Image Analysis 2020 (doi:10.1016/j.media.2020.101797); Er et al., FORA, arXiv
2026 (arXiv:2611.32823).
