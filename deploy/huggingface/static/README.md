---
title: Pneumonia CXR Assistant
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Chest X-ray pneumonia AI with Grad-CAM, runs in your browser
models:
  - emir-mutlu/pneumonia-cxr-convnext
tags:
  - medical-imaging
  - chest-x-ray
  - pneumonia
  - grad-cam
  - explainable-ai
  - onnx
---

# Chest X-ray Pneumonia Assistant

Research prototype of an AI decision-support viewer for pneumonia on frontal chest X-rays.
**Everything runs in your browser** with ONNX Runtime Web: images are never uploaded to a server.

Upload a PNG or JPEG image, or pick one of the sample studies, to get:

* a **calibrated probability** of pneumonia with the decision threshold,
* a **Grad-CAM heatmap** and the lung zone with the strongest evidence. Grad-CAM is computed
  in closed form inside the ONNX graph, so no backward pass is needed in the browser,
* the model's **validated performance** on its two training hospitals,
* **Your hospital**: drop your own labelled X-rays (pneumonia / no pneumonia) to measure the
  model at your site (AUROC with 95 % CI, ROC curve) and set a local threshold for the
  sensitivity you choose. Sensitivity and specificity come with 95 % confidence intervals, and
  the page says how many pneumonia cases you need (at least 35 for a 90 % target) and warns when
  there are fewer. Cases collected separately can be corrected to your hospital's pneumonia
  share. Profiles are saved per hospital or X-ray machine, apply to every later study and can be
  downloaded for the API. The X-rays stay in your browser.

The model in this demo on test sets from six hospitals (AUROC: 1.0 = perfect ranking, 0.5 =
chance):

| Held-out test set | AUROC (95 % CI) | Sensitivity | Specificity |
|---|---|---:|---:|
| Kermany, pediatric (Guangzhou) | 0.990 (0.982–0.995) | 0.995 | 0.838 |
| RSNA, adult (NIH) | 0.890 (0.877–0.903) | 0.691 | 0.878 |
| VinDr-PCXR, pediatric (Vietnam), never seen in training | 0.746 (0.702–0.789) | 0.071 | 0.993 |
| CheXpert, adult (Stanford), never seen in training | 0.763 (0.738–0.784) | 0.404 | 0.893 |
| PadChest, adult (Spain), never seen in training, pre-registered and tested once | 0.779 (0.755–0.801) | 0.179 | 0.977 |
| FORA, pediatric (Turkey), never seen in training, pre-registered and tested once | 0.829 (0.810–0.848) | 0.341 | 0.944 |
| FORA, adult (Turkey), never seen in training, pre-registered and tested once | 0.941 (0.927–0.954) | 0.496 | 0.983 |

At the four hospitals it never saw, the model still ranks cases well above chance (AUROC
0.75–0.94), but its stored threshold, chosen on the training hospitals, catches only 7–50 % of
pneumonia cases there. That is what **Your hospital** above is for (or `pneumo calibrate` in the
repository): simulated at all four of those hospitals, 500 local labelled X-rays bring
sensitivity back to about 90 %, at a specificity that depends on the hospital (0.30–0.86).

**A stronger model is ready, but not yet fast enough for the browser.** RAD-DINO 448, trained on
the same public data, beat this model on all six test sets it was scored on, including the
pre-registered Turkish test: AUROC 0.905 for children and 0.967 for adults (this model: 0.829 and
0.941). In the browser it is still about 18 times slower, so the demo keeps this model for now. A
research model also trained with restricted data from Vietnam and Stanford reaches 0.844 and
0.875 at those hospitals, 0.833 in Spain and 0.909 / 0.968 in Turkey. It is not deployed here,
because that data's terms do not clearly allow sharing models trained on it.

Model: [emir-mutlu/pneumonia-cxr-convnext](https://huggingface.co/emir-mutlu/pneumonia-cxr-convnext),
ConvNeXt-Tiny fine-tuned on 24,928 chest X-rays with patient-level splits. The first visit
downloads the model once (~57 MB).

**Not a medical device.** Do not use for diagnosis, triage or treatment decisions.

Code, training pipeline and evaluation:
[github.com/emir-mutlu/pneumonia-cxr-detection](https://github.com/emir-mutlu/pneumonia-cxr-detection)

Sample images: Kermany et al. 2018 (CC BY 4.0); RSNA-STR Pneumonia Detection Challenge 2018,
images provided by the NIH Clinical Center. See `examples/README.md` for attribution.
