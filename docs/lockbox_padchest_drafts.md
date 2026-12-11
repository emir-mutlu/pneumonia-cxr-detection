# README drafts for the PadChest lock box, written before opening

**Written:** 10 December 2026, while the archives were downloading and before any model scored a
PadChest image. Part of the [pre-registration](preregistration_padchest.md).

These are the texts the README will use, fixed in advance so that the write-up does not bend to
the result. After opening, the placeholders in `{braces}` are filled from
`reports/lockbox_padchest.md`, the block for each rule that fired is used, and the others are
dropped. Wording may be shortened or corrected for grammar, but a claim may not be added, removed
or strengthened. Any other change is listed at the end of this file with its reason.

The section goes into the README after "6. The X-ray machine matters, even inside one hospital".

---

## Common part (always used)

### 7. One test at a hospital none of the models had seen

Every number above comes from test sets that had been looked at many times: more than ten
decisions (architecture, input size, which hospitals to add, fine-tuning) were made with them in
view. Each decision was reasonable on its own, but picking the best-looking of many candidates
makes the winner's numbers slightly optimistic. The four-hospital models also have no external
result at all: their test sets come from hospitals they trained on.

So four candidates were frozen (their checkpoints' SHA-256 recorded) and tested **once** on a
fifth hospital, with the questions, statistics and decision rules written down and committed
before any of its files were downloaded ([pre-registration](docs/preregistration_padchest.md)).
The test set is PadChest (Hospital San Juan, Alicante, Spain, 2009–2017): {N_IMAGES} adults, one
frontal X-ray each, {N_PNEUMONIA} with pneumonia, labels from the radiologists' reports coded by
physicians.

| Model | Trained on | PadChest AUROC (95 % CI) | vs X-rays with no finding | Sensitivity / specificity at its own threshold | ECE |
|---|---|---|---|---|---|
| Released (ConvNeXt-T) | Kermany, RSNA | {AUC_released} | {NF_released} | {SS_released} | {ECE_released} |
| ConvNeXt-T | 4 hospitals | {AUC_convnext4} | {NF_convnext4} | {SS_convnext4} | {ECE_convnext4} |
| RAD-DINO, 448 px | 4 hospitals | {AUC_raddino} | {NF_raddino} | {SS_raddino} | {ECE_raddino} |
| RAD-DINO, 448 px, adapted to VinDr-PCXR ("best") | 4 hospitals, then Vietnamese children | {AUC_best} | {NF_best} | {SS_best} | {ECE_best} |

| Question (paired AUROC difference) | Difference (95 % CI) | Verdict |
|---|---|---|
| Best − released: better at a new hospital? | {D_primary} | {V_primary} |
| RAD-DINO − ConvNeXt (same 4 hospitals): does the backbone's advantage hold? | {D_backbone} | {V_backbone} |
| Best − RAD-DINO: does the children's adaptation hurt adults? | {D_adapt} | {V_adapt} |
| 4-hospital ConvNeXt − released (neither saw PadChest in any form) | {D_convnext} | {V_convnext} |

A difference counts only when its 95 % CI excludes zero. With about 400 pneumonia cases the test
detects a gain of about 0.03 between the best and the released model; a smaller true gain can
come out as "no detectable difference".

**Caveat, whatever the result:** RAD-DINO's self-supervised pre-training used PadChest's images
(not its labels), as it used CheXpert's and the NIH images behind RSNA. That may favour the two
RAD-DINO models here; the ConvNeXt comparison is free of it.

---

## Block R1 (primary better, adaptation not worse)

**The improvements carry over to a new hospital.** On Spanish adults none of the models trained
on, the best model beats the released one by {D_primary_short} AUROC, and the adaptation to
Vietnamese children costs adults nothing measurable ({D_adapt_short}). It becomes the project's
final model. Part of its lead may come from RAD-DINO having seen these images in pre-training; the
ConvNeXt pair, which saw nothing of PadChest, moved by {D_convnext_short}.

## Block R2 (adaptation worse)

**The adaptation to children hurts adults** ({D_adapt_short}). For new adult hospitals the
recommended model is {R2_FALLBACK}; the VinDr-PCXR-adapted model is for children's hospitals only.

## Block R3 (RAD-DINO not better than the 4-hospital ConvNeXt)

**RAD-DINO's advantage over ConvNeXt is not confirmed at a new hospital** ({D_backbone_short};
on the training hospitals it was 0.844 vs 0.817 and 0.875 vs 0.842). The 4-hospital ConvNeXt stays
a candidate, and the release plan is reconsidered.

## Block R4 (primary not better)

**The improvements are not shown at a new hospital.** On Spanish adults none of the models trained
on, the best model scores {AUC_best_short} against the released model's {AUC_released_short}
({D_primary_short}, {V_primary}). The gains reported for it (VinDr-PCXR 0.746 → 0.851, CheXpert
0.763 → 0.875) were measured on other patients of hospitals it trained on, and this README makes
no claim that they hold elsewhere. A true gain smaller than about 0.03 is not ruled out.

## Descriptive sentence (always used)

At its own threshold each model reaches a sensitivity of {SENS_RANGE} at this hospital. With 200
of the hospital's own labelled X-rays, the demo's calibration panel brings {FINAL_MODEL} (the model
the decision rules leave in place) to a median sensitivity of {SENS_AFTER_200} at a specificity of {SPEC_AFTER_200} (200
simulated samples). Look-alike findings that cause the most false alarms: {TOP_LOOKALIKES}.

---

## Changes after opening

Filled in on 11 December 2026 from `reports/lockbox_padchest.md` (section 7 of the README). Only
rule R2 fired, so the R1, R3 and R4 blocks were dropped. Changes to the texts above, with reasons:

1. R2 block: `{R2_FALLBACK}` reads "RAD-DINO 448 trained on the four hospitals
   (`multi4_rad_dino_448`; its weights derive from restricted data and are not published)". The
   note on publication keeps readers from looking for weights the README says are not released.
2. Descriptive sentence: "the demo's calibration panel brings" became "the recalibration behind
   the demo's calibration panel (Platt scaling and a local threshold) brings", because the demo
   runs the released model, not RAD-DINO.
3. Descriptive sentence: "(the model the decision rules leave in place)" gained "for adult
   hospitals", because R2 keeps the adapted model for children's hospitals.
4. Descriptive sentence: added the middle 95 % of the simulated sensitivities (0.48–1.00) and why
   it is wide (about six pneumonia cases in 200 X-rays). This adds uncertainty, not a claim: the
   median alone would overstate how reliable recalibration on 200 X-rays is.
5. Descriptive sentence: `{TOP_LOOKALIKES}` is ranked by the pre-registered measure, the AUROC of
   pneumonia against X-rays carrying each other finding (findings with at least 50 such X-rays),
   for the model the sentence names; the measure and its values are given in parentheses. Ranking
   by the share of such X-rays flagged at the model's own threshold gives the same three.
6. Common part: a link to this file next to the pre-registration link, and a link to the full
   result at the end of the section.
7. Outside section 7, factual additions without a verdict: a PadChest row in the released model's
   tables (README and MODEL_CARD.md), PadChest as the third test-only hospital in the comparison
   table and the Data section, PadChest's numbers in the Limitations of both files, a Limitations
   bullet on PadChest's report-based labels and RAD-DINO's pre-training, RAD-DINO in Method, and
   the PadChest and RAD-DINO citations.
