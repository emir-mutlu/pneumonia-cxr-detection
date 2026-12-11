# README drafts for the FORA lock box, written before opening

**Written:** 11 December 2026, while the selected images were downloading and before any model
scored a FORA image. Part of the [pre-registration](preregistration_fora.md).

These are the texts the README will use, fixed in advance so that the write-up does not bend to
the result. After opening, the placeholders in `{braces}` are filled from
`reports/lockbox_fora.md`, the block for each rule that fired is used, and the others are dropped.
Wording may be shortened or corrected for grammar, but a claim may not be added, removed or
strengthened. Any other change is listed at the end of this file with its reason.

The section goes into the README after "8. A stronger model for the demo, from public data only?".
`{D_…}` placeholders are paired AUROC differences with their 95 % CI, written as in section 7
(for example "+0.012 (−0.004 to +0.028)"); `{V_…}` are the verdicts ("better", "worse", "no
detectable difference"); the `c` and `a` in a name stand for children and adults.

---

## Common part (always used)

### 9. A second one-time test: children and adults in Turkey

Section 8's candidate was better on all four test sets, but those test sets had been looked at for
many decisions, and RAD-DINO had seen two of them in its pre-training. Section 7's advice to use
the children's adaptation for children's hospitals had never been tested on children at a hospital
the model had not trained on. So five frozen models, the four of section 7 and section 8's candidate, were tested **once**
at a sixth hospital, with the questions, statistics and decision rules committed before any of its
images were fetched ([pre-registration](docs/preregistration_fora.md),
[README texts written before opening](docs/lockbox_fora_drafts.md)).

The test set comes from FORA (Istanbul Medipol University hospitals, Turkey): {N_c} children
({N_PNEU_c} with pneumonia) and {N_a} adults ({N_PNEU_a} with pneumonia), one frontal X-ray each:
every patient whose report named pneumonia, and 4,000 others per age group drawn at random. The
labels were extracted by a language model from the translated reports. No model had seen these
images in any form, RAD-DINO's pre-training included. Children and adults were analysed
separately.

| Model | Trained on | Children: AUROC (95 % CI) | Adults: AUROC (95 % CI) |
|---|---|---|---|
| Released (ConvNeXt-T) | Kermany, RSNA | {AUC_c_released} | {AUC_a_released} |
| RAD-DINO 448, public data (section 8) | Kermany, RSNA | {AUC_c_raddino_public} | {AUC_a_raddino_public} |
| ConvNeXt-T | 4 hospitals | {AUC_c_convnext4} | {AUC_a_convnext4} |
| RAD-DINO, 448 px | 4 hospitals | {AUC_c_raddino} | {AUC_a_raddino} |
| RAD-DINO, 448 px, adapted to VinDr-PCXR ("best") | 4 hospitals, then Vietnamese children | {AUC_c_best} | {AUC_a_best} |

| Question (paired AUROC difference) | Children | Adults |
|---|---|---|
| Public-data RAD-DINO − released: is section 8's candidate better at a new hospital? | {D_c_primary}, {V_c_primary} | {D_a_primary}, {V_a_primary} |
| Best − RAD-DINO (4 hospitals): does the children's adaptation help children, or hurt adults? | {D_c_adapt}, {V_c_adapt} | {D_a_adapt}, {V_a_adapt} |
| RAD-DINO − ConvNeXt (same 4 hospitals): does the backbone's advantage hold without pre-training overlap? | {D_c_backbone}, {V_c_backbone} | {D_a_backbone}, {V_a_backbone} |
| 4-hospital RAD-DINO − public-data RAD-DINO (descriptive) | {D_c_restricted} | {D_a_restricted} |
| 4-hospital ConvNeXt − released (descriptive) | {D_c_convnext} | {D_a_convnext} |

A difference counts only when its 95 % CI excludes zero. With about 460 children and 340 adults
with pneumonia, the test detects a difference of about 0.03 between the candidate and the released
model in either group; a smaller true gain can come out as "no detectable difference".

**Caveats, whatever the result:** the labels were mined by a language model from translated
reports, and the radiologists rarely wrote "pneumonia" (consolidation eight times as often), so
some pneumonia sits among the negatives; such label noise lowers every model's AUROC and blurs
differences. The test set is case-control: AUROC, sensitivity and specificity do not depend on the
share of cases, but PPV and NPV are given at the hospital's own prevalence.

---

## Block F1 (primary better in at least one group, worse in none)

**Section 8's candidate holds up at a new hospital, for {F1_GROUPS}.** It beats the released model
by {D_primary_short_list} AUROC on X-rays RAD-DINO had never seen, and is worse for no age group.
It stays the candidate for the demo; the next step is making it fast enough in the browser, under
its own pre-registered check. Any claim of better accuracy at new hospitals is limited to
{F1_GROUPS}.

## Block F2 (primary worse in any group)

**Section 8's candidate is worse than the released model for {F2_GROUPS} at a new hospital**
({D_primary_short_list}). A demo model must not be worse for any age group, so it is dropped as the
candidate and the demo keeps the ConvNeXt.

## Block F3 (primary not detectably different in every tested group)

**Section 8's gains are not confirmed at a new hospital.** For {TESTED_GROUPS} the candidate is not
detectably different from the released model ({D_primary_short_list}). It is dropped as the demo
candidate and the demo keeps the ConvNeXt. A true gain smaller than about 0.03 is not ruled out.

## Block F4, keep (children tested; the adaptation helps them)

**The adaptation to Vietnamese children also helps children in Turkey** ({D_c_adapt_short}). For
children's hospitals the recommended model stays the VinDr-PCXR-adapted RAD-DINO 448 (its weights
derive from restricted data and are not published).

## Block F4, withdraw (children tested; the adaptation does not help them)

**The adaptation to Vietnamese children does not help children in Turkey** ({D_c_adapt_short},
{V_c_adapt}). Section 7's advice to use it for children's hospitals is withdrawn: RAD-DINO 448
trained on the four hospitals (`multi4_rad_dino_448`; its weights derive from restricted data and
are not published) is recommended for children as for adults.

## Block F5 (one per group where RAD-DINO is not better than the 4-hospital ConvNeXt)

**RAD-DINO's advantage over ConvNeXt is not confirmed for {F5_GROUP} at a hospital outside its
pre-training** ({D_backbone_short}; on Spanish adults, whose images RAD-DINO had seen, it was +0.039).
The four-hospital ConvNeXt stays a candidate for {F5_GROUP}.

## Block C (a group called off; not expected)

**{CALLED_OFF_GROUP}: no answer.** After preparation fewer than 200 {CALLED_OFF_GROUP} with
pneumonia remained, so, as registered, none of the questions is answered for them.

## Descriptive sentences (always used)

At its own threshold the released model reaches a sensitivity of {SENS_c_released} for children
and {SENS_a_released} for adults, at a specificity of {SPEC_c_released} and {SPEC_a_released}. At
the hospital's own share of X-rays whose report named pneumonia ({PREV_c} of children's and
{PREV_a} of adults', uncertain reports left out), {PPV_c_released} and {PPV_a_released} of its
positive results are right. With 200 of the hospital's own labelled X-rays, recalibration (Platt
scaling and a local threshold, as in the demo's calibration panel) brings {FINAL_MODEL} to a median
sensitivity of {SENS_AFTER_200_c} for children and {SENS_AFTER_200_a} for adults, at a specificity
of {SPEC_AFTER_200_c} and {SPEC_AFTER_200_a} (200 simulated samples, drawn from the case-control
test set, so they hold more pneumonia cases than a random sample of the hospital's X-rays would).
Look-alike findings that cause the most false alarms: {TOP_LOOKALIKES}. In children's X-rays
where more than 40 % of the image is black (a small child inside the plate's large unexposed area,
which two of the hospital's four machine makes store as black; {BLACK_c} of children's X-rays,
against at most 0.6 % in any training source), {FINAL_MODEL}'s AUROC is {AUROC_BLACK_LARGE_c},
against {AUROC_BLACK_SMALL_c} for the other children's X-rays. Full result:
[reports/lockbox_fora.md](reports/lockbox_fora.md).

`{FINAL_MODEL}` is the public-data RAD-DINO 448 if F1 fired, otherwise the released model.
`{TOP_LOOKALIKES}` is ranked by the pre-registered measure, the AUROC of pneumonia against the
X-rays carrying each other finding (at least 50 such X-rays in the group), for `{FINAL_MODEL}`,
per group.

`{AUROC_BLACK_LARGE_c}` and `{AUROC_BLACK_SMALL_c}` are the children's subgroups
`black_area=large` and `black_area=small` in `reports/lockbox_fora.json`, for `{FINAL_MODEL}`;
`{BLACK_c}` is the share of children's images marked large in `data/processed/fora_summary.json`.
If either subgroup has fewer than 10 positives or 10 negatives, the sentence reads instead:
"Children's X-rays where more than 40 % of the image is black ({BLACK_c} of children's X-rays,
against at most 0.6 % in any training source) hold too few X-rays with pneumonia, or too few
without, to measure the model on them separately." (Added on 11 December 2026 after decoder check
2, before opening; see the pre-registration's Deviations.)

---

## Changes after opening

Filled in on 11 December 2026 from `reports/lockbox_fora.md` (section 9 of the README). Rules F1
and F4 fired (F4: the adaptation is not detectably better for children, so its recommendation is
withdrawn); F2, F3 and F5 did not, and no group was called off. So the blocks F2, F3, F4 keep, F5
and C were dropped. Changes to the texts above, with reasons:

1. Number format: differences are written as in this file's example, "+0.012 (−0.004 to +0.028)",
   which is the style of section 8's table (section 7 itself writes them in brackets). In running
   text, where that would nest parentheses, they are written in brackets, as in section 7's text:
   "+0.076 AUROC [+0.063, +0.090]".
2. Block F1: "by {D_primary_short_list} AUROC on X-rays RAD-DINO had never seen" became "by +0.076
   AUROC [+0.063, +0.090] for children and +0.026 [+0.016, +0.038] for adults, on X-rays RAD-DINO
   had never seen" (grammar, with both groups). Its last sentence is kept as written, although it
   names both groups, because dropping it would drop a limit.
3. Block F4, withdraw: "({D_c_adapt_short}, {V_c_adapt})" reads "(−0.001 AUROC [−0.003, +0.001],
   no detectable difference)".
4. Descriptive sentences: `{PREV_c}`, `{PREV_a}` and the PPVs are written as percentages (1.2 % and
   0.24 %; 6.7 % and 6.5 %), from the report's prevalence at the hospital and PPV at that
   prevalence. `{FINAL_MODEL}` is "the public-data RAD-DINO 448", as F1 fired; "{FINAL_MODEL}'s
   AUROC" became "the AUROC of the public-data RAD-DINO 448" (grammar).
5. Descriptive sentences: added the median number of pneumonia cases in the simulated local samples
   (20 children's and 16 adults' cases in 200) and the middle 95 % of the simulated sensitivities
   (0.72–0.98 and 0.64–0.99), as for PadChest. This adds uncertainty, not a claim: the median alone
   would overstate how reliable recalibration on 200 X-rays is, and the case counts show how far
   these samples are from 200 consecutive X-rays of the hospital (about 2 and 0.5 cases).
6. Descriptive sentences: `{TOP_LOOKALIKES}` is given per group: the three findings with the lowest
   AUROC of pneumonia against the X-rays carrying them (at least 50 such X-rays in the group), for
   the public-data RAD-DINO 448, with the measure and its values in parentheses, as for PadChest.
   FORA's finding "Lung Opacity (airspace opacity, NOS)" is written "lung opacity". The negatives
   whose report denied pneumonia, a pre-registered look-alike group but not a finding, are not among
   the three in either group (AUROC 0.92 for children, 0.98 for adults).
7. Black-area sentence: both children's subgroups have at least 10 positives and 10 negatives
   (large: 682 X-rays, 137 with pneumonia; small: 3,776, 321), so the main wording is used, with
   `{BLACK_c}` = 15.3 % (682 of 4,458).
8. Outside section 9, factual additions:
   * section 7's advice "the VinDr-PCXR-adapted model is for children's hospitals only" gained
     "(advice withdrawn after the second one-time test, section 9)", so that a reader of section 7
     does not follow advice that rule F4 withdrew;
   * the released model's table (README and MODEL_CARD.md) gained a row for FORA's children and
     one for its adults, with notes: never seen in training, enriched test set, opened once; in
     MODEL_CARD.md, PPV and NPV at the hospital's own prevalence, marked as such;
   * FORA as the fourth test-only hospital in the README's comparison table and Data section, and
     its citation (README and DATASETS.md);
   * FORA's numbers in the first Limitations bullet of the README and in MODEL_CARD.md's
     limitations (AUROC, sensitivity at the stored threshold, recalibration on 500 local X-rays,
     with the note that those samples come from the case-control set), and a Limitations bullet on
     FORA's labels and its case-control design;
   * MODEL_CARD.md: that a RAD-DINO 448 trained on the same public data, not released, had a higher
     AUROC than the released model for both age groups (+0.076 and +0.026), with a pointer to
     section 9;
   * DATASETS.md: FORA's heading says "opened once", with the selection's counts, the time of
     opening and links to the result;
   * the pre-registration's status line, which also says that the registration was not made public
     before opening (its header had promised to say when and where if it had been).
