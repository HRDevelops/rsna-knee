Thank you for the round-7b review. I did Phase 0 exactly as scoped and stopped at the gate:
- no gold-58 VLM evaluation;
- no full relabelling, no retraining, no Kaggle submission;
- geometry and ACL lines closed;
- no data sent to external APIs.

Below: what was implemented, what ran, measured vs estimated, novelty evidence, deviations, and the decisions needed.

## 1. Literature and novelty (verified on the source pages or APIs, not from memory)

- **Your two references are real and as described.**
  - Kooklan, arXiv 2610.40708: same dataset. Report labels and image-model OOF reach gold-58 0.892 / 0.896; their
    mixture reaches 0.927. Private late submission: 0.877 vs 0.872, i.e. **no downstream gain**.
  - VLM-CPL, IEEE TMI 2025: consensus VLM pseudo-labels, in pathology.
- **Closer prior work I found:**
  - **ModaLens (arXiv 2609.15635):** image-swap audit of **MedGemma-27B** on MIMIC-CXR. The answer changes on 4.26% of
    swaps with the report vs 20.94% without. So our condition D already exists for CXR.
  - Lotfinia et al. 2606.17710 and CORAL 2607.03647: counterfactual and grounding audits.
  - Xu et al. 2605.24771: weak VLM labels stop helping past a "crossover" expert budget.
  - GreenRFM 2603.06467 and CheXpert: report states as supervision.
  - VisualCheXbert: an image model corrects report labels.
- **Conclusion:**
  - Established: report states, VLM consensus, swap audits, and image-informed labels for this dataset.
  - Defensible but incremental: *open local VLMs for volumetric multi-series knee MRI, and a report-state-stratified
    analysis of when their corrections help*.
  - I do **not** claim "EGMS" as a method; it is a transparent gating baseline.
  - Proposed title: *When do open vision-language models' image reads correct report-derived labels? A
    report-state-stratified study of supervision for knee MRI.* (`OPEN_VLM_LITERATURE_AUDIT.md`)

## 2. Corrected claims (gold-58 exact counts, Wilson intervals; `report_state_audit.txt`)

- **v3 binarized:** FNR > FPR on **11 of 12** findings (you were right; v2: 10 of 12). Effusion's missed-positive rate
  is 1 of 35.
- **The new finding that changes the framing.** Of 240 gold positives:
  - **187 are explicitly reported present**;
  - 27 are unmentioned (14 synovitis, 4 fracture, 3 PF OA);
  - 14 are explicitly negative;
  - 12 are equivocal.

  So most of our missed positives come from **our severity / calibration step overriding explicit report positives**
  (lateral OA: 8 reported present, v3 misses 6 of 11), not from reports omitting findings.
- Gold positive rate by report state: explicit+ 74% (187 / 252), equivocal 38% (12 / 32), unmentioned 15%
  (27 / 182), explicit− 6% (14 / 230).
  - "Unmentioned" here is a proxy: the labeller said "no" and cited no text.
- **Also corrected:**
  - "every top team used commercial VLMs": most did; the 6th and 5th did not, or only partly;
  - "ACL drop is seed noise": unresolved;
  - privacy wording: "local inference avoids external API transmission";
  - 0.912 = exp021 (10 checkpoints), confirmed; 32.5% of slices, confirmed;
  - timeline reconciled with 5 Dec.

## 3. Phase 0 implementation and measurements

- **Pilot sample:** 30 non-gold studies, stratified (series count × report length × language, md5 order, no labels),
  plus 30 matched donors.
- **Renderer:** exact-geometry decoder; 4×4 overview per series plus 2×2 detail pages; slice-ID captions; manifest with
  checksums. Result: 60 / 60 studies, 0 errors.
- **Parser:** strict, no imputation, 7 tests.
- **Environment:** separate (Python 3.11, vLLM 0.34.0).
- **Models:** MedGemma 1.5 4B and Qwen3-VL-8B. Conditions A–E.
- **Compute:** **0.30 H100-h** of the 2 GPU-h cap.

| | MedGemma 1.5 4B | Qwen3-VL-8B |
|---|---|---|
| Parse success, free JSON (v0.1) | 17–47% | 100% |
| Parse success, **schema-constrained (v0.2)** | **100%** | **100%** |
| s / study (C, batch 30, 1 H100) / prompt tokens | 0.82 / 4.6k | 1.07 / 12.2k |
| **C vs D flips (donor images, same report)** | **3.3%** (mean abs Δp 0.149) | **1.1%** (0.030) |
| C = A (report anchoring) | 85.6% | **98.3%** |
| ACL flips when sagittal pages are removed (C vs E) | **40%** | 0% |
| Report-stated positives called met, images only | 7% | 26% |
| Cited-slice count | always 4 (padding) | 0–4 |

**Reading.**
- Qwen3-VL-8B is almost fully report-anchored: the knee-MRI counterpart of ModaLens.
- MedGemma 4B uses the images more (probabilities move; ACL depends on the sagittal pages), but statuses rarely flip.
- Both are weak image-only readers at this size.
- The plan's 8k-token assumption holds for Gemma-family models and not for Qwen (about 1k tokens per page).
- Extrapolated full-set cost per condition:
  - 4–8B: about 1 h;
  - 27–32B: 2–8 h (**not measured**);
  - 235B: 8–40 GPU-h (not measured). (`OPEN_VLM_COMPUTE_ESTIMATE.md`)

## 4. Deviations (disclosed)

- The 27–32B and 235B weights were downloaded on 29 Nov, before your advice to wait. They were not run.
- The protocol changed from v0.1 to v0.2 after parse failures on the non-gold pilot (kept as a record).
- The donor condition states the donor's knee side.
- Gold-58 was used once, only to recompute existing-label error counts.

## 5. Proposed amendments before Phase 1 (`OPEN_VLM_PHASE0_RESULTS.md` §3)

1. A prespecified **image-first two-stage variant (C2)**: an image-only commitment first, then report reconciliation
   with a reason for each change. This targets anchoring.
2. Citations: `minItems 0`, cite only visible evidence; treat citations as uninformative until an expert grounding
   review.
3. An explicit four-state report re-extraction, replacing the proxy, with a 50-cell hand audit.
4. A 27–32B throughput and image-dependence test on the 30 pilot studies (about 1–2 GPU-h) **before** any gold-58
   screen.
5. Phase 1 gates: parse ≥ 95%; C vs D flips ≥ 5%; C (or C2) above its own A by ≥ 0.01 gold-58 macro-AUC (development
   only).

## 6. Decisions needed from the investigator

- (a) Read the RSNA MIRA license (the link serves a file): publication of late-submission scores, derived labels,
  images.
- (b) Authorise one late re-submission of the frozen exp021 notebook to confirm private scoring.
- (c) Decide on a fresh expert-read subset: about 150 enriched studies, 2 MSK readers plus an adjudicator. It is
  feasible for correction precision; per-finding AUC claims would need about 600 studies.
- (d) Approve the minimum meaningful effects: private +0.010; correction precision ≥ 0.6 with the lower bound > 0.5;
  C vs D flips ≥ 5%.

## Questions for you

1. Given measured report anchoring (98% for Qwen-8B), is the image-first two-stage variant the right primary
   protocol for Phase 1? Or should images-only (B) be the primary teacher, with the report used only by the gate?
2. Is the reframing to "when do corrections help, by report state" strong enough? Does the finding that our missed
   positives mostly come from *our* severity step, not from report omission, change the design? For example, should a
   **report-only re-calibration control** (fix the severity step without any images) be added, so that we don't
   credit VLMs for what better text calibration alone would recover?
3. Should Phase 1 add the four 27–32B models only, or also test the 235B on gold-58 as a ceiling?
4. GO for amended Phase 1 (≤ 6 GPU-h, gold-58 as a development reference)?
