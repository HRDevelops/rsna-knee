# Open-VLM supervision for knee MRI: plan v1 (supersedes v0)

2026-12-01. Revised after review round 7b (ChatGPT, 2026-11-29) and the Phase 0 audits:
- `OPEN_VLM_LITERATURE_AUDIT.md`;
- `artifacts/vlm/report_state_audit.txt`, summarised in §2.

**Status.** Phase 0 only. No gold-58 VLM evaluation, no full relabelling, no retraining, no Kaggle submission.

## 1. Question and framing

**Title (working).** *When do open vision-language models' image reads correct report-derived labels? A
report-state-stratified study of supervision for multi-label knee MRI.*

| | Research question | What answers it |
|---|---|---|
| **RQ1** | Do locally run open-weight VLMs extract visual information beyond report-only supervision? | Image-only and image+report reads vs report-only reads; image-dependence controls (§4) |
| **RQ2** | Can report state (explicit+, explicit−, equivocal, unmentioned) plus independently measured visual reliability separate useful corrections from harmful ones? | Correction precision and missed-positive recovery per report state, against expert labels |
| **RQ3** | Does supervision built this way transfer to a specialist image-only student, evaluated on independent expert labels? | Matched retraining; Kaggle private split (late submission) and/or a fresh expert-read subset |

**What we do not claim.**
- That report states, VLM consensus or image-swap audits are new: they are established (literature audit §2).
- That "EGMS" is a new method. A provenance-gated target is a *transparent baseline inside the analysis*.

**Known risk.** On this dataset, a better label mixture (0.892 → 0.927 on gold-58) gave **no** private gain
(Kooklan 2026). RQ3 is genuinely open.

## 2. Corrected facts (supersede earlier documents; historical records left unchanged)

| Earlier statement | Corrected |
|---|---|
| "η⁻ ≫ η⁺ for 10 of 12 findings" (round 7 note) | v3 binarized: **FNR > FPR for 11 of 12** (exception: effusion). v2: 10 of 12. Exact counts and Wilson intervals: `report_state_audit.txt` |
| "Missed positives come from reports omitting findings" | **Mostly not.** Of 240 gold positives: 187 explicitly reported present, 27 unmentioned (14 synovitis, 4 fracture, 3 PF OA), 14 explicitly negative, 12 equivocal. Our missed positives are mainly **our severity / calibration step** turning explicit report positives into negatives (e.g. lateral OA: 8 gold positives reported present, 6 of 11 missed by v3). "Unmentioned" here is a proxy (labeller said "no" and cited no text) |
| Effusion is a missed-positive finding | No: v3 misses 1 of 35. Its error is false positives (3 of 23; v2: 9 of 23) |
| Gold-58 positive rate by report state | explicit+ 187/252 (74%), equivocal 12/32 (38%), unmentioned 27/182 (15%), explicit− 14/230 (6%). Development data, already reused |
| "Labels are the reason we trail the winners" | Strong working hypothesis supported by external evidence (4th place +0.027 on the same architecture), **not** a causal result for our pipeline |
| "Every top team used commercial VLM image reads" | Most did (1st–4th, 7th–10th; 13th partly). The 6th used report LLMs + MOAKS-trained image models; the 5th used a VLM on 10 slices for 3 findings only |
| ACL ladder drop "is seed noise" | **Unresolved.** The spacing intervention failed; seed noise is one explanation, not shown |
| "Privacy-preserving" | Local inference **avoids transmitting images to external APIs**. Privacy also needs access control and governance |
| 0.912 private | Confirmed: main submission **exp021** (10 checkpoints: exp018 seed 42 × 5 folds + seed 43 × 5 folds), public 0.929 |
| 32.5% of slices used | Confirmed (`PLAN_v1_1.md` audit: 32.5% of 819,078 slices, 84.3% of series) |
| Timeline "4–5 weeks after the course report" | Today is 2026-12-01; the course report is due 2026-12-05 and is unaffected. This study starts in earnest after 5 Dec |

## 3. Supervision targets to compare (Phase 4; none run yet)

| Target | Definition |
|---|---|
| T0 | Existing v3 report-based soft labels |
| T1 | VLM only: the image+report read probability (condition C) |
| T2 | Equal probability-space mixture: 0.5·r + 0.5·v |
| T3 | Rank-mean mixture (v0 proposal) |
| T4 | Multi-VLM consensus: mean of the selected teachers' probabilities |
| T5 | **Provenance-gated**: q = (1−g)·r + g·v, with g set by report state and visual evidence (prespecified rules below) |
| T6 | If leakage-free: the cross-fitted specialist image teacher (our exp018 OOF) mixed with r, as in Kooklan |

**T5 gate (deterministic, prespecified; no fitting on gold-58).**

| Report state | VLM says | g |
|---|---|---|
| explicit+ / explicit− | agrees | 0 (keep r) |
| explicit+ / explicit− | disagrees, with valid slice citations in ≥ 2 of 3 teachers | 0.5, flagged |
| equivocal | any status, at least 1 valid citation | 0.5 |
| unmentioned | met / not met, at least 1 valid citation | 0.7 |
| any | unassessable, or the output failed to parse | 0 (abstain) |

**Loss.** Plain soft BCE. A reliability-weighted BCE is an *option*, tested only if reliability proxies (consensus,
citations, swap sensitivity) are shown in Phase 2 to predict correction precision on expert labels. VLM probabilities
are not assumed calibrated.

**Matching.** All targets train the same exp018 recipe (architecture, cache, folds, schedule, seeds, inference,
ensemble size).

**Leakage rule for T6 and any teacher OOF.** A student's training targets may not come from a teacher trained on that
student's validation fold.

## 4. Teacher conditions and outputs

- **A** report only.
- **B** images only.
- **C** own images + report.
- **D** matched donor's images (same plane / fluid-sensitivity set, nearest series count, donor's knee side) + the
  original report. Tests image dependence.
- **E** own images + report, with every sagittal page removed. Tests plane-specific sensitivity; the effect on ACL is
  prespecified.

What changes under D or E is evidence of *image dependence*, **not** of clinically correct grounding.

**Logged per output:** study, finding, model and revision, condition, report state, status
(met / not met / unassessable), elicited probability, cited slice IDs (validated against the slices actually shown),
parse status, retry flag, input / output tokens, runtime, GPU memory.

Greedy repeat runs measure *determinism*, not uncertainty. Uncertainty proxies are multi-model disagreement and
prompt-paraphrase variance (Phase 1).

## 5. Models

| Phase | Models | Note |
|---|---|---|
| 0 | MedGemma 1.5 4B; Qwen3-VL-8B | Feasibility only |
| 1 | MedGemma 27B vs Gemma 3 27B; Lingshu-32B vs Qwen2.5-VL-32B | Medical vs base pairs. A difference reflects the whole post-training pipeline, not "medical fine-tuning" alone |
| Deferred | Hulu-Med-32B, Gemma 4 31B, Qwen3-VL-235B-FP8 | Only if Phase 1 shows feasibility |

All weights are already on datahub (downloaded 2026-11-29, before the review advised waiting; disclosed in round 8).
Phase 0 uses only the two small models.

## 6. Phases and gates (summary; details in `OPEN_VLM_EVALUATION_DESIGN.md`)

| Phase | Content | GO if | STOP if |
|---|---|---|---|
| 0 | Renderer, parser, pilot on 30 non-gold studies, literature, compute | ≥ 95% parse success after one retry; citation validity ≥ 90%; measured throughput supports the Phase 1 budget | Parse success < 80%, or no image dependence at all (C vs D flips < 2%) for both models |
| 1 | Frozen protocol; the 4 Phase 1 models × A–E on gold-58 (development reference) | A model's C beats its own A on gold-58 macro-AUC, and it shows image dependence | No model's C beats A |
| 2 | Report-state analysis and reliability; independent expert subset (if obtained) | T5-style corrections have precision > 0.6 in at least one state, on expert labels | Corrections are no better than chance in every state |
| 3 | Relabel 4,407 studies with ≤ 2 teachers passing Phase 2 | — | — |
| 4 | Matched students T0–T6 (5 folds × 2 seeds for the top 3 targets) | — | — |
| 5 | Locked evaluation: Kaggle private (aggregate) + expert subset (paired) | — | — |

**Minimum meaningful effects (proposed; the investigator to approve before results):**
- downstream private macro-AUC +0.010 over T0 (leaderboard precision 0.001; the 4th place saw +0.027);
- correction precision ≥ 0.6 in a gated state;
- teacher image-dependence C vs D flips ≥ 5%.

## 7. Evaluation sources

- **Gold-58:** development and reference only (already reused).
- **Kaggle private split:** about 1,300 expert-read studies, aggregate macro-AUC only.
  - Late submissions are scored: Kooklan reports post-deadline private scores, and the page shows "Late Submission".
  - Plan: one re-submission of the frozen exp021 baseline first, to confirm reproducibility, **only with your
    authorisation**.
  - No single-finding probes.
- **Fresh expert subset** (needed for confirmatory label-quality claims): design in `OPEN_VLM_EVALUATION_DESIGN.md`.

## 8. Timeline (from 6 Dec)

| Phase | Time | Condition |
|---|---|---|
| 1 | about 1 week | After round-8 review |
| 2 | 1–2 weeks | Plus reader time if an expert subset is pursued |
| 3–5 | 2–3 weeks | Only if the gates pass |

Venue decided after the results (candidates: MedIA, IEEE TMI, Radiology: AI, MELBA). MIDL is excluded by its LLM
policy. Check each venue's AI-use rules.
