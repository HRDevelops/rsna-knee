# Open-VLM study: Phase 0 results (2026-12-01)

**Recommendation: AMEND, then GO to Phase 1.** The engineering works. The main scientific risk, report anchoring, is
now measured and is large.

## 1. Engineering

| Check | MedGemma 1.5 4B | Qwen3-VL-8B | Phase 0 gate |
|---|---|---|---|
| Parse success, v0.1 free JSON (final, after retry) | 17–47% (echoed criteria to the token cap; list instead of object; probability used as confidence) | 100% | — |
| Parse success, **v0.2 schema-constrained** | **100%** (no retries) | **100%** | ≥ 95% ✅ |
| Truncation (v0.2) | 0 | 0 | — |
| Cited slice IDs valid | 96% | 98–100% | ≥ 90% ✅ |
| Cited-slice count, condition C | **always exactly 4** (the schema maximum: padding, uninformative) | 4 (64%), 0 (23%), 3 (13%) | — |
| s / study, condition C (batch 30) | 0.82 | 1.07 | — |
| Prompt tokens, C | 4.6k | 12.2k | — |

Rendering: 60 / 60 studies, 340 / 340 series, no errors or truncation. Phase 0 compute used: **0.30 H100-h** of the
2 GPU-h cap.

## 2. Behaviour (30 non-gold studies × 12 findings = 360 cells per condition; descriptive, no expert labels)

| Measure | MedGemma 1.5 4B | Qwen3-VL-8B |
|---|---|---|
| Image dependence: C vs D (donor images, same report), status flips | **3.3%** (12 / 360) | **1.1%** (4 / 360) |
| C vs D mean abs Δp | 0.149 | 0.030 |
| Report anchoring: C status = A status | 85.6% | **98.3%** |
| Adding the report to the images (B vs C flips) | 10.8% | 21.4% |
| Sagittal removal (C vs E), all findings | 5.6% | 1.1% |
| **Sagittal removal, ACL only** | **40%** (12 / 30) | 0% |
| Report-stated positives called met, **images only (B)** | 7% | 26% |
| Report-stated positives called met, report only (A) | 40% | 70% |
| Report-stated negatives called not met, B | 90% | 94% |
| Unmentioned cells called met, B | 2% | 21% |

**Reading.**
- **Qwen3-VL-8B is almost fully report-anchored.** With the report present, its answers follow the report: 98% match
  report-only, and the donor swap moves 1%. This is the knee-MRI counterpart of ModaLens (MedGemma-27B on CXR: 4.3%
  of swaps change the answer with the report).
- **MedGemma 1.5 4B uses the images more.** Its probabilities move under the donor swap (|Δp| 0.15), and removing
  sagittal pages flips 40% of its ACL calls (the ACL is seen on sagittal images). But its statuses rarely flip under
  the donor swap, and image-only it finds few report-stated positives.
- Neither small model is a usable image reader yet: images-only recall of report-stated positives is 7–26%.
  - Caveat: "report-stated positive" is not an expert label.
  - Gold-58 was not used, by design.
- The C vs D per-finding breakdown shows no finding with ≥ 10% flips for either model.

**Phase 0 gate on image dependence** (C vs D flips ≥ 2% for at least one model): met only by MedGemma (3.3%).
**Not a STOP**, but Phase 1 needs a protocol that reduces anchoring.

## 3. Amendments before Phase 1 (proposed)

1. **Image-first two-stage protocol** as a prespecified variant (C2):
   - Stage 1: the model reads the images alone and commits to statuses (as in B).
   - Stage 2: it sees the report and may revise, giving a reason per changed finding.

   Compare C (single stage) and C2 on image dependence and gold-58. The Kaggle writeups that worked used image-first
   or report-as-untrusted-hint protocols.
2. **Citations:** schema `minItems 0`; ask for citations only for visible evidence; analyse citation count by status.
   Treat citations as uninformative until an expert grounding review.
3. **Explicit four-state report extraction:** one report-only LLM pass that outputs explicit+ / explicit− / equivocal
   / unmentioned per finding, with a hand audit of 50 random cells. This replaces the "empty quote" proxy.
4. **27–32B throughput test** (MedGemma 27B, Gemma 3 27B, Lingshu-32B, Qwen2.5-VL-32B) on the 30 pilot studies before
   the gold-58 screen. About 1–2 GPU-h; the same C vs D / C vs E measures.
5. **Phase 1 gates** as in `OPEN_VLM_EVALUATION_DESIGN.md` §5, with the image-dependence bar at ≥ 5% C vs D flips.

## 4. Deviations and disclosures

- **The 27–32B and 235B checkpoints were downloaded on 2026-11-29**, before the review advised waiting. They are
  stored on datahub (about 660 GB). They were not run in Phase 0.
- **The protocol changed from v0.1 to v0.2** after seeing parse failures on the non-gold pilot. This is engineering on
  non-gold data, allowed in Phase 0. v0.1 results are kept (`artifacts/vlm/pilot_runs/`).
- **The donor condition uses the donor's knee side**, not the original side, so that the side statement describes the
  images shown. Donor and original sides can differ.
- **Gold-58 was used once in Phase 0B,** to recompute existing-label error counts (as the review requested). No VLM
  output was compared with gold-58.

## 5. Files

- **Code:** `scripts/vlm/{select_pilot,render,vlm_common,run_pilot,analyze_pilot,audit_report_states}.py`,
  `tests/test_vlm_common.py`, `slurm/vlm_{render,pilot}.sbatch`.
- **Outputs (cluster, not in git):** `artifacts/vlm/{pilot.csv, pilot_uids.txt, pages/, pilot_runs/, pilot_runs_v02/,
  report_state_audit.txt, vlm_env_freeze.txt}`.
- **Docs:** `OPEN_VLM_{LABELS_PLAN_v1, LITERATURE_AUDIT, PHASE0_PROTOCOL, EVALUATION_DESIGN, COMPUTE_ESTIMATE,
  RISK_REGISTER, PHASE0_RESULTS}.md`, `REVIEW_ROUND8_FOR_CHATGPT.md`.
