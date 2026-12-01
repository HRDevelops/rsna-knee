# Report-label error attribution: gold-58 (Phase 1A.1, 2026-12-01)

**Purpose.** Replace the unsupported round-8 claim ("most v3 missed positives come from our severity / calibration
step") with an exact joint analysis.

**Result.** The claim is **rejected**:
- Only **4 of 57** v3 false negatives trace to the criterion / severity mapping, and 4 to calibration.
- The largest single traced cause is the **v3 image blend** (15).
- Most misses (36 of 57) are in report states where the text carries little or contrary evidence.

**Script.** `scripts/vlm/attribute_label_errors.py`. Per-cell output (cluster, not in git): `artifacts/vlm/attribution_cells.csv`;
console report: `docs/research/open_vlm_phase0/attribution_report.txt`.

**Gold-58 reuse.** Recorded: this is a descriptive audit of historical labels. No rule, weight or prompt was fitted.

## 1. Pipeline traced (from the build scripts)

| Stage | What | Artifact used here |
|---|---|---|
| Report state (proxy) | Labeller v1 (Qwen, rubric v1): yes → explicit+, uncertain → equivocal, no + quote → explicit−, no + empty quote → unmentioned | `labels_v1.parquet` (all studies) |
| 1. Raw reading | Qwen2.5-72B (rubric v2) and Llama-3.3-70B; present / probability / severity / quote | Error ledgers: every gold cell where that model's **raw** probability was on the wrong side of 0.5 (so absent from the ledger = raw hit) |
| 2. Calibration + strategy → v2_final | Platt per model and label, **fit on all 58 gold studies**; per label qwen_only / llama_only / 50:50 chosen by LOO on gold | `labels_v2.parquet` (per-model calibrated), `labels_v2_final.parquet` |
| 3. Image blend → v3 | (1−w)·v2_final + w·Platt(exp002 image model); w per label by LOO within a pre-registered direction; **w = 1.0 for medial OA, effusion, Baker's** (report ignored) | `labels_v3_candidate.parquet`; exp002 fold-mean gold predictions |

## 2. Joint counts by report state (696 cells; Wilson 95% intervals)

| State | Expert + | v2 FN | v3 FN | v3 FN rate | Expert − | v2 FP | v3 FP | v3 FP rate |
|---|---|---|---|---|---|---|---|---|
| explicit+ | 187 | 16 | 21 | 0.11 [0.07, 0.17] | 65 | 50 | 24 | 0.37 [0.26, 0.49] |
| equivocal | 12 | 9 | 8 | 0.67 [0.39, 0.86] | 20 | 1 | 2 | 0.10 [0.03, 0.30] |
| unmentioned | 27 | 24 | 18 | 0.67 [0.48, 0.81] | 155 | 4 | 2 | 0.01 [0.00, 0.05] |
| explicit− | 14 | 14 | 10 | 0.71 [0.45, 0.88] | 216 | 2 | 3 | 0.01 [0.00, 0.04] |
| **Total** | **240** | **63** | **57** | 0.24 | **456** | **57** | **31** | 0.07 |

**v3 false negatives by state:** explicit+ 21 (37%), unmentioned 18 (32%), explicit− 10 (18%), equivocal 8 (14%).

**Per finding** (expert+ / v2 FN / v3 FN, and expert− / v2 FP / v3 FP, per state): in the console report. Notable
cells:
- **Synovitis, unmentioned:** 14 expert positives, v3 misses 7.
- **Contusion, explicit+:** 17 positives, v3 misses 7; 13 explicit+ negatives, v2 kept 10 as FP.
- **Lateral OA, explicit+:** 8 positives, v3 misses 3.
- **Effusion, explicit+:** 12 negatives reported present; v2 FP 9, v3 FP 3.

## 3. Mechanisms (assigned only from recorded intermediate outputs)

| Mechanism | v2 FN | v3 FN | Evidence used |
|---|---|---|---|
| 1 Report omission (proxy) | 19 | 14 | State unmentioned, and every stage-1 model used said "no" with no quote |
| 2 Extraction disagreement | 0 | 0 | v1 explicit+ but the stage-1 model(s) said "no" |
| 3 Suppressed by criterion / severity map | 5 | 4 | Stage-1 said yes / uncertain but probability < 0.5 |
| 4a Calibration / strategy | 8 | 4 | Stage-1 raw ≥ 0.5 but v2_final < 0.5 |
| 4b Image blending | — | **15** | v2_final ≥ 0.5 (right) but v3 < 0.5 |
| 5 Report–expert disagreement | 3 | 3 | State explicit−; stage-1 "no" with a negating quote |
| 6 Unresolved: stage-1 models split | 16 | 9 | One model hit, the other missed, under the blend strategy |
| 6 Unresolved: other | 12 | 8 | Evidence conflicts; e.g. explicit− in v1 but stage-1 "no" without a quote |

**v3 FN, mechanism × state.**
- Image blending: 14 explicit+, 1 unmentioned.
- Omission: 14 unmentioned.
- Criterion map: 3 equivocal, 1 unmentioned.
- Calibration: 4 explicit+.
- Report–expert disagreement: 3 explicit−.
- Unresolved: 17, spread across states.

**False positives.**
- v2: 55 of 57 are explicit+ report mentions kept above 0.5 (reporter over-call that the criterion map did not
  suppress).
- v3: 23 of those remain; the image blend removed about 27 but introduced 6 of its own.

## 4. What this establishes, and what it does not

**Severity-mapping hypothesis.** Rejected as the main cause of missed positives. The criterion map is implicated in
4 v3 FNs (and contributes to FPs on the explicit+ side, where it is too *lenient*: 55 v2 FPs).

**Text-side ceiling for missed positives.** Report-only improvements can plausibly address mechanisms 3, 4a and part
of 6: about **8–17 of 57** v3 FNs. Omission (14), explicit−/expert disagreement (3) and the hard equivocal cells need
another evidence source: images. Image-blend errors (15) are a property of the old exp002 teacher. A better image
teacher, or provenance-aware blending that does not override explicit+ reports, addresses those.

**Where an image reader is needed.** In the unmentioned, equivocal and explicit− states, text-based labels miss
**two-thirds** of expert positives (20–29 of every 40, roughly). These states hold 36 of 57 v3 FNs. In explicit+
cells, text gets 89% of positives right. Its problem there is over-calling (65 expert negatives reported present).

**Caveats.**
- n = 58 studies, already reused.
- Per-state counts are small (e.g. 12 equivocal positives).
- Cells are clustered within studies; the intervals above treat cells as independent and are therefore too narrow.
- The report state is a v1-labeller proxy; Phase 1A.2 replaces it.
- Platt calibrators were fit on gold-58, so v2 / v3 binarised errors are in-sample with respect to calibration.
- Ledgers record raw outputs only for raw-wrong cells, so raw-hit cells have no recorded severity text.
- "Omission" means the labeller found no text; a manual read of those 14 reports is still needed to confirm (Phase 1A.2
  audit).

## 5. Implications for the design (proposed, for review)

1. The improved report-only baseline (Phase 1A.3) should target **over-calling in explicit+** (FPs) and the **4a / 3 /
   split** FNs. Its ceiling for recovering missed positives is small, which is itself a reportable result.
2. Provenance-aware fusion should **not** let an image teacher override explicit+ reports by default. The old blend's
   15 FNs come from exactly that.
3. The VLM study's value proposition is concentrated in **unmentioned, equivocal and explicit−** cells, about 37% of
   gold cells (258 of 696) but 63% of v3 FNs. Phase 1B / expert-subset enrichment should target these states.
