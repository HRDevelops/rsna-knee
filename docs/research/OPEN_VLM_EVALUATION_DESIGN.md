# Open-VLM study: evaluation design (Phase 0D / 0G / 0H, 2026-12-01)

## 1. Evaluation sources and what each can support

| Source | Size | What it supports | What it cannot support |
|---|---|---|---|
| Gold-58 (fold −1) | 58 studies, 696 cells | Development reference for Phase 1 screening; exploratory per-state counts | Confirmatory label-quality claims: already reused, and 27 configurations would be selected on it |
| Kaggle private split | about 1,300 expert-read studies | **Aggregate** downstream macro-AUC of a student (RQ3), 3 decimals, no CI | Teacher-label quality (no test reports or labels); per-finding or paired statistics; repeated method selection |
| Fresh expert subset (proposed, §3) | about 150 studies (enriched) | Confirmatory **correction precision** per report state (RQ2); teacher-vs-report comparison at macro level | Per-finding AUC differences (about 600 studies needed, §3.4) |

## 2. Kaggle feasibility (checked 2026-12-01)

- **Late submissions are available.** The competition page shows "Late Submission". Kooklan (arXiv 2610.40708)
  reports private scores obtained after the deadline (0.877 / 0.872).
- **Rules** (competition page, section 4.a): the competition data may be used "for academic research and education",
  subject to the RSNA MIRA license (http://rsna.org/mira-license).
  - The data may not be redistributed to non-participants.
  - The MIRA text itself was not read: the link serves a file download. **The investigator must read it.**
  - Open questions to settle there:
    - publication of late-submission scores (customary, and Kooklan did it);
    - publication of derived labels;
    - showing images in a paper.
- **Plan (not executed):**
  1. Re-submit the frozen exp021 notebook unchanged as a late submission.
  2. Confirm that public and private scores appear and reproduce 0.929 / 0.912 to 3 decimals.
  3. Only then use late submissions for the locked Phase 5 comparisons, at most one per supervision target.
- **No** single-finding probes. **No** leaderboard-driven method selection.
- **Fallback if private late scores are unavailable:** the expert subset (§3) becomes the only confirmatory set, and
  RQ3 is tested on it with paired bootstrap CIs (lower power; state this as a limitation).

## 3. Fresh expert-read subset (proposal; needs readers and the investigator's approval)

**3.1 Purpose.** Confirmatory evaluation of RQ2 (do gated VLM corrections improve on report labels, per report state)
and a macro-level check of RQ1, independent of all development and selection.

**3.2 Sampling.**
- **Frame:** non-gold training studies not used in Phase 0 (not the pilot or its donors) or Phase 1 development.
- **Strata:** report state (explicit+, explicit−, equivocal, unmentioned) × teacher–report disagreement (yes / no),
  enriched for disagreement cells in the findings with the highest missed-positive rates: MCL, lateral OA, PF OA,
  contusion, fracture, synovitis.
- **Size:** about 150 studies, sized to yield ≥ 41 changed cells in each gated state (95% CI half-width ±0.15 on
  correction precision at p ≈ 0.6), and about 93 for ±0.10 where available.
- **Weights:** record inverse-probability sampling weights; report population-weighted estimates alongside the
  enriched ones.
- **Selection timing:** the subset is drawn **after** the teachers are frozen and **before** any teacher output on it
  is examined. Its identities are held out of all training and tuning.

**3.3 Reading protocol.**
- Two MSK radiologists read independently from the images only, blinded to the reports and all model outputs, using
  the host's severity-thresholded definitions (borderline = negative).
- A third radiologist adjudicates disagreements.
- Record per finding: present / absent / unassessable, and confidence.
- **The investigator arranges the readers. A non-radiologist read does not count as expert.**

**3.4 Power notes** (Hanley–McNeil; computed 2026-12-01).
- A per-finding paired AUC difference of 0.05 (AUC about 0.85, r 0.6, prevalence 0.3) needs about 600 studies.
  So per-finding AUC claims are out of scope.
- Correction precision is the feasible confirmatory endpoint: 93 changed cells for ±0.10, 41 for ±0.15, per state.
- A macro-AUC difference across 12 findings has lower variance than one finding. Estimate it by simulation from the
  Phase 1 outputs before fixing the final size.

## 4. Metrics (defined now, computed in later phases)

- **Teacher:** macro and per-finding AUC; Brier and log loss (exploratory, since elicited probabilities are not assumed
  calibrated); status distribution; unassessable rate.
- **Corrections** (cells where the target differs from the report label after binarising at 0.5): precision, missed-
  positive recovery (gold+ cells flipped to positive / all gold+ cells the report label missed), introduced false
  positives, all **per report state**.
- **Reliability:** coverage–risk curves for abstention, using consensus, valid-citation count and swap sensitivity as
  the abstention scores; do they predict correction precision?
- **Image dependence:** C vs D flip rate and mean |Δp|; C vs E for plane-specific findings; C vs A agreement (report
  anchoring); B vs C.
- **Downstream:** private macro-AUC (aggregate, one submission per locked target); expert-subset macro-AUC with paired
  bootstrap CIs; seed and fold variability (5 folds × 2 seeds).
- **Cost:** GPU-hours per study and per target; annotation hours.

## 5. Phase gates (prespecified; the investigator approves the effect sizes before any result)

**Phase 1** (teacher screen; gold-58 is a development reference).

| Decision | Rule |
|---|---|
| GO | At least one model has (i) parse success ≥ 95%, (ii) C vs D flips ≥ 5% (image dependence), and (iii) C macro-AUC on gold-58 above its own A by ≥ 0.01 |
| STOP | No model meets (ii). Report anchoring dominates, and the study becomes a negative audit paper |
| INCONCLUSIVE | Meets (ii) but not (iii). Go to the Phase 2 state analysis without relabelling |

**Phase 2** (state analysis, reliability).

| Decision | Rule |
|---|---|
| GO to relabel | In ≥ 1 report state, gated corrections have precision ≥ 0.6, with the lower CI bound > 0.5, on expert labels (subset, or gold-58 marked exploratory if no subset exists) |
| STOP | Precision ≤ 0.5 in every state |

**Phase 3** (relabelling). At most 2 teachers that passed Phases 1–2; conditions C (and A for gating). Not "the best on
gold-58" by default.

**Phase 4** (students). T0–T6 on the matched exp018 recipe. The top 3 targets by OOF against **report-state-filtered**
cells go to 5 folds × 2 seeds. OOF against v3 is not used as a selector, because it rewards the old labels.

**Phase 5** (locked evaluation).
- One late submission per locked target (at most 4).
- Expert subset, if available.
- **Primary endpoint:** private macro-AUC of the best prespecified target vs T0. Minimum meaningful effect +0.010.
