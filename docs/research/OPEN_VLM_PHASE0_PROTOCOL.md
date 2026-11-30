# Open-VLM study: Phase 0 protocol (as executed, 2026-12-01)

## Scope and restrictions honoured

Phase 0 = feasibility only. Nothing below touched gold-58 VLM evaluation, full relabelling, classifier retraining or
Kaggle. The geometry and ACL lines stay closed. Images and reports never left the cluster: all inference is local
vLLM. The original training venv was not modified.

## Pilot sample (`scripts/vlm/select_pilot.py`)

- **Frame:** the 4,349 non-gold training studies (fold −1 excluded; asserted in code).
- **Strata:** series count (3–4 / 5 / 6–7 / 8+) × report length (tertiles) × crude language (English / other) = 24
  strata, filled in md5(StudyInstanceUID) order, round-robin, to 30 studies (12 / 6 / 6 / 6 by series bin).
- **Donors:** one per pilot study for condition D, never reused. The donor has the same plane × fluid-sensitivity
  set, the nearest series count, and the smallest md5 rank among unused non-gold studies.
- No labels or outcomes were consulted.

## Rendering (`scripts/vlm/render.py`, training venv, CPU)

- **Decoder:** `rsna_knee.cache_v2.decode_series_v2`.
  - All native slices, geometric order, exact affine to a 160 mm / 384 px grid.
  - Per-series p1–p99.5 window.
  - Native display orientation (no mirror); the knee side is given in text.
- **Pages:**
  - One 4×4 overview per series: 16 slices evenly spaced over the central 6–94%, 256 px tiles, 1024 px page.
  - Per plane, two 2×2 detail pages of the central 8 slices of the fluid-sensitive (else the longest) series: 448 px
    tiles, 896 px page.
  - Cap: 24 pages.
- Each tile carries only its slice ID ("S2-14"). No DICOM text is drawn.
- `manifest.json` per study: series, pages with SHA-256, and tile → (SeriesInstanceUID, native index).
- **Result:** 60 / 60 studies, 340 / 340 series, 0 decode errors, 0 truncations, 10–16 pages per study (median 11).
  - Visual check (one study): orientation, ordering, labels, no identifiers.
  - A large effusion and a Baker's cyst were clearly visible.

## Prompt and parser (`scripts/vlm/vlm_common.py`, `tests/test_vlm_common.py`: 7 tests pass)

- **Criteria:** verbatim positive / negative lists from `configs/rubric_v2.yaml` (the frozen report-labeller rubric).
- **Severity rule:** borderline = not met.
- **Report:** framed as a colleague's draft ("a mention is a reason to look; silence is not evidence of absence").
- **Output:** JSON with 12 findings × {status ∈ met / not_met / unassessable, probability, slices}.
- **Protocol v0.1** (free JSON): MedGemma 4B failed often, by echoing the criteria to the token cap, writing a list
  instead of an object, or giving probability = confidence. Kept as a record.
- **Protocol v0.2** (schema-constrained decoding via vLLM structured outputs, plus one clarifying sentence on the
  probability's meaning): applied to **both** models. This is the frozen Phase 0 protocol.
- **Parser:** strict. A missing finding, bad status or out-of-range probability fails the whole output, and nothing is
  imputed. One bounded retry. Cited IDs are checked against the tiles actually shown.

## Conditions

| | Content |
|---|---|
| A | Report only |
| B | Images only |
| C | Own images + report |
| D | Donor images + donor's side + **original** report |
| E | C without any sagittal page (prespecified for ACL) |

## Models and environment

- **Models:** MedGemma 1.5 4B (revision `91850547`), Qwen3-VL-8B-Instruct (`0c351dd0`). Local weights on datahub.
- **Environment:** separate venv `/datahub/husnain.rasool/envs/vlm`: Python 3.11.18, vLLM 0.34.0, torch 2.14.0
  (CUDA 13), transformers 5.22.2. Full freeze: `artifacts/vlm/vlm_env_freeze.txt`.
- **Runtime:** greedy, max 1,500 output tokens, max model length 32,768, Qwen pixel cap 1024².
- **Jobs:** render 58719 (array of 4; 58718 cancelled after 12 studies); pilot v0.1 58723; pilot v0.2 58727.

## Not done in Phase 0 (by design)

- Gold-58 evaluation.
- The 27–32B models (downloaded, not run).
- Paraphrase variance.
- An explicit four-state report re-extraction ("unmentioned" is a proxy here).
- Expert grounding review.
