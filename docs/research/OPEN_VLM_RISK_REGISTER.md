# Open-VLM study: risk register (2026-12-01)

| # | Risk | Evidence so far | Mitigation | Owner |
|---|---|---|---|---|
| 1 | **Report anchoring**: VLMs copy the report and ignore the images | Measured: Qwen3-VL-8B C = A on 98.3% of cells, donor swap flips 1.1%. MedGemma 4B: 85.6%, 3.3%. Published for MedGemma-27B on CXR (ModaLens) | Gate on image dependence (Phase 1 needs ≥ 5% C vs D flips); test an **image-first two-stage protocol** (image-only read, then report reconciliation) as a prespecified Phase 1 variant; the image-only read B as a separate teacher | Claude / review |
| 2 | Small open models read knee MRI poorly from images alone | Images-only calls just 7% (MedGemma 4B) and 26% (Qwen 8B) of report-stated positives | Phase 1 tests 27–32B models; if B stays weak, report it as a finding | — |
| 3 | Better labels do not improve the student | Kooklan 2026 (same dataset): label AUC 0.892 → 0.927, private 0.877 → 0.872 | Prespecified RQ3 with a minimum effect; matched training; report negative results | — |
| 4 | Gold-58 overuse and selection bias | Already reused in label work; 27 configurations would be screened on it | Development only; confirmatory claims need the expert subset or the private split | Investigator |
| 5 | Kaggle late private scoring changes or is unavailable | Currently available (page; Kooklan) | Re-submit the frozen baseline first; fallback = expert subset | Investigator |
| 6 | Data-use terms (MIRA license): publishing derived labels and images | Kaggle rules allow academic research; MIRA text not read | Investigator reads MIRA; publish no images; labels only if allowed | **Investigator** |
| 7 | Uninformative citations | MedGemma cites exactly 4 slices for every finding (the schema maximum); validity 96% but meaningless | Phase 1: allow 0–4, ask to cite only visible evidence; report citation count by status; expert grounding review later | Claude |
| 8 | Schema-constrained decoding changes model behaviour | v0.1 (free) vs v0.2 (schema) changed MedGemma's status distribution | Keep v0.2 for all models; report v0.1 as a record; one paraphrase check in Phase 2 | Claude |
| 9 | Unmentioned state is a proxy | Defined as labeller "no" plus an empty quote | Phase 1: re-extract the four states explicitly with a report-only LLM read, and audit 50 random cells by hand | Claude |
| 10 | Novelty is modest | Literature audit: report states, VLM consensus, swap audits all published | Frame as an analysis of *when* corrections help, not a new method | Review |
| 11 | Compute overrun on 27–32B / 235B | Not measured | Phase caps (compute estimate §3); throughput test before Phase 3 | Claude |
| 12 | Storage | Models on datahub (about 660 GB); home quota 258 / 698 GB | Rendering about 7 MB/study, about 30 GB for the full set; put it on datahub | Claude |
| 13 | Laterality errors flip medial / lateral | Side stated in the prompt from `final_side.csv` (about 50% of studies have no side) | Report per-side results; tell the model to use anatomy (fibular head); medial/lateral findings analysed separately | Claude |
| 14 | Course report deadline (5 Dec) | — | This study does not touch `docs/report/` | — |
| 15 | AI-use policies (venue) | MIDL excluded | Full disclosure; pick the venue after the results | Investigator |
