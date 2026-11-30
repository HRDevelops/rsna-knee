# Open-VLM study: literature and novelty audit (Phase 0A, 2026-12-01)

**Method.** I read each source below on its own page or abstract, via the arXiv API, the NCBI E-utilities API or the
Kaggle writeup page, on 2026-11-18 (writeups) and 2026-12-01 (rest). Search-snippet-only facts are marked
*(snippet)*. This is a focused audit, not a systematic review. Gaps are listed at the end.

## 1. Comparison matrix

| # | Source (date) | Modality, data | Supervision sources | How labels or teachers are built | Missing / unmentioned handling | Uncertainty handling | Independent expert validation | Downstream classifier result | Code | Overlap with our idea |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Kooklan, arXiv 2610.40708 (28 Oct 2026) | Knee MRI, **RSNA 2026 (this dataset)** | LLM reading of reports; out-of-fold predictions of a public image model | Equal mixture of report labels and image-model OOF | Uses the 39,248 study-finding cells that reports state as present / absent as a second reference | Not central | Gold-58 only (report 0.892, image 0.896, mixture **0.927**) | **No gain**: ResNet50 private 0.877 (report) vs 0.872 (mixture), late submission; OOF gain confounded by code change and possible fold leakage | Yes | **High** on "image teacher + report"; no VLM, no provenance gating |
| 2 | Zhong et al., VLM-CPL, IEEE TMI 44(10) 2025 (PMID 40758498) | Pathology patches and slides | Zero-shot VLM (CLIP-type) | Prompt-based pseudo-labels with augmentation uncertainty + feature clustering; prompt-feature consensus; high-confidence cross supervision | n/a (no reports) | Augmentation uncertainty + consensus | Public pathology test sets | Beats zero-shot VLM and noisy-label baselines | Yes | **Consensus pseudo-labelling is established** |
| 3 | Cajas Ordóñez et al., ModaLens, arXiv 2609.15635 (Sep 2026) | Chest X-ray, MIMIC-CXR (3,199 pairs) | MedGemma-27B, report-conditioned | Paired **image-swap audit** (the image replaced, report fixed) | n/a | n/a | n/a | Answer changes on **4.26%** of swaps with the report vs 20.94% without | ? | **Our condition D already exists for CXR, on MedGemma-27B**. Report anchoring is a known effect |
| 4 | Lotfinia et al., arXiv 2606.17710 (Jun 2026) | Chest X-ray, MIMIC-CXR (2,548 questions) | 8 open VLMs | Swap with same / opposite label, region occlusion, image removal or noise | n/a | n/a | Radiologist-marked regions | Text-only can match accuracy; grounding audits needed | ? | Swap and occlusion controls established |
| 5 | Zafar et al., CORAL, arXiv 2607.03647 (Jul 2026) | Medical VQA benchmarks | Qwen2.5-VL-7B LoRA | Counterfactual surrogates (blank, shuffled, absent, hard-negative); trains against answer invariance | n/a | Visual Reliance Score | n/a | Image substitution costs ≤ 6.5 pp on medical benchmarks | ? | Counterfactual grounding metrics established |
| 6 | Xu et al., arXiv 2605.24771 (May 2026) | PCam, ISIC 2019, NIH CXR14 | BiomedCLIP / PubMedCLIP zero-shot pseudo-labels + small expert sets | Mix weak + expert labels | n/a | n/a | Test sets | Weak labels help only below a "crossover" expert budget (20–500 labels) | ? | Relevant warning: weak VLM labels can hurt once the expert signal is adequate |
| 7 | Li et al., GreenRFM, arXiv 2603.06467 (Mar 2026) | 3D radiology (CT) | LLM turns reports into structured present / absent / uncertain labels | Supervision-centric pre-training | Explicit uncertain state | Conservative distillation | Benchmarks | Efficient 3D foundation model | ? | Report states as supervision are established |
| 8 | Olatunji et al., arXiv 1905.02283 (2019) | Chest X-ray (1,000 studies) | Report NLP vs radiologists' image reads | Analysis | Discusses omission | — | Radiologist image reads | — | — | Report-vs-image discrepancy is long known |
| 9 | Jain et al., VisualCheXbert, arXiv 2102.11467 (2021) | Chest X-ray | Report → image-label mapping with a vision-model signal | BERT supervised by a CV model | — | — | Radiologist image labels | Better agreement with image labels | Yes | **Using an image model to correct report labels is established** |
| 10 | Irvin et al., CheXpert, AAAI 2019 | Chest X-ray | Report labeller with positive / negative / **uncertain / blank** | Rules + NLP | **Blank (unmentioned) is a separate state** | U-Ones / U-Zeros policies | Radiologist test set | — | Yes | **Report provenance states are established** (since 2019) |
| 11 | Sellergren et al., MedGemma Technical Report, arXiv 2507.05201 | Many; MedGemma 1.5 adds 3D CT / MRI | — | — | — | — | — | 1.5 4B reports +11% 3D MRI condition classification over v1 *(snippet)*; knee MRI in 1.5 training data *(snippet, verify)* | Weights | Model only; no knee-MRI labelling study found |
| 12 | RSNA 2026 Kaggle writeups (1st–10th, 13th; read 2026-11-18) | This dataset | Frontier LLM / VLM reads of images + reports (1st–4th, 7th, 8th, 9th, 10th; 13th partly); report LLMs + MOAKS image models (6th); report + VLM on 10 slices for 3 findings (5th) | Many blends, teacher mixes, rules | Several treat silence ≠ negative | Log loss, confident errors (1st) | Gold-58 + private LB | Image-read labels gave the largest gains (e.g. 4th place: +0.027 private on the same CoAtNet MIL) | Several | **Image-informed labels for this dataset are established**, with commercial models |

## 2. What is new, what is not

| Claim | Status |
|---|---|
| Report states (positive / negative / uncertain / unmentioned) | **Established** (CheXpert 2019; GreenRFM 2026) |
| Report labels disagree with image labels | **Established** (Olatunji 2019; VisualCheXbert 2021; Kooklan 2026 on this dataset) |
| Image model corrects report labels | **Established** (VisualCheXbert; Kooklan, for this dataset, with no downstream gain) |
| VLM consensus pseudo-labels | **Established** (VLM-CPL, TMI 2025) |
| Image-swap / counterfactual audits of medical VLMs; report anchoring | **Established** (ModaLens on MedGemma-27B; Lotfinia; CORAL) |
| Frontier-VLM image-read labels for RSNA 2026 knee | **Established** (Kaggle writeups) |
| **Open, local VLMs as label builders for volumetric multi-series knee MRI, evaluated against expert labels** | **Incremental, not found published** (search gaps below) |
| **Provenance-gated selective correction** (VLM evidence allowed to override a report only in prespecified report states, with state-stratified correction precision) | **Incremental extension; not found as such**. Close to VisualCheXbert and the Kaggle rules, so novelty is modest |
| **Image-dependence audit used to decide whether a VLM's correction can be trusted** (does swap sensitivity predict correction precision?) | **Possibly new as a combination**; unverified |

**Narrower, defensible contribution (recommended framing).** *When do open vision-language models' image reads correct
report-derived labels? A report-state-stratified analysis of supervision for knee MRI.*
- Main measured quantities:
  - correction precision and missed-positive recovery per report state, against expert labels;
  - image dependence (swap and plane removal) as a predictor of trustworthy corrections;
  - the downstream effect under matched training.
- **"EGMS" should not be claimed as a new method.** At most, it is a transparent gating baseline inside the analysis.

**Main risk shown by the literature.** Kooklan (same dataset) improved label agreement from 0.892 to 0.927 and saw
**no** private-leaderboard gain. Xu et al. show that weak labels can stop helping. A label-quality gain must therefore
not be assumed to transfer.

## 3. Gaps in this audit

- Not checked: MICCAI 2026 proceedings, IEEE TMI / MedIA 2026 issues beyond the search engine, medRxiv.
- MedGemma 1.5 knee-MRI details: snippet only.
- Kaggle writeups 11th–12th and below 13th: not read.
- The MIRA license text was not read (it serves a file download; user to read).
- Next step before any paper: a structured search (Scopus or Semantic Scholar) on "report-derived labels" ×
  "vision-language" × "MRI".
