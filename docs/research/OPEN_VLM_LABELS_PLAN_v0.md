# Open vision-language models as label builders for weakly supervised knee MRI: plan v0 (draft for review)

2026-11-26. Status: **design only; nothing run.** Separate from the course project. Every fact about models below was
checked on Hugging Face from the cluster on 2026-11-26.

## 1. Why this, and what is new

**Facts we already have.**
- Our image model trails the winners mainly because of **labels**:
  - private 0.912 vs 0.957–0.960 for the top 10;
  - our report-derived labels miss 22–55% of expert positives on 7 findings (`REVIEW_ROUND7_RESULTS.md` §2);
  - the 4th-place team got +0.027 private from swapping report labels for image-read labels on the *same*
    architecture as ours.
- **Every top team built image-informed labels with commercial frontier models** (GPT-6 Astra / Sol and similar),
  sending the training MRIs to an external API. This is expensive (the 1st-place team reports several Codex-20×
  weekly quotas), not reproducible, and not possible where images may not leave the hospital.

**Research question.** Can **open-weight** vision-language models, run locally, build image-informed training labels
that close that gap?

**Sub-questions.**
- Does medical fine-tuning help?
- How do model size and input protocol matter?

**What is new against the Kaggle writeups:**
- open, local, privacy-preserving models instead of commercial APIs;
- a controlled comparison of many models under one frozen protocol;
- medical-vs-base model pairs;
- report-only / image-only / image+report conditions;
- the downstream effect measured on expert labels.

**Hypotheses (stated before any run).**
- **H1.** Image+report reads from the best open model agree with expert labels better than our report-only labels
  (gold-58 macro-AUC 0.904, v3; 0.823, v2).
- **H2.** The gain concentrates on findings that reports under-describe: effusion, Baker's, contusion, synovitis,
  lateral OA. (This is the pattern the writeups report for frontier models.)
- **H3.** Training the same image model on the best open-VLM labels raises private macro-AUC over our report labels
  (0.912).
- **H4 (exploratory).** Medical fine-tuning beats its own base model at equal size.

**Expectation.** Frontier models probably remain better. A rigorous benchmark is publishable either way, as long as
the evaluation uses expert labels.

## 2. Models (shortlist; checked on HF 2026-11-26)

| Role | Model | Size on disk | Licence | Access from cluster (HRDevz) |
|---|---|---|---|---|
| Medical, small, built for 3D CT/MRI | `google/medgemma-1.5-4b-it` | 9 GB | HAI-DEF terms | OK |
| **Medical, large (primary model of interest)** | `google/medgemma-27b-it` | 55 GB | HAI-DEF terms | **Locked: user must accept terms** |
| Medical, Qwen2.5-VL-based | `lingshu-medical-mllm/Lingshu-32B` | 67 GB | MIT | OK |
| Medical, 2D / 3D / video | `ZJU-AI4H/Hulu-Med-32B` | 66 GB | Apache-2.0 | OK |
| General, strongest open | `Qwen/Qwen3-VL-235B-A22B-Instruct-FP8` | 238 GB | Apache-2.0 | OK |
| General, mid size | `Qwen/Qwen3-VL-32B-Instruct` | 67 GB | Apache-2.0 | OK |
| General, newest Gemma | `google/gemma-4-31B-it` | 63 GB | Apache-2.0 | OK |
| Control: base of MedGemma 27B | `google/gemma-3-27b-it` | about 55 GB | Gemma terms | to check |
| Control: base of Lingshu-32B | `Qwen/Qwen2.5-VL-32B-Instruct` | about 67 GB | Apache-2.0 | to check |

**Considered and dropped:**
- InternVL3.5-241B: 481 GB.
- GLM-4.5V-FP8: 110 GB; an optional extra if space allows.
- Llama-4 Scout: weak on medical images.
- HuatuoGPT-Vision-34B and LLaVA-Med: older LLaVA-style models.
- Citrus-V-8B and MedVLM-R1: small and little used.

**MedSigLIP-448** (encoder; locked, user must accept terms) is *not* a labeller. It is an optional later backbone
ablation for the image model.

## 3. Design

### 3.1 Input protocol (one protocol for all models, frozen before any gold-58 evaluation)

**Rendering.**
- From raw DICOM, with our scored decode (geometric slice order, right knees mirrored, physical spacing).
- Overview pages: 4×4 tiles per series, each tile captioned with plane, sequence and slice index.
- Detail pages: native resolution for the fluid-sensitive series of each plane.
- About 24–36 images per study, capped by the smallest model's context. The same pages go to every model.

**Prompt.**
- The host's finding definitions, verbatim.
- A per-finding checklist of structures to inspect.
- The report given as an **untrusted hint**: "a mention is a reason to look; silence is not negative; 'mild' does not
  set the grade".

**Output.** JSON with, for each of the 12 findings: criterion met / not met / unassessable, a probability, and the
cited slices.

**Probabilities.**
- The elicited probability, plus (where vLLM exposes them) the token log-probabilities of "met" vs "not met".
- Pre-declared primary: the elicited probability. The log-probability is secondary.

**Three conditions per model:**
- report only (text): a check that the model reads reports as well as our labeller;
- images only;
- images + report.

**Decoding.** Greedy. One second read on gold-58 only, to measure read-to-read flip rate (the 4th place saw 4–5% of
cells flip).

### 3.2 Development without touching gold-58

- Develop rendering, prompt and parser on **30 non-gold training studies**: JSON validity, sensible slice citations,
  agreement with report labels as a sanity check only.
- Then **freeze** and pre-register.
- Gold-58 is evaluated **once** per model × condition.

### 3.3 Evaluation

**Stage 1: label quality (gold-58).**
- Per finding: AUC, log loss, confident errors (|p − y| > 0.7).
- 1,000-rep cluster bootstrap CIs.
- Paired differences against our v2 and v3 labels.
- **Caveat:** n = 58, so per-finding CIs are about ±0.05–0.1. This stage screens models; it does not decide H3.

**Frontier reference without sending any data out.**
- Score the **published** frontier label files on the same gold-58: the 7th place's "RSNA Knee LLM Labels"; the 1st
  place's labels.
- This needs a licence check (user).

**Stage 2: downstream (decides H3).**
- Retrain the **exp018 pipeline** (Kaggle-ready, known private 0.912) with only the labels changed, 5 folds × 1
  seed, for:
  - (a) our report labels (exists);
  - (b) the best single open model;
  - (c) an ensemble of open models;
  - (d) a frontier reference (if licensed).
- Score by **Kaggle late submission**: private split, about 1,300 studies read by radiologists. This is the only large
  expert-labelled set.
- Kaggle shows only 3 decimals and no CI. Expected effects are about 0.01–0.03 against a resolution of 0.001.
- For the top two label sets, add **single-finding probe submissions** (one finding real, others 0.5) to get
  per-finding private AUC.

**Fixed fusion for training labels** (not tuned on gold): per finding, the rank-mean of the VLM image+report
probability and our report-label probability (50/50). One pre-declared variant: VLM only.

### 3.4 Selection rules (pre-declared)

- Full relabelling of 4,407 studies for:
  - MedGemma 27B (primary model of interest, regardless of score);
  - the two best other open models by Stage-1 image+report macro-AUC.
- Ensemble = rank-mean of the three.
- No other gold-based tuning.

## 4. Compute, storage, environment

**Inference.**
- About 30 images × 256 tokens ≈ 8k input tokens and about 1k output per study.
- 27–32B models on one H100: about 1–3 GPU-h per condition for 4,407 studies.
- Qwen3-VL-235B-FP8 on 4 H100s: about 10 GPU-h × 4.
- The gold-58 screen for all models × conditions: under 2 GPU-h.
- Total: under 150 H100-h.

**Retraining.** 3–4 label sets × 5 folds × about 2.6 h ≈ 40–55 H100-h.

**Storage (blocker).**
- Free quota is 13.6 GB; the models total about 500 GB, plus about 20 GB of rendered pages.
- Options:
  - (i) ask the HPC admins for +600 GB (best);
  - (ii) delete the old `data/cache` (113 GB, the slot-model cache, rebuildable) and download models one at a time,
    deleting each after use (slower);
  - (iii) run the small models (MedGemma 4B, Hulu-Med-7B, Qwen3-VL-8B) on the local RTX 4090.

**Environment.** The project venv is Python 3.9, and current vLLM needs ≥ 3.10. Make a separate Python 3.11 venv
for VLM serving, leaving the training venv untouched.

## 5. Timeline (after the course report, 5 Dec)

| Step | Work | Time |
|---|---|---|
| 0 | Storage, licences, vLLM env, renderer, prompt, parser; development on 30 non-gold studies; pre-registration | 3–4 days |
| 1 | Gold-58 screen: 9 models × 3 conditions; frontier-label reference | 2 days |
| 2 | Full relabelling (3 models) | 2–3 days |
| 3 | Retraining (5 folds × 3–4 label sets) and late submissions; probes | 5–7 days |
| 4 | Literature search, analysis, write-up | 1–2 weeks |

Total: about 4–5 weeks. A feasible target is MICCAI 2027 (deadline about early March 2027), or MELBA or a journal
(Radiology: AI, Medical Image Analysis). MIDL is excluded by its LLM-use policy. Check each venue's AI-use policy
before choosing.

## 6. Risks and how the design handles them

| Risk | Handling |
|---|---|
| Gold-58 too small and already reused | Stage 1 only screens; H3 is decided on about 1,300 expert-labelled private studies |
| Prompt tuned to gold-58 | Development on non-gold studies only; one frozen evaluation; pre-registration |
| Open models hallucinate or ignore images | Image-only condition and slice citations; report the read-to-read flip rate |
| Context limits differ between models | One shared page budget sized for the smallest context |
| Probabilities poorly calibrated | AUC is rank-based; rank-mean fusion; log-probabilities as a secondary score |
| Kaggle late-submission scores in a paper | **User to check the competition rules** before Stage 3 |
| Publishing derived labels and rendered images | Labels only if the rules allow; never images |
| LLM-assisted design and analysis | Full AI-use disclosure; venue policy check |
| Disk quota | §4 options; one model on disk at a time if needed |

## 7. Decisions needed from the user before step 0

1. Accept the HAI-DEF terms for **MedGemma 27B** and **MedSigLIP** on Hugging Face as HRDevz.
2. Storage: ask the admins for more quota, or approve deleting the old `data/cache` (113 GB, rebuildable).
3. Check that the competition rules allow publishing late-submission scores and derived labels.
4. Optional: the licence of the 7th / 1st place public label files, for the frontier reference.
