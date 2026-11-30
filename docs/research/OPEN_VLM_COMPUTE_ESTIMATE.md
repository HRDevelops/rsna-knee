# Open-VLM study: compute estimate (Phase 0F, measured 2026-12-01)

## 1. Measured (one H100 80GB, vLLM 0.34.0, batch = 30 studies per call, protocol v0.2 schema-constrained JSON)

| Model (revision) | Init (s) | s / study, cond A | s / study, B | s / study, C | s / study, D | s / study, E | Prompt tokens, C (mean / max) | Output tokens, C | Peak GPU mem | Mean GPU util |
|---|---|---|---|---|---|---|---|---|---|---|
| MedGemma 1.5 4B (`91850547`) | 36 | 0.18 | 0.83 | 0.82 | 0.80 | 0.64 | 4,608 / 6,235 | 820 | 77.7 GB* | 44% |
| Qwen3-VL-8B (`0c351dd0`) | 28 | 0.14 | 1.10 | 1.07 | 1.06 | 0.68 | 12,234 / 17,326 | 677 | 75.4 GB* | 83% |

\* vLLM reserves about 90% of GPU memory by design; this is not the model's true footprint (MedGemma 4B weights:
8.6 GB).

**Notes.**
- The first run (protocol v0.1, free JSON) was slower, with init 189 s / 133 s including compile, and MedGemma
  outputs ran to the 1,500-token cap.
- Image tokens differ by model family:
  - Gemma-family models resize each page to 896 px, about 256 tokens per image. Overview tiles therefore reach the
    model at about 224 px.
  - Qwen-VL at our 1024² pixel cap uses about 1,000 tokens per page.
- Plan v0's "8k input tokens" assumption was right for Gemma (4.6k) and wrong for Qwen (12.2k).

**Phase 0 compute used.**
- GPU: 0.30 H100-h (jobs 58723: 12 min 52 s; 58727: 5 min 19 s). Budget was 2 GPU-h.
- CPU: 4 × about 15 min ZEN4 for rendering 60 studies; one cancelled 10-min run.

## 2. Extrapolation to the full training set (4,407 studies, one condition)

Measured per-study times at batch 30 are pessimistic: larger batches raise utilisation, especially for MedGemma at 44%.

| Model | Optimistic | Typical | Pessimistic | Basis |
|---|---|---|---|---|
| MedGemma 1.5 4B | 0.4 h | 0.7 h | 1.0 h | measured 0.82 s/study at batch 30; 2× from bigger batches |
| Qwen3-VL-8B | 0.7 h | 1.0 h | 1.3 h | measured 1.07 s/study at 83% utilisation (little headroom) |
| 27–32B dense (MedGemma 27B, Gemma 3 27B, Lingshu-32B, Qwen2.5-VL-32B) | 2 h | 4 h | 8 h | **not measured**; 3–6× the 8B time per study (about 4× parameters) |
| Qwen3-VL-235B-A22B FP8 (4 × H100) | 8 GPU-h | 20 GPU-h | 40 GPU-h | **not measured**; 22B active, tensor-parallel overhead |

## 3. Phase budgets (proposed caps)

| Phase | Work | Cap |
|---|---|---|
| 1 | 4 models (two 27B, two 32B) × 5 conditions × 58 gold + 30 pilot studies, plus init | **6 GPU-h** |
| 2 | Reliability analysis (CPU) + paraphrase-variance reads on the pilot | 2 GPU-h |
| 3 | ≤ 2 teachers × conditions A + C × 4,407 studies | **25 GPU-h** (pessimistic 2 × 2 × 8 h = 32 h; stop at 25 and report) |
| 4 | Matched students: about 3 targets × 5 folds × 2 seeds × 2.6 h, plus fold-0 screens | about 90 GPU-h |
| 5 | ≤ 4 late Kaggle submissions (Kaggle GPU, about 100 min each) | — |

Before Phase 3, a 1-GPU-hour throughput run of each selected 27–32B teacher on 200 studies replaces the
extrapolations in §2.
