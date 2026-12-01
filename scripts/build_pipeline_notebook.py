# Copyright 2026 Husnain Rasool
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Write notebooks/Team10_pipeline.ipynb: the course submission notebook that walks through the whole pipeline
(data loading, preprocessing, labels, model, training, validation, inference) by calling the repository's code.

    python scripts/build_pipeline_notebook.py
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent.parent / "notebooks/Team10_pipeline.ipynb"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Team 10 · RSNA 2026 Knee Abnormality Detection: full pipeline

**Team 10:** Muhammad Husnain Rasool (202495987), Galymzhan Zharas (201820562), Mahdi Habibi (202463034) ·
CSCI 785 Advanced Computer Vision, Nazarbayev University (instructor: Anh Tu Nguyen) · final project ·
repository: https://github.com/HRDevelops/rsna-knee (tag `v1.0-course-report`)

This notebook walks through the pipeline **in order**: data loading → preprocessing (cache) → labels from reports →
model → training → validation → inference. Every step calls the code in this repository, so what you read here is
what produced the results in the report. The heavy steps (the 531 GB DICOM decode, 70B-parameter LLM labelling,
H100 training) were run as cluster jobs (the `slurm/` scripts); here they are shown with the exact commands and
small runnable examples.

**Data.** The RSNA competition data are not included and may not be redistributed (RSNA MIRA research-use
agreement). To run the cells, download the competition data from Kaggle and set `RSNA_ROOT` (the folder that holds
`data/raw/`)."""),
    md("""## Sources and what is our own work

| Part | Source | Status |
|---|---|---|
| Window-MIL idea: windows of 3 adjacent slices, five anatomical slots (18/14/12/8/12 slices), CoAtNet-2 encoder, per-finding attention pooling | Public Kaggle kernel *Knee MRI: twelve findings from a single model* by Dread Development (https://www.kaggle.com/code/dreaddevelopment/knee-mri-twelve-findings-from-a-single-model) | **Adapted**: re-implemented from scratch in `src/rsna_knee/wmil.py`; none of its weights, labels or checkpoints were used |
| CoAtNet-2 / DINOv2 backbones | `timm` (https://github.com/huggingface/pytorch-image-models), ImageNet / DINOv2 pre-trained weights | Library + pre-trained weights |
| DICOM decoding | `pydicom`, `pylibjpeg` (JPEG Lossless / JPEG 2000) | Library |
| LLM serving; report-reading models | `vLLM`; Qwen2.5-72B-Instruct, Llama-3.3-70B-Instruct (open weights) | Library + models |
| **Report-to-label engine** (rubric, prompts, calibration, strategy selection, noisy-student blend) | `scripts/label_reports.py`, `configs/rubric_v2.yaml`, `scripts/build_labels_v2_final.py`, `scripts/build_labels_v3_candidate.py` | **Own work** |
| **Report-template clustering and grouped folds** | `scripts/cluster_reports.py`, `scripts/build_folds.py` | **Own work** |
| **Laterality resolution** (report-validated side table, tag, geometry rule) | `scripts/extract_side.py`, `src/rsna_knee/wmil.py` (`resolve_slot_sides`, `normalize_orientation`) | **Own work** |
| **DINOv2 slot model** (baseline) | `src/rsna_knee/model.py`, `scripts/train.py` | **Own work** |
| **Cache builder, training loop, evaluation, Kaggle inference with time-budget guard** | `scripts/build_cache_wmil.py`, `scripts/train_wmil.py`, `src/rsna_knee/infer_wmil.py`, `notebooks/submit-exp021.ipynb` | **Own work** (window-MIL logic adapted as above) |
| **All post-competition experiments and analyses** (preprocessing ladder, geometry, ACL test, label-error attribution, open-VLM pilot) | `scripts/`, `docs/research/`, `docs/EXPERIMENTS.md` | **Own work** |

Cells below are marked **[OWN]** or **[ADAPTED]** accordingly."""),
    code("""import os, sys
from pathlib import Path
REPO = Path.cwd().parent if (Path.cwd().parent / "src").exists() else Path.cwd()
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
RSNA_ROOT = Path(os.environ.get("RSNA_ROOT", REPO))          # folder with data/raw/ (competition data)
RAW = RSNA_ROOT / "data/raw"
print("repo:", REPO, "| data present:", (RAW / "train.csv").exists())"""),

    md("""## 1. Data loading [OWN]

`train.csv`: one row per study with the free-text `Report` and the 12 label columns (filled for only 58 studies).
`train_series.csv`: one row per series with plane and fluid-sensitivity flags. DICOMs live in
`train_series/<study>/<series>/<slice>.dcm`."""),
    code("""import pandas as pd
from rsna_knee.wmil import TARGET_COLUMNS as T
if (RAW / "train.csv").exists():
    train = pd.read_csv(RAW / "train.csv")
    series = pd.read_csv(RAW / "train_series.csv")
    gold = train.dropna(subset=T)
    print(f"{len(train)} studies, {len(series)} series, {len(gold)} expert-labelled studies")
    print(series.Anatomical_Plane.value_counts().to_dict())
    display(gold[T].mean().round(2).rename("gold-58 positive rate").to_frame().T)"""),

    md("""## 2. Preprocessing: decode once into a cache [OWN, window layout ADAPTED]

For each study: order slices geometrically, assign series to five slots (sagittal fluid-sensitive / other, coronal
fluid-sensitive / other, axial), take 18/14/12/8/12 slices from the central 6–94% of each stack, crop 140 mm, resample
to 336 px, normalise intensity per series, and mirror right knees so that medial is always on the same side. The full
cache (31.8 GB) was built on the cluster:

```bash
python scripts/build_cache_wmil.py      # via slurm/cache_build_wmil.sbatch
```"""),
    code("""from rsna_knee import wmil
if (RAW / "train.csv").exists():
    uid = gold.StudyInstanceUID.iloc[0]
    rows = series[series.StudyInstanceUID == uid].rename(columns={
        "SeriesInstanceUID": "series_uid", "Anatomical_Plane": "plane", "Fluid_Sensitive": "fluid"})
    stack, present, metas = wmil.decode_study(RAW / "train_series" / uid, rows[["series_uid", "plane", "fluid"]].to_dict("records"))
    stack = wmil.normalize_orientation(stack, metas, wmil.resolve_slot_sides(metas, None))   # laterality [OWN]
    print("cached tensor:", stack.shape, stack.dtype, "| slots present:", present.astype(int).tolist())"""),

    md("""## 3. Labels from the reports [OWN]

Two open LLMs read every report against the severity rubric (`configs/rubric_v2.yaml`) and return, per finding,
present/absent/uncertain, a probability, a severity phrase and a quote (cluster job, vLLM):

```bash
python scripts/label_reports.py --model Qwen/Qwen2.5-72B-Instruct-AWQ --reports data/raw/train.csv \\
       --rubric configs/rubric_v2.yaml --out artifacts/labels/qwen.parquet --tensor-parallel-size 2
```

Then per-finding Platt calibration on the 58 expert studies, strategy choice by leave-one-out AUC (labels v2), and
one noisy-student blend with an image model's out-of-fold predictions (labels v3):

```bash
python scripts/build_labels_v2_final.py --qwen ... --llama ... --gold data/raw/train.csv --out artifacts/labels/labels_v2_final.parquet
python scripts/build_labels_v3_candidate.py --report artifacts/labels/labels_v2_final.parquet --exp002-dir artifacts/exp002_dinov2s_slot_v2labels ...
```"""),
    code("""import yaml
rub = yaml.safe_load(open(REPO / "configs/rubric_v2.yaml", encoding="utf-8"))["label_rubrics"]
print("ACL positive:", rub["ACL"]["positive"][0]); print("ACL negative:", rub["ACL"]["negative"][0])"""),

    md("""## 4. Model: window-level attention MIL [ADAPTED architecture, OWN implementation]

Windows of 3 adjacent slices (never crossing a slot) → CoAtNet-2 → one attention head per finding over all windows →
12 logits. See `src/rsna_knee/wmil.py` (`WindowMIL`, `candidate_centers`, `gather_windows`)."""),
    code("""import torch
model = wmil.WindowMIL("coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k", pretrained=False)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
x = torch.zeros(1, 4, 3, 384, 384)                       # 1 study, 4 windows of 3 slices
with torch.no_grad():
    print("logits shape:", model(x).shape)                # (1, 12)"""),

    md("""## 5. Training [OWN]

Config `configs/exp018_coatnet2_wmil_v3labels.yaml`: AdamW (backbone 3e-5, head 1e-3, weight decay 0.02), one-cycle,
16 epochs, 8 studies per batch with 12 sampled windows each, BCE on soft labels with per-finding positive weights,
top-3 epoch weight averaging, bf16. One fold per cluster job; the main submission used 2 seeds × 5 folds.

```bash
python scripts/train_wmil.py --config configs/exp018_coatnet2_wmil_v3labels.yaml --fold 0 --out artifacts
# slurm: sbatch --array=0-4 slurm/train_wmil.sbatch configs/exp018_coatnet2_wmil_v3labels.yaml
```"""),
    code("""cfg = yaml.safe_load(open(REPO / "configs/exp018_coatnet2_wmil_v3labels.yaml"))
print(cfg["model"]); print(cfg["train"])"""),

    md("""## 6. Validation [OWN]

- **Folds:** 5-fold GroupKFold over 3,681 report-template clusters (`scripts/cluster_reports.py`, `scripts/build_folds.py`).
- **OOF macro-AUC** against the report labels (selection), **gold-58** against expert labels (tripwire), **leaderboard**.
- **Paired cluster bootstrap** for every comparison (`scripts/ladder_label_bootstrap.py` shows the method).
- Per-finding table of the report: `scripts/report_tables.py`."""),
    code("""import numpy as np
from sklearn.metrics import roc_auc_score
def macro_auc(y_true, y_prob):
    \"\"\"Challenge metric: unweighted mean of the 12 per-finding ROC-AUCs.\"\"\"
    return float(np.mean([roc_auc_score(y_true[:, j], y_prob[:, j]) for j in range(y_true.shape[1])]))
rng = np.random.default_rng(0)
y = rng.integers(0, 2, (200, 12)); p = np.clip(y * 0.3 + rng.random((200, 12)) * 0.7, 0, 1)
print("toy macro-AUC:", round(macro_auc(y, p), 3))"""),

    md("""## 7. Inference (Kaggle, offline) [OWN]

`notebooks/submit-exp021.ipynb` (main, 10 checkpoints) and `notebooks/submit-exp018-2fold.ipynb` (efficiency): decode
with a bounded thread pool, fp16 on 2×T4, a wall-clock guard that drops checkpoints rather than studies, and strict
output checks. `notebooks/demo_three_studies.ipynb` runs the 2-checkpoint model on three expert-labelled studies (the
public copy has no MRI images).

## Results (from the report)

| Model | OOF | Gold-58 | Public | Private |
|---|---|---|---|---|
| DINOv2 slot (baseline) | 0.863 | 0.890 | 0.893 | — |
| Window-MIL, 10 checkpoints | **0.884** | **0.911** | **0.929** | **0.912** |"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT)
