#!/bin/bash
# Open-VLM Phase 0: render pilot + donor studies to PNG pages (CPU). Writes about 1 GB.
# DISK_PROJECTION_GB: 1
#SBATCH --job-name=vlm_render
#SBATCH --partition=ZEN4
#SBATCH --qos=issai-zen4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --mem=24GB
set -euo pipefail
source /shared/home/$USER/rsna-knee/venv/bin/activate
export RSNA_ROOT=/shared/home/$USER/rsna-knee
cd "$RSNA_ROOT/code"
python scripts/vlm/render.py --uids-file $RSNA_ROOT/artifacts/vlm/pilot_uids.txt --out $RSNA_ROOT/artifacts/vlm/pages --shard ${SLURM_ARRAY_TASK_ID}/4
