#!/bin/bash
# Open-VLM Phase 0 feasibility pilot: MedGemma 1.5 4B and Qwen3-VL-8B on 30 non-gold studies x 5 conditions.
# Hard cap: 1 GPU x 1 h (Phase 0 budget is 2 GPU-h in total). Separate vLLM env on datahub; writes a few MB.
# DISK_PROJECTION_GB: 1
#SBATCH --job-name=vlm_pilot
#SBATCH --partition=H100
#SBATCH --qos=issai-h100
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=128GB
set -uo pipefail
source /datahub/husnain.rasool/envs/vlm/bin/activate
export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/datahub/husnain.rasool/vllm_cache TRITON_CACHE_DIR=/datahub/husnain.rasool/triton_cache
M=/datahub/harirai/husnain.rasool/llm_models
OUT=/shared/home/$USER/rsna-knee/artifacts/vlm/pilot_runs_v02
cd /shared/home/$USER/rsna-knee/code/scripts/vlm
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python run_pilot.py --model-dir $M/medgemma-1.5-4b-it --name medgemma-1.5-4b --out $OUT
python run_pilot.py --model-dir $M/Qwen3-VL-8B-Instruct --name qwen3-vl-8b --out $OUT
