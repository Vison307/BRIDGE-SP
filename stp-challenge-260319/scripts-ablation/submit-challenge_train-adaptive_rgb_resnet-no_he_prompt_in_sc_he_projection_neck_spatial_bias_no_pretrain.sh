#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --time=72:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --output=./logs-ablation/%j.sbatch.out
#SBATCH --error=./logs-ablation/%j.sbatch.err



source ~/.bashrc
conda activate scconcept

set -euo pipefail


split="${1:-}"
run_id="$(date +%Y%m%d%H%M%S)"
if [[ -n "${split}" ]]; then
  job_tag="challenge_train_split${split}_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain"
else
  job_tag="challenge_train_missing_split_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain"
fi

if [[ -z "${split}" ]]; then
  echo "Usage: sbatch $0 <split>"
  echo "Example: sbatch $0 1"
  exit 1
fi

train_h5ad_path="./data/splits_challenge_train/train_split${split}.h5ad"
test_h5ad_path="./data/splits_challenge_train/test_split${split}.h5ad"

if [[ ! -f "${train_h5ad_path}" ]]; then
  echo "Training set not found: ${train_h5ad_path}"
  exit 1
fi
if [[ ! -f "${test_h5ad_path}" ]]; then
  echo "Test set not found: ${test_h5ad_path}"
  exit 1
fi

export WANDB_RUN_ID="${job_tag}"
export WANDB_RESUME=allow

echo "Running adaptive RGB-ResNet training without HE prompt injection, with HE projection neck, spatial-only sc attention bias, and without scConcept pretraining"
echo "split: ${split}"
echo "train_h5ad_path: ${train_h5ad_path}"
echo "test_h5ad_path: ${test_h5ad_path}"
echo "job_tag: ${job_tag}"

python train_adaptive_neighborhood_rgb_resnet.py \
  --config configs/splits_challenge_train_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain.yaml \
  --train_h5ad_path "${train_h5ad_path}" \
  --test_h5ad_path "${test_h5ad_path}"
