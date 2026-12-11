#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu-rtx5880
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --time=72:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --output=./logs/%j.sbatch.out
#SBATCH --error=./logs/%j.sbatch.err



source ~/.bashrc
conda activate scconcept

set -euo pipefail

mkdir -p logs

run_id="$(date +%Y%m%d%H%M%S)"
job_tag="xenium_${run_id}_adaptive_rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias"

train_h5ad_path="./data/xenium_train.h5ad"
test_h5ad_path="./data/xenium_test.h5ad"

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

echo "Running adaptive RGB-ResNet training without HE branch, without HE prompt injection, with spatial-only sc attention bias"
echo "train_h5ad_path: ${train_h5ad_path}"
echo "test_h5ad_path: ${test_h5ad_path}"
echo "job_tag: ${job_tag}"

python train_adaptive_neighborhood_rgb_resnet.py \
  --config configs/splits_xenium_adaptive_rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml \
  --train_h5ad_path "${train_h5ad_path}" \
  --test_h5ad_path "${test_h5ad_path}"
