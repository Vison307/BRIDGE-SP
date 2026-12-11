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

platform="${1:?usage: $0 <platform> <cancer>}"
cancer="${2:?usage: $0 <platform> <cancer>}"

run_id="$(date +%Y%m%d%H%M%S)"
job_tag="spatch_${platform}_${cancer}_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain"

train_h5ad_path="./data/SPATCH/${platform}/${cancer}/16um_common_gene.h5ad"
rgb_patch_dir="./data/SPATCH/${platform}/${cancer}/he_patches_224"

export WANDB_RUN_ID="${job_tag}"
export WANDB_RESUME=allow

echo "Running SPATCH adaptive RGB-ResNet training without HE prompt injection, with HE projection neck, spatial-only sc attention bias, and without scConcept pretraining"
echo "platform: ${platform}"
echo "cancer: ${cancer}"
echo "train_h5ad_path: ${train_h5ad_path}"
echo "rgb_patch_dir: ${rgb_patch_dir}"
echo "job_tag: ${job_tag}"

python train_adaptive_neighborhood_rgb_resnet.py \
  --config configs/splits_spatch_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain.yaml \
  --train_h5ad_path "${train_h5ad_path}" \
  --test_h5ad_path null \
  --rgb_patch_dir "${rgb_patch_dir}" \
  --test_rgb_patch_dir null
