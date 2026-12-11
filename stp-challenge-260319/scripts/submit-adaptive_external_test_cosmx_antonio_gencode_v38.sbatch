#!/bin/bash
#SBATCH --job-name=external_cosmx_antonio_v38
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu-rtx5880
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --gpus-per-node=1
#SBATCH --time=72:00:00
#SBATCH --chdir=.
#SBATCH --output=./logs/%x_%j.sbatch.out
#SBATCH --error=./logs/%x_%j.sbatch.err

# Activate the Python environment used for training and prediction.
source ~/.bashrc
conda activate scconcept
set -euo pipefail

# Set the training configuration, best checkpoint, and preprocessing parameters saved by the same training run.
config_path="configs/splits_cosmx_human_breast_ffpe_b1_gene_intersection_adaptive_rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml"
base_dir="./lightning_logs/cosmx_ffpe_b1_gencode_v38_2329948_no_he_no_he_spatial_bias"
checkpoint_path="${base_dir}/checkpoints/step=7279-val/spearman_ema=0.7332.ckpt"
antonio_h5ad_root="./data/cosmx_gencode_v38/CosMx_Antonio_h5ad"

echo "checkpoint_path: ${checkpoint_path}"
echo "base_dir: ${base_dir}"
echo "antonio_h5ad_root: ${antonio_h5ad_root}"

# Construct spatial neighbors separately for each FOV and save predictions in its directory.
for h5ad_path in "${antonio_h5ad_root}"/*/*_gencode_v38_scconcept.h5ad; do
  fov_name="${h5ad_path##*/}"
  fov_name="${fov_name%.h5ad}"
  sample_dir="${h5ad_path%/*}"
  sample_name="${sample_dir##*/}"
  output_dir="${base_dir}/external_test_output_CosMx_Antonio_${sample_name}_${fov_name}_rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias"

  echo "Running ${sample_name}/${fov_name}"
  echo "output_dir: ${output_dir}"

  # Load EMA weights, reverse normalization using the training preprocessing parameters, and save prediction CSVs.
  python -u test_adaptive_neighborhood_external_rgb_resnet.py \
    --config "${config_path}" \
    --checkpoint-path "${checkpoint_path}" \
    --external-test-h5ad-path "${h5ad_path}" \
    --base-dir "${base_dir}" \
    --output-dir "${output_dir}" \
    --device cuda \
    --batch-size 16 \
    --num-workers "${SLURM_CPUS_PER_TASK}"
done
