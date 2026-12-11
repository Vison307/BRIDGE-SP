#!/bin/bash
#SBATCH --job-name=cosmx_ffpe_b1_v38
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu-rtx5880
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=72:00:00
#SBATCH --chdir=.
#SBATCH --output=./logs/%x_%j.sbatch.out
#SBATCH --error=./logs/%x_%j.sbatch.err

# Use the BRIDGE-SP training environment.
source ~/.bashrc
conda activate scconcept
set -euo pipefail

# Use separate training records and lightning_logs output directories for each Slurm job.
job_tag="cosmx_ffpe_b1_gencode_v38_${SLURM_JOB_ID}_no_he_no_he_spatial_bias"
export WANDB_RUN_ID="${job_tag}"
export WANDB_MODE=offline
export WANDB_RESUME=allow

# Use the breast-intersection training configuration with inputs replaced by GENCODE v38-mapped 971-gene data.
python -u train_adaptive_neighborhood_rgb_resnet.py \
  --config configs/splits_cosmx_human_breast_ffpe_b1_gene_intersection_adaptive_rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml \
  --wandb.run_name "${job_tag}"
