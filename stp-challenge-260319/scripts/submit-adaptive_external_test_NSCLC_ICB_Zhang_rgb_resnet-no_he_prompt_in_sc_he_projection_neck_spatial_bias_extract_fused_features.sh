#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu-rtx5880
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=72:00:00
#SBATCH --output=./logs/%j.sbatch.out
#SBATCH --error=./logs/%j.sbatch.err



source ~/.bashrc
conda activate scconcept

set -euo pipefail

mkdir -p logs

split_arg="${1:-}"
source_domain="${2:-challenge_train}"
checkpoint_override="${3:-}"
target_domain="NSCLC_ICB_Zhang"
nsclc_base_dir="./data/NSCLC_ICB_Zhang"

sample_ids=(
  P01 P02 P03 P04 P05 P06 P07 P09 P11 P12
  P15 P16 P17 P19
)

if [[ -z "${split_arg}" ]]; then
  echo "Usage: sbatch $0 <split[,split2,...]> [source_domain] [checkpoint_path]"
  echo "Example: sbatch $0 1"
  echo "Example: sbatch $0 1,2,3"
  echo "Example: sbatch $0 2 188374 ./lightning_logs/xxx/checkpoints/last.ckpt"
  exit 1
fi

split_values=()
IFS=',' read -r -a raw_split_values <<< "${split_arg}"
for raw_split in "${raw_split_values[@]}"; do
  split="${raw_split//[[:space:]]/}"
  split_values+=("${split}")
done

config_path="configs/splits_${source_domain}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml"
split_list_label="$(IFS=-; echo "${split_values[*]}")"
run_id="$(date +%Y%m%d%H%M%S)"
job_tag="external_${source_domain}_splits${split_list_label}_to_${target_domain}_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_fused_features"

echo "====== External Adaptive Test Fused Feature Extraction (RGB-ResNet no HE prompt in sc, HE projection neck, spatial bias) ======"
echo "split_list: ${split_arg}"
echo "source_domain: ${source_domain}"
echo "target_domain: ${target_domain}"
echo "config_path: ${config_path}"
echo "nsclc_base_dir: ${nsclc_base_dir}"
echo "sample_ids: ${sample_ids[*]}"
echo "job_tag: ${job_tag}"
echo "=================================================="

for split in "${split_values[@]}"; do
  base_dir=""
  checkpoint_path=""
  selected_step=""
  selected_spearman_ema=""
  selected_metrics_step=""

  if [[ -n "${checkpoint_override}" ]]; then
    checkpoint_path="${checkpoint_override}"
    parent_dir="$(dirname "${checkpoint_path}")"
    if [[ "$(basename "${parent_dir}")" == "checkpoints" ]]; then
      base_dir="$(dirname "${parent_dir}")"
    else
      base_dir="${parent_dir}"
    fi
  else
    shopt -s nullglob
    candidates=(lightning_logs/${source_domain}_split${split}_*_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias)
    shopt -u nullglob
    if [[ ${#candidates[@]} -eq 0 ]]; then
      echo "No matching training directory found: lightning_logs/${source_domain}_split${split}_*_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias"
      exit 1
    fi

    IFS=$'\n' sorted_dirs=($(ls -dt "${candidates[@]}"))
    unset IFS
    base_dir="${sorted_dirs[0]}"

    shopt -s nullglob
    ckpt_candidates=("${base_dir}"/checkpoints/*.ckpt "${base_dir}"/checkpoints/*/*.ckpt)
    shopt -u nullglob

    if [[ ${#ckpt_candidates[@]} -eq 0 ]]; then
      echo "No checkpoint found under ${base_dir}/checkpoints"
      exit 1
    fi

    metrics_csv_path="${base_dir}/checkpoints/lightning_logs/version_0/metrics.csv"
    if [[ ! -f "${metrics_csv_path}" ]]; then
      echo "metrics.csv not found: ${metrics_csv_path}"
      exit 1
    fi

    selection_result="$(
      python - "${metrics_csv_path}" "${ckpt_candidates[@]}" <<'PY'
import csv
import os
import re
import sys
from typing import Dict, Optional, Tuple


def parse_step(raw_step: str) -> Optional[int]:
    value = raw_step.strip()
    if not value:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def parse_score(raw_score: str) -> Optional[float]:
    value = raw_score.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


metrics_csv_path = sys.argv[1]
checkpoint_candidates = sys.argv[2:]

step_to_score: Dict[int, float] = {}
with open(metrics_csv_path, newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    for row in reader:
        step = parse_step(row.get("step", ""))
        score = parse_score(row.get("val/spearman_ema", ""))
        if step is None or score is None:
            continue
        previous = step_to_score.get(step)
        if previous is None:
            step_to_score[step] = score
            continue
        if score != previous:
            raise SystemExit(
                f"Multiple distinct nonempty val/spearman_ema values for step={step} in metrics.csv: {previous:.15g} vs {score:.15g}"
            )

best_result: Optional[Tuple[float, int, str, int]] = None
for checkpoint_path in checkpoint_candidates:
    checkpoint_name = os.path.basename(checkpoint_path)
    if "spearman_ema=" not in checkpoint_name:
        continue

    step_match = re.search(r"step=(\d+)", checkpoint_path)
    if step_match is None:
        continue

    checkpoint_step = int(step_match.group(1))
    matched_step: Optional[int] = None
    score: Optional[float] = None

    if checkpoint_step in step_to_score:
        matched_step = checkpoint_step
        score = step_to_score[checkpoint_step]
    elif (checkpoint_step - 1) in step_to_score:
        matched_step = checkpoint_step - 1
        score = step_to_score[checkpoint_step - 1]
    elif (checkpoint_step + 1) in step_to_score:
        matched_step = checkpoint_step + 1
        score = step_to_score[checkpoint_step + 1]

    if score is None or matched_step is None:
        continue

    candidate = (score, checkpoint_step, checkpoint_path, matched_step)
    if best_result is None or candidate > best_result:
        best_result = candidate

if best_result is None:
    raise SystemExit(
        "No checkpoint with step=xx and spearman_ema=xx matches val/spearman_ema in metrics.csv at the exact step or step +/- 1"
    )

score, checkpoint_step, checkpoint_path, matched_step = best_result
print(f"{checkpoint_path}\t{checkpoint_step}\t{score:.15g}\t{matched_step}")
PY
    )"

    IFS=$'\t' read -r checkpoint_path selected_step selected_spearman_ema selected_metrics_step <<< "${selection_result}"
  fi

  for sample_id in "${sample_ids[@]}"; do
    external_test_h5ad_path="${nsclc_base_dir}/challenge_genes/${sample_id}.h5ad"
    rgb_patch_dir="${nsclc_base_dir}/he_patches_${sample_id}_224"
    output_dir="${base_dir}/external_test_output_${target_domain}_${sample_id}_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_fused_features"

    echo "------ Running split ${split}, sample ${sample_id} ------"
    echo "split: ${split}"
    echo "sample_id: ${sample_id}"
    echo "base_dir: ${base_dir}"
    echo "checkpoint_path: ${checkpoint_path}"
    if [[ -n "${selected_step}" ]]; then
      echo "selected_step: ${selected_step}"
      echo "selected_val_spearman_ema: ${selected_spearman_ema}"
      echo "matched_metrics_step: ${selected_metrics_step}"
    fi
    echo "external_test_h5ad_path: ${external_test_h5ad_path}"
    echo "rgb_patch_dir: ${rgb_patch_dir}"
    echo "output_dir: ${output_dir}"
    echo "------------------------------------"

    python test_adaptive_neighborhood_external_rgb_resnet_extract_fused_features.py \
      --config "${config_path}" \
      --checkpoint-path "${checkpoint_path}" \
      --external-test-h5ad-path "${external_test_h5ad_path}" \
      --base-dir "${base_dir}" \
      --rgb-patch-dir "${rgb_patch_dir}" \
      --output-dir "${output_dir}" \
      --device cuda \
      --batch-size 16 \
      --num-workers 16 \
      --save-predictions-csv external_test_fused_features.csv
  done
done
