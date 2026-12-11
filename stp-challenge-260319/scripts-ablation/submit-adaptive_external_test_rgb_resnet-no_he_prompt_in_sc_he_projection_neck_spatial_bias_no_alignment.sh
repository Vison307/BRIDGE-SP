#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu-rtx5880
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=72:00:00
#SBATCH --output=./logs-ablation/%j.sbatch.out
#SBATCH --error=./logs-ablation/%j.sbatch.err

source ~/.bashrc
conda activate scconcept

set -euo pipefail

split_arg="${1:-}"
source_domain="${2:-188374}"
target_domain="${3:-challenge_test}"
checkpoint_override="${4:-}"
rgb_patch_dir_override="${5:-}"

if [[ -z "${split_arg}" ]]; then
  echo "Usage: bash $0 <split[,split2,...]> [source_domain] [target_domain] [checkpoint_path] [rgb_patch_dir]"
  echo "Example: bash $0 1 188374 challenge_test"
  echo "Example: bash $0 1,2,3 188374 challenge_test"
  echo "Example: bash $0 2 188374 challenge_test ./lightning_logs/xxx/checkpoints/last.ckpt ./data/challenge_test_patches_224"
  exit 1
fi

split_values=()
IFS=',' read -r -a raw_split_values <<< "${split_arg}"
for raw_split in "${raw_split_values[@]}"; do
  split="${raw_split//[[:space:]]/}"
  if [[ -z "${split}" ]]; then
    echo "Empty value in split list: ${split_arg}"
    exit 1
  fi
  split_values+=("${split}")
done

if [[ ${#split_values[@]} -eq 0 ]]; then
  echo "No splits parsed: ${split_arg}"
  exit 1
fi

config_path="configs/splits_${source_domain}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment.yaml"
default_external_test_h5ad_path=""
default_rgb_patch_dir=""

if [[ ! -f "${config_path}" ]]; then
  echo "Configuration file not found: ${config_path}"
  exit 1
fi

case "${target_domain}" in
  challenge_test)
    default_external_test_h5ad_path="./data/challenge_test.h5ad"
    default_rgb_patch_dir="./data/challenge_test_patches_224"
    ;;
  challenge_train)
    default_external_test_h5ad_path="./data/challenge_train.h5ad"
    default_rgb_patch_dir="./data/challenge_train_patches_224"
    ;;
  188374)
    default_external_test_h5ad_path="./data/glioma_sp_188374_26um.h5ad"
    default_rgb_patch_dir="./data/he_patches_188374_test_224"
    ;;
  xenium)
    default_external_test_h5ad_path="./data/xenium_test.h5ad"
    default_rgb_patch_dir="./data/he_patches_xenium_224"
    ;;
  *)
    echo "Unknown target_domain: ${target_domain} (supported: challenge_test/challenge_train/188374/xenium)"
    exit 1
    ;;
esac

split_list_label="$(IFS=-; echo "${split_values[*]}")"
run_id="$(date +%Y%m%d%H%M%S)"
if [[ "${source_domain}" == "xenium" ]]; then
  job_tag="external_xenium_splits${split_list_label}_to_${target_domain}_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment"
else
  job_tag="external_${source_domain}_splits${split_list_label}_to_${target_domain}_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment"
fi

echo "====== External Adaptive Test (RGB-ResNet without HE prompt injection, with HE projection neck, spatial-only sc attention bias, and alignment loss disabled) ======"
echo "split_list: ${split_arg}"
echo "source_domain: ${source_domain}"
echo "target_domain: ${target_domain}"
echo "config_path: ${config_path}"
echo "job_tag: ${job_tag}"
echo "=================================================="

for split in "${split_values[@]}"; do
  external_test_h5ad_path="${default_external_test_h5ad_path}"
  rgb_patch_dir="${default_rgb_patch_dir}"

  if [[ "${target_domain}" == "${source_domain}" ]] && [[ "${source_domain}" != "xenium" ]]; then
    external_test_h5ad_path="./data/splits_${source_domain}/test_split${split}.h5ad"
  fi
  if [[ "${target_domain}" == "${source_domain}" ]] && [[ "${source_domain}" == "xenium" ]]; then
    external_test_h5ad_path="./data/xenium_test.h5ad"
  fi

  if [[ -n "${rgb_patch_dir_override}" ]]; then
    rgb_patch_dir="${rgb_patch_dir_override}"
  fi

  if [[ ! -f "${external_test_h5ad_path}" ]]; then
    echo "External test set not found: ${external_test_h5ad_path}"
    exit 1
  fi

  if [[ ! -d "${rgb_patch_dir}" ]]; then
    echo "RGB patch directory not found: ${rgb_patch_dir}"
    exit 1
  fi

  base_dir=""
  checkpoint_path=""
  selected_step=""
  selected_spearman_ema=""
  selected_metrics_step=""

  if [[ -n "${checkpoint_override}" ]]; then
    checkpoint_path="${checkpoint_override}"
    if [[ ! -f "${checkpoint_path}" ]]; then
      echo "Specified checkpoint does not exist: ${checkpoint_path}"
      exit 1
    fi
    parent_dir="$(dirname "${checkpoint_path}")"
    if [[ "$(basename "${parent_dir}")" == "checkpoints" ]]; then
      base_dir="$(dirname "${parent_dir}")"
    else
      base_dir="${parent_dir}"
    fi
  else
    shopt -s nullglob
    if [[ "${source_domain}" == "xenium" ]]; then
      candidates=(lightning_logs/xenium_*_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment)
    else
      candidates=(lightning_logs/${source_domain}_split${split}_*_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment)
    fi
    shopt -u nullglob
    if [[ ${#candidates[@]} -eq 0 ]]; then
      echo "No matching training directory found: ${candidates[@]}"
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
    if reader.fieldnames is None:
        raise SystemExit("metrics.csv is empty or has no header")
    if "step" not in reader.fieldnames or "val/spearman_ema" not in reader.fieldnames:
        raise SystemExit("metrics.csv is missing step or val/spearman_ema columns")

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

    # Match the exact step first; if unavailable, allow step +/- 1.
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

    if [[ -z "${checkpoint_path}" ]]; then
      echo "No checkpoint selected by exact val/spearman_ema values in metrics.csv; stopping."
      exit 1
    fi
  fi

  echo "------ Running split ${split} ------"
  echo "split: ${split}"
  echo "base_dir: ${base_dir}"
  echo "checkpoint_path: ${checkpoint_path}"
  if [[ -n "${selected_step}" ]]; then
    echo "selected_step: ${selected_step}"
    echo "selected_val_spearman_ema: ${selected_spearman_ema}"
    if [[ -n "${selected_metrics_step}" ]]; then
      echo "matched_metrics_step: ${selected_metrics_step}"
    fi
  fi
  echo "external_test_h5ad_path: ${external_test_h5ad_path}"
  echo "rgb_patch_dir: ${rgb_patch_dir}"
  echo "output_dir: ${base_dir}/external_test_output_${target_domain}_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment"
  echo "------------------------------------"

  python test_adaptive_neighborhood_external_rgb_resnet.py \
    --config "${config_path}" \
    --checkpoint-path "${checkpoint_path}" \
    --external-test-h5ad-path "${external_test_h5ad_path}" \
    --base-dir "${base_dir}" \
    --rgb-patch-dir "${rgb_patch_dir}" \
    --output-dir "${base_dir}/external_test_output_${target_domain}_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment" \
    --device cuda \
    --batch-size 16 \
    --num-workers 16
done

