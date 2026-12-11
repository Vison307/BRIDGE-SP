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

platform="${1:?usage: $0 <platform> <cancer> [checkpoint_path]}"
cancer="${2:?usage: $0 <platform> <cancer> [checkpoint_path]}"
checkpoint_override="${3:-}"

config_path="configs/splits_spatch_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain.yaml"

all_targets=(
  "CosMx_6K/COAD"
  "CosMx_6K/HCC"
  "CosMx_6K/OV"
  "Stereo-seq_v1.3/COAD"
  "Stereo-seq_v1.3/HCC"
  "Stereo-seq_v1.3/OV"
  "Visium_HD_FF/COAD"
  "Visium_HD_FF/HCC"
  "Visium_HD_FF/OV"
  "Visium_HD_FFPE/COAD"
  "Visium_HD_FFPE/HCC"
  "Visium_HD_FFPE/OV"
  "Xenium_5K/COAD"
  "Xenium_5K/HCC"
  "Xenium_5K/OV"
)

source_tag="${platform}/${cancer}"
targets=()
for target in "${all_targets[@]}"; do
  if [[ "${target}" != "${source_tag}" ]]; then
    targets+=("${target}")
  fi
done

run_id="$(date +%Y%m%d%H%M%S)"
job_tag="external_spatch_${platform}_${cancer}_to_others_${run_id}_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain"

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
  candidates=(lightning_logs/spatch_"${platform}"_"${cancer}"_*_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain)
  shopt -u nullglob

  IFS=$'\n' sorted_dirs=($(ls -dt "${candidates[@]}"))
  unset IFS
  base_dir="${sorted_dirs[0]}"

  shopt -s nullglob
  ckpt_candidates=("${base_dir}"/checkpoints/*.ckpt "${base_dir}"/checkpoints/*/*.ckpt)
  shopt -u nullglob

  metrics_csv_path="${base_dir}/checkpoints/lightning_logs/version_0/metrics.csv"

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

echo "====== External Adaptive Test: SPATCH ${platform}/${cancer} -> others (no_pretrain) ======"
echo "config_path: ${config_path}"
echo "base_dir: ${base_dir}"
echo "checkpoint_path: ${checkpoint_path}"
if [[ -n "${selected_step}" ]]; then
  echo "selected_step: ${selected_step}"
  echo "selected_val_spearman_ema: ${selected_spearman_ema}"
  echo "matched_metrics_step: ${selected_metrics_step}"
fi
echo "targets: ${targets[*]}"
echo "job_tag: ${job_tag}"
echo "==============================================================="

for target in "${targets[@]}"; do
  tech="${target%%/*}"
  tissue="${target##*/}"
  target_tag="${tech}_${tissue}"
  external_test_h5ad_path="./data/SPATCH/${tech}/${tissue}/16um_common_gene.h5ad"
  rgb_patch_dir="./data/SPATCH/${tech}/${tissue}/he_patches_224"
  output_dir="${base_dir}/external_test_output_spatch_${target_tag}_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain"
  pred_csv="${output_dir}/external_test_predictions.csv"

  echo "====== target: ${target} ======"
  echo "external_test_h5ad_path: ${external_test_h5ad_path}"
  echo "rgb_patch_dir: ${rgb_patch_dir}"
  echo "output_dir: ${output_dir}"

  if [[ -s "${pred_csv}" ]]; then
    echo "skip: already succeeded (${pred_csv})"
    continue
  fi

  python test_adaptive_neighborhood_external_rgb_resnet.py \
    --config "${config_path}" \
    --checkpoint-path "${checkpoint_path}" \
    --external-test-h5ad-path "${external_test_h5ad_path}" \
    --base-dir "${base_dir}" \
    --rgb-patch-dir "${rgb_patch_dir}" \
    --output-dir "${output_dir}" \
    --device cuda \
    --batch-size 16 \
    --num-workers 16
done
