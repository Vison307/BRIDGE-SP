"""External inference runner for RGB-ResNet experiments."""

from __future__ import annotations

import argparse
import contextlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.rgb_resnet.builder import build_concept_model, setup_logging
from experiments.rgb_resnet.experiment_config import get_non_null
from experiments.rgb_resnet.inference_builder import (
    build_inference_data,
    build_inference_module,
)
from preprocess.protein_preprocessor import ProteinPreprocessor
from utils.benchmark_metrics import compute_moran, compute_scc_cos_pcc
from utils.config import Config
from utils.data_utils import ensure_dir

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for external inference."""
    parser = argparse.ArgumentParser(
        description="Use a trained model checkpoint to run external RGB-ResNet inference.",
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--checkpoint-path", type=str, required=True, help="Path to trained .ckpt")
    parser.add_argument("--external-test-h5ad-path", type=str, required=True, help="Path to external test h5ad")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Training output dir containing preprocessing assets. If omitted, infer from checkpoint path.",
    )
    parser.add_argument("--rgb-patch-dir", type=str, default=None, help="Omit for no-RGB no-HE inference")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for predictions/metrics")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--scconcept-num-neighbors", type=int, default=None)
    parser.add_argument("--lstm-num-neighbors", type=int, default=None)
    parser.add_argument("--spatial-coords", type=str, nargs=2, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-predictions-csv", type=str, default="external_test_predictions.csv")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def infer_base_dir(checkpoint_path: Path, base_dir_arg: Optional[str]) -> Path:
    """Infer the training run directory that stores preprocessing assets."""
    if base_dir_arg:
        base_dir = Path(base_dir_arg).expanduser().resolve()
    else:
        parent = checkpoint_path.parent
        base_dir = parent.parent if parent.name == "checkpoints" else parent
    if not base_dir.exists():
        raise FileNotFoundError(f"base_dir does not exist: {base_dir}")
    return base_dir


def move_batch_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    """Move tensor values in a batch to the target device."""
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def run_predictions(
    module: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference and return one dense prediction matrix."""
    module.eval()
    preds: list[torch.Tensor] = []
    use_autocast = device.type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        for batch in tqdm(loader, desc="External test inference"):
            batch = move_batch_to_device(batch, device)
            with amp_ctx:
                pred = module(batch)
            preds.append(pred.float().cpu())
    if len(preds) == 0:
        return np.empty((0, 0), dtype=np.float32)
    return torch.cat(preds, dim=0).numpy()


def extract_eval_coords(eval_adata: sc.AnnData) -> Optional[np.ndarray]:
    """Extract spatial coordinates for Moran metrics when available."""
    if "array_row" in eval_adata.obs.columns and "array_col" in eval_adata.obs.columns:
        return eval_adata.obs[["array_row", "array_col"]].values.astype(np.float64)
    if "spatial" in eval_adata.obsm:
        coords = np.asarray(eval_adata.obsm["spatial"], dtype=np.float64)
        if coords.ndim == 2 and coords.shape[1] >= 2:
            return coords[:, :2]
    return None


def denormalize_predictions(
    predictions: np.ndarray,
    protein_preprocessor: ProteinPreprocessor,
) -> np.ndarray:
    """Map model outputs from z-score protein space back to raw protein space."""
    predictions_raw = protein_preprocessor.inverse_transform(predictions)
    return np.clip(predictions_raw, a_min=0.0, a_max=None)


def maybe_compute_metrics(
    test_adata_orig: sc.AnnData,
    predictions: np.ndarray,
    protein_columns: list[str],
    output_dir: Path,
) -> None:
    """Compute per-protein metrics when the external dataset has protein ground truth."""
    gt_common = [protein for protein in protein_columns if protein in test_adata_orig.obs.columns]
    if len(gt_common) == 0:
        LOGGER.info("External test set has no protein ground truth columns. Skipping metrics.")
        return

    pred_df = pd.DataFrame(predictions, columns=protein_columns)[gt_common]
    target_df = pd.DataFrame(test_adata_orig.obs[gt_common].values, columns=gt_common)
    metrics_table = compute_scc_cos_pcc(target_df, pred_df)

    coords = extract_eval_coords(test_adata_orig)
    if coords is not None:
        try:
            moran_table = compute_moran(target_df, pred_df, coords)
            metrics_table = pd.merge(
                metrics_table,
                moran_table[["Protein", "Moran_I", "Moran_I P-value", "Moran_BV", "Moran_BV P-value"]],
                on="Protein",
                how="left",
            )
        except Exception as exc:
            LOGGER.warning("Moran metric computation failed, keeping other metrics: %s", exc)
    else:
        LOGGER.info("External test set is missing spatial coordinates. Skipping Moran metrics.")

    metrics_no_median = metrics_table[metrics_table["Protein"] != "Median"]
    scc_values = metrics_no_median["Spearman Coefficient"].dropna().sort_values(ascending=False)
    top10_scc = scc_values.head(10).mean() if len(scc_values) >= 10 else scc_values.mean()
    top10_row = {column: "" for column in metrics_table.columns}
    top10_row["Protein"] = "Top10_SCC"
    top10_row["Spearman Coefficient"] = top10_scc
    metrics_table = pd.concat([metrics_table, pd.DataFrame([top10_row])], ignore_index=True)

    metrics_dir = ensure_dir(output_dir / "per_protein_metrics")
    metrics_path = metrics_dir / "external_test_metrics.csv"
    metrics_table.to_csv(metrics_path, index=False)

    summary = {
        "evaluated_proteins": len(gt_common),
        "Median SCC": metrics_no_median["Spearman Coefficient"].median(),
        "Median Cosine": metrics_no_median["Cosine"].median(),
        "Median PCC": metrics_no_median["Pearman Coefficient"].median(),
        "Top10 SCC": top10_scc,
    }
    if "Moran_I" in metrics_no_median.columns:
        summary["Median Moran_I"] = metrics_no_median["Moran_I"].median()
        summary["Median Moran_BV"] = metrics_no_median["Moran_BV"].median()

    summary_path = metrics_dir / "external_test_summary_metrics.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    LOGGER.info("Saved external test metrics to %s", metrics_path)
    LOGGER.info("Saved external test metric summary to %s", summary_path)


def main() -> None:
    """Run the external inference entrypoint."""
    args = parse_args()
    setup_logging(bool(args.verbose))

    config = Config(config_path=args.config)
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")

    external_test_h5ad_path = Path(args.external_test_h5ad_path).expanduser().resolve()
    if not external_test_h5ad_path.exists():
        raise FileNotFoundError(f"external_test_h5ad_path does not exist: {external_test_h5ad_path}")

    base_dir = infer_base_dir(checkpoint_path, args.base_dir)
    if args.output_dir:
        output_dir = ensure_dir(Path(args.output_dir).expanduser().resolve())
    else:
        output_dir = ensure_dir((base_dir / "external_test_output").resolve())

    rgb_patch_dir = args.rgb_patch_dir

    batch_size = args.batch_size or get_non_null(config, "datamodule.batch_size")
    num_workers = args.num_workers or get_non_null(config, "datamodule.num_workers")
    scconcept_num_neighbors = (
        args.scconcept_num_neighbors or get_non_null(config, "dataset.scconcept_num_neighbors")
    )
    lstm_num_neighbors = args.lstm_num_neighbors or get_non_null(config, "dataset.lstm_num_neighbors")
    patch_size = args.patch_size or get_non_null(config, "dataset.patch_size")
    spatial_coords = (
        tuple(args.spatial_coords)
        if args.spatial_coords
        else tuple(get_non_null(config, "dataset.spatial_coords"))
    )
    if len(spatial_coords) != 2:
        raise ValueError("spatial_coords must contain exactly two column names")

    if args.model_name is not None:
        config["model_name"] = args.model_name
    if args.cache_dir is not None:
        config["cache_dir"] = args.cache_dir

    concept_model = build_concept_model(config)
    inference_data = build_inference_data(
        config=config,
        concept_model=concept_model,
        base_dir=base_dir,
        external_test_h5ad_path=external_test_h5ad_path,
        rgb_patch_dir=rgb_patch_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        scconcept_num_neighbors=scconcept_num_neighbors,
        lstm_num_neighbors=lstm_num_neighbors,
        patch_size=patch_size,
        spatial_coords=(str(spatial_coords[0]), str(spatial_coords[1])),
    )

    module = build_inference_module(
        config=config,
        concept_model=concept_model,
        inference_data=inference_data,
        checkpoint_path=checkpoint_path,
    )

    device = torch.device(args.device)
    module.to(device)
    predictions = run_predictions(module, inference_data.loader, device)
    if predictions.size == 0:
        raise ValueError("Prediction result is empty. Check the external test set.")
    predictions = denormalize_predictions(
        predictions=predictions,
        protein_preprocessor=inference_data.protein_preprocessor,
    )

    pred_path = output_dir / args.save_predictions_csv
    pred_df = pd.DataFrame(predictions, columns=inference_data.protein_columns)
    pred_df.insert(0, "barcode", inference_data.test_adata_original.obs_names.values)
    pred_df.to_csv(pred_path, index=False)
    LOGGER.info("Saved external test predictions to %s", pred_path)

    if not args.skip_metrics:
        maybe_compute_metrics(
            test_adata_orig=inference_data.test_adata_original,
            predictions=predictions,
            protein_columns=inference_data.protein_columns,
            output_dir=output_dir,
        )
    else:
        LOGGER.info("Skipping metrics because --skip-metrics was set.")
