"""Evaluation utilities for per-protein best checkpoint metrics."""
import logging
import re
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Optional, Dict, List
import contextlib

import lightning as L
from scipy.stats import spearmanr

from utils.benchmark_metrics import compute_scc_cos_pcc, compute_moran
from utils.data_utils import ensure_dir

LOGGER = logging.getLogger(__name__)


def find_latest_metrics_csv(checkpoints_dir: Path) -> Optional[Path]:
    """Locate the most recent CSV logger output."""
    metrics_files = list(checkpoints_dir.rglob("metrics.csv"))
    if not metrics_files:
        return None
    return max(metrics_files, key=lambda path: path.stat().st_mtime)


def extract_step_from_filename(checkpoint_path: Path) -> Optional[int]:
    """Extract a step number from a checkpoint filename.
    
    Supported format: step={step}-val/xxx.ckpt
    
    Args:
        checkpoint_path: Path to the checkpoint file.
        
    Returns:
        Step number, or None if extraction fails.
    """
    parent_dir = checkpoint_path.parent.name
    
    # Extract step={step}-val from the parent directory name.
    match = re.match(r"step=(\d+)-val", parent_dir)
    if match:
        return int(match.group(1))
    
    return None


def load_ema_weights(module: L.LightningModule, checkpoint_path: Path) -> None:
    """Load EMA weights from a checkpoint into the module.
    
    Args:
        module: Lightning module.
        checkpoint_path: Path to the checkpoint file.
        
    Raises:
        ValueError: If the checkpoint contains no EMA weights.
    """
    checkpoint_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    
    # Try best_ema_state_dict first.
    if "best_ema_state_dict" in checkpoint_data and checkpoint_data["best_ema_state_dict"] is not None:
        LOGGER.debug("Loading best_ema_state_dict weights")
        module.load_state_dict(checkpoint_data["best_ema_state_dict"], strict=False)
        return
    
    # Check within state_dict.
    if "state_dict" in checkpoint_data:
        state_dict = checkpoint_data["state_dict"]
        if isinstance(state_dict, dict):
            if "best_ema_state_dict" in state_dict and state_dict["best_ema_state_dict"] is not None:
                LOGGER.debug("Loading best_ema_state_dict weights from state_dict")
                module.load_state_dict(state_dict["best_ema_state_dict"], strict=False)
                return
    
    # Raise an error if EMA weights are absent.
    raise ValueError(
        f"Checkpoint {checkpoint_path} contains no EMA weights "
        "(best_ema_state_dict)"
    )


def _locate_checkpoint_for_exact_step(checkpoints_dir: Path, step: int) -> Optional[Path]:
    """Locate the checkpoint for the exact step without trying step +/- 1."""
    candidate_dir = checkpoints_dir / f"step={step}-val"
    if candidate_dir.is_dir():
        ckpts = sorted(candidate_dir.glob("*.ckpt"))
        if ckpts:
            return ckpts[0]

    candidates = [
        path for path in checkpoints_dir.rglob("*.ckpt")
        if f"step={step}" in path.name
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)[0]


def locate_checkpoint_for_step(checkpoints_dir: Path, step: int) -> Optional[Path]:
    """Find the checkpoint saved for the given step.
    
    If the exact step is absent, try step - 1 or step + 1.
    """
    # Try an exact match first.
    result = _locate_checkpoint_for_exact_step(checkpoints_dir, step)
    if result is not None:
        return result
    
    # Try step - 1.
    result = _locate_checkpoint_for_exact_step(checkpoints_dir, step - 1)
    if result is not None:
        LOGGER.info("step=%d is unavailable; using the checkpoint for step=%d", step, step - 1)
        return result
    
    # Try step + 1.
    result = _locate_checkpoint_for_exact_step(checkpoints_dir, step + 1)
    if result is not None:
        LOGGER.info("step=%d is unavailable; using the checkpoint for step=%d", step, step + 1)
        return result
    
    return None


def run_model_predictions(module: L.LightningModule, dataloader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run a forward pass on the test loader and collect predictions."""
    module.eval()
    # Use bf16 autocast to match the bf16-mixed training precision.
    use_flash_attn = hasattr(module, 'base_model') and getattr(module.base_model, 'flash_attention', False)

    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in dataloader:
            sc_tokens = batch["sc_tokens"].to(device)
            sc_values = batch["sc_values"].to(device)
            sc_mask = batch["sc_mask"].to(device)
            sc_he_features = batch["sc_he_features"].to(device)
            lstm_rna = batch["lstm_rna"].to(device)
            he_features = batch["he_features"].to(device)
            protein_targets = batch["proteins"].to(device)

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_flash_attn else contextlib.nullcontext()
            with ctx:
                batch_preds = module(
                    sc_tokens, sc_values, sc_mask,
                    lstm_rna, sc_he_features, he_features
                )

            preds.append(batch_preds.float().view(batch_preds.size(0), -1).cpu())
            targets.append(protein_targets.view(protein_targets.size(0), -1).cpu())

    if not preds:
        return np.empty((0, 0)), np.empty((0, 0))
    return torch.cat(preds, dim=0).numpy(), torch.cat(targets, dim=0).numpy()


def evaluate_per_protein_best_test_metrics(
    module: L.LightningModule,
    datamodule,
    checkpoints_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> None:
    """Evaluate test metrics for each protein's best EMA checkpoint.
    
    For each protein, find the checkpoint with the best val/spearman_ema_{protein} value,
    use that checkpoint to make predictions on the test set, then combine predictions
    from all proteins and compute metrics.
    """
    metrics_csv = find_latest_metrics_csv(checkpoints_dir)
    if metrics_csv is None:
        LOGGER.warning("metrics.csv not found; skipping per-protein test evaluation")
        return

    metrics_df = pd.read_csv(metrics_csv)
    ema_columns = [col for col in metrics_df.columns if col.startswith("val/spearman_ema_")]
    if not ema_columns:
        LOGGER.warning("No val/spearman_ema_* columns in metrics.csv; cannot identify the best step")
        return

    if getattr(datamodule, "test_dataset", None) is None:
        LOGGER.warning("No test dataset available; skipping per-protein evaluation")
        return

    test_loader = datamodule.test_dataloader()
    compute_metrics = compute_scc_cos_pcc
    
    # Store the best checkpoint step for each protein.
    protein_best_steps = {}
    
    # Step 1: Find the best step for each protein.
    for column in ema_columns:
        column_values = metrics_df[column]
        valid_values = column_values.dropna()
        if valid_values.empty:
            LOGGER.warning("Skipping %s: no valid val/spearman_ema values", column)
            continue

        best_idx = valid_values.idxmax()
        best_row = metrics_df.loc[best_idx]
        step_value = best_row.get("step")
        if pd.isna(step_value):
            LOGGER.warning("Skipping %s: corresponding step is missing", column)
            continue

        step = int(step_value)
        protein = column.replace("val/spearman_ema_", "")
        protein_best_steps[protein] = {
            "step": step,
            "val_spearman_ema": float(best_row[column]) if not pd.isna(best_row[column]) else None,
        }
        LOGGER.info("Best step for protein %s: %s (val/spearman_ema=%.4f)", 
                   protein, step, protein_best_steps[protein]["val_spearman_ema"])

    if not protein_best_steps:
        LOGGER.warning("No best step found for any protein")
        return

    # Step 2: Collect predictions from each selected checkpoint.
    # Store predictions in a dictionary keyed by checkpoint step.
    checkpoint_predictions = {}  # {step: preds_array}
    checkpoint_info = {}  # {step: {proteins: [list], checkpoint_path: str}}
    
    # Group proteins to identify the required checkpoints.
    for protein, info in protein_best_steps.items():
        step = info["step"]
        if step not in checkpoint_predictions:
            checkpoint_path = locate_checkpoint_for_step(checkpoints_dir, step)
            if checkpoint_path is None:
                LOGGER.warning("Skipping %s: checkpoint for step=%s not found", protein, step)
                continue
            
            LOGGER.info("Loading checkpoint %s (step=%s) for inference", checkpoint_path.name, step)
            try:
                load_ema_weights(module, checkpoint_path)
            except ValueError as e:
                LOGGER.error("Failed to load EMA weights: %s", e)
                continue
            module.to(device)

            # Run inference on the test set to predict all proteins.
            preds, _ = run_model_predictions(module, test_loader, device)
            if preds.size == 0:
                LOGGER.warning("Checkpoint for step=%s produced empty test results", step)
                continue
            
            checkpoint_predictions[step] = preds
            checkpoint_info[step] = {
                "checkpoint_path": str(checkpoint_path),
                "proteins": []
            }
        
        checkpoint_info[step]["proteins"].append(protein)
    
    if not checkpoint_predictions:
        LOGGER.warning("No checkpoints were loaded successfully")
        return

    # Step 3: Combine predictions across proteins.
    # For each sample and protein, select the prediction from that protein's best checkpoint.
    num_samples = len(test_loader.dataset)
    num_proteins = len(datamodule.protein_columns)
    
    # Initialize the sample-by-protein prediction matrix with NaN.
    combined_preds = np.full((num_samples, num_proteins), np.nan)
    
    test_dataset = test_loader.dataset
    test_adata_original = getattr(datamodule, "test_adata_original", None)
    if test_adata_original is None:
        test_adata_original = test_dataset.adata_original
    targets = test_adata_original.obs[datamodule.protein_columns].values.astype(np.float32)
    
    # Fill predictions for each protein.
    for protein, info in protein_best_steps.items():
        step = info["step"]        
        # Find the protein's index in protein_columns.
        protein_idx = datamodule.protein_columns.index(protein)
        
        # Fill the protein's predictions from the selected checkpoint.
        preds_for_step = checkpoint_predictions[step]
        combined_preds[:, protein_idx] = preds_for_step[:, protein_idx]
    
    # Step 4: Convert to a DataFrame and compute metrics.
    # Get obs_names for the first column.
    obs_names = test_adata_original.obs_names.values
    preds_df = pd.DataFrame(combined_preds, columns=datamodule.protein_columns)
    # Insert obs_names as the first column.
    preds_df.insert(0, "barcode", obs_names)
    targets_df = pd.DataFrame(targets, columns=datamodule.protein_columns)
    
    # Compute SCC, Cosine, and PCC for all proteins.
    metrics_table = compute_metrics(targets_df, preds_df)
    
    # Compute Moran's I and Moran BV using array_row and array_col as coordinates.
    coords = test_adata_original.obs[["array_row", "array_col"]].values.astype(np.float64)
    try:
        moran_table = compute_moran(targets_df, preds_df[datamodule.protein_columns], coords)
        # Merge Moran results into metrics_table, retaining the Median row.
        metrics_table = pd.merge(
            metrics_table, 
            moran_table[["Protein", "Moran_I", "Moran_I P-value", "Moran_BV", "Moran_BV P-value"]], 
            on="Protein", 
            how="left"
        )
        LOGGER.info("Computed Moran's I and Moran BV metrics")
    except Exception as e:
        LOGGER.warning("Failed to compute Moran metrics: %s", e)
    
    # Compute mean top-10 SCC, excluding the Median row.
    metrics_no_median = metrics_table[metrics_table["Protein"] != "Median"]
    scc_values = metrics_no_median["Spearman Coefficient"].dropna().sort_values(ascending=False)
    top10_scc = scc_values.head(10).mean() if len(scc_values) >= 10 else scc_values.mean()
    LOGGER.info("Mean top-10 SCC: %.4f", top10_scc)
    
    # Step 5: Save results.
    # Record information for each protein.
    records = []
    for protein, info in protein_best_steps.items():
        step = info["step"]
        protein_metrics = metrics_table[metrics_table["Protein"] == protein]
        if protein_metrics.empty:
            LOGGER.warning("benchmark_metrics contains no statistics for %s", protein)
            continue
        
        record = protein_metrics.iloc[0].to_dict()
        record.update({
            "protein": protein,
            "step": step,
            "checkpoint": checkpoint_info[step]["checkpoint_path"],
            "val_spearman_ema": info["val_spearman_ema"],
        })
        records.append(record)
    
    if not records:
        LOGGER.warning("No per-protein test metrics were generated")
        return

    per_protein_df = pd.DataFrame(records)
    ordered_columns = [
        col for col in [
            "protein",
            "step",
            "checkpoint",
            "val_spearman_ema",
            "Spearman Coefficient",
            "SCC P-value",
            "Cosine",
            "Pearman Coefficient",
            "PCC P-value",
            "Moran_I",
            "Moran_I P-value",
            "Moran_BV",
            "Moran_BV P-value",
        ] if col in per_protein_df.columns
    ]

    per_protein_dir = ensure_dir(output_dir / "per_protein_metrics")
    output_file = per_protein_dir / "best_protein_test_metrics.csv"
    per_protein_df.to_csv(output_file, index=False, columns=ordered_columns)
    LOGGER.info("Saved per-protein test metrics to %s", output_file)
    
    # Save summary metrics, including median and top-10 SCC, excluding the Median row.
    summary_metrics = {
        "Median SCC": metrics_no_median["Spearman Coefficient"].median(),
        "Median Cosine": metrics_no_median["Cosine"].median(),
        "Median PCC": metrics_no_median["Pearman Coefficient"].median(),
        "Top10 SCC": top10_scc,
    }
    if "Moran_I" in metrics_no_median.columns:
        summary_metrics["Median Moran_I"] = metrics_no_median["Moran_I"].median()
        summary_metrics["Median Moran_BV"] = metrics_no_median["Moran_BV"].median()
    
    summary_df = pd.DataFrame([summary_metrics])
    summary_file = per_protein_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_file, index=False)
    LOGGER.info("Saved summary metrics to %s", summary_file)
    LOGGER.info("Summary metrics: %s", summary_metrics)
    
    # Also save the combined predictions.
    predictions_file = per_protein_dir / "combined_predictions.csv"
    preds_df.to_csv(predictions_file, index=False)
    LOGGER.info("Saved combined predictions to %s", predictions_file)


def compute_ema_validation_metrics(
    module: L.LightningModule,
    val_loader,
    device: torch.device,
    protein_columns: List[str],
) -> Dict[str, float]:
    """Compute val/spearman_ema for each protein.
    
    Args:
        module: Lightning module with EMA weights loaded.
        val_loader: Validation dataloader.
        device: Computation device.
        protein_columns: List of protein column names.
        
    Returns:
        Dictionary mapping protein names to val/spearman_ema values.
    """
    module.eval()
    # Use bf16 autocast to match the bf16-mixed training precision.
    # Flash attention _encode casts inputs to bfloat16 even when weights are float32.
    # Autocast converts weights during computation to align dtypes.
    use_flash_attn = hasattr(module, 'base_model') and getattr(module.base_model, 'flash_attention', False)

    preds_list = []
    targets_list = []
    
    with torch.no_grad():
        for batch in val_loader:
            sc_tokens = batch["sc_tokens"].to(device)
            sc_values = batch["sc_values"].to(device)
            sc_mask = batch["sc_mask"].to(device)
            sc_he_features = batch["sc_he_features"].to(device)
            lstm_rna = batch["lstm_rna"].to(device)
            he_features = batch["he_features"].to(device)
            protein_targets = batch["proteins"].to(device)

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_flash_attn else contextlib.nullcontext()
            with ctx:
                batch_preds = module(
                    sc_tokens, sc_values, sc_mask,
                    lstm_rna, sc_he_features, he_features
                )

            preds_list.append(batch_preds.float().view(batch_preds.size(0), -1).cpu())
            targets_list.append(protein_targets.view(protein_targets.size(0), -1).cpu())
    
    if not preds_list:
        return {}
    
    preds = torch.cat(preds_list, dim=0).numpy()
    targets = torch.cat(targets_list, dim=0).numpy()
    
    # Compute the Spearman correlation for each protein.
    ema_metrics = {}
    for i, protein_name in enumerate(protein_columns):
        if i >= preds.shape[1]:
            continue
        
        pred_col = preds[:, i]
        target_col = targets[:, i]
        
        # Check for sufficient variance.
        if np.std(target_col) < 1e-8 or np.std(pred_col) < 1e-8:
            ema_metrics[protein_name] = np.nan
            continue
        
        try:
            scc, _ = spearmanr(pred_col, target_col)
            ema_metrics[protein_name] = float(scc) if np.isfinite(scc) else np.nan
        except Exception as e:
            LOGGER.warning("Failed to compute Spearman correlation for %s: %s", protein_name, e)
            ema_metrics[protein_name] = np.nan
    
    return ema_metrics


def update_metrics_csv(
    metrics_csv_path: Path,
    step: int,
    ema_metrics_dict: Dict[str, float],
    tolerance: float = 1e-6,
) -> None:
    """Update metrics.csv by adding or updating val/spearman_ema_* columns.
    
    Update rules:
    1. If the step is absent, log the event without adding a row.
    2. If the step exists:
       - If a val/spearman_ema_* column exists, compare values.
         - If values differ, log the difference without updating.
         - If values match, leave them unchanged.
       - If the val/spearman_ema_* column is absent, add it.
    
    Args:
        metrics_csv_path: Path to metrics.csv.
        step: Step number.
        ema_metrics_dict: Dictionary mapping protein names to val/spearman_ema values.
        tolerance: Tolerance for comparing values.
    """
    if not metrics_csv_path.exists():
        LOGGER.warning("metrics.csv does not exist: %s; cannot update", metrics_csv_path)
        return
    
    metrics_df = pd.read_csv(metrics_csv_path)
    
    # Check whether the step column exists.
    if "step" not in metrics_df.columns:
        LOGGER.warning("No step column in metrics.csv; cannot update")
        return
    
    # Check whether the step exists; otherwise try step - 1 or step + 1.
    step_mask = metrics_df["step"] == step
    actual_step = step
    if not step_mask.any():
        # Try step - 1.
        step_mask = metrics_df["step"] == (step - 1)
        if step_mask.any():
            actual_step = step - 1
            LOGGER.info("step=%d is absent from metrics.csv; using step=%d", step, actual_step)
        else:
            # Try step + 1.
            step_mask = metrics_df["step"] == (step + 1)
            if step_mask.any():
                actual_step = step + 1
                LOGGER.info("step=%d is absent from metrics.csv; using step=%d", step, actual_step)
            else:
                LOGGER.info("Neither step=%d nor step +/- 1 exists in metrics.csv; skipping update", step)
                return
    
    # Update the existing step.
    step_idx = step_mask.idxmax()  # Get the first matching index.
    
    updated = False
    for protein_name, ema_value in ema_metrics_dict.items():
        col_name = f"val/spearman_ema_{protein_name}"
        
        if col_name in metrics_df.columns:
            # Compare values in the existing column.
            existing_value = metrics_df.loc[step_idx, col_name]
            
            if pd.isna(existing_value):
                # Replace an existing NaN value.
                metrics_df.loc[step_idx, col_name] = ema_value
                updated = True
                LOGGER.info("Updating step=%d, %s: NaN -> %.6f", step, col_name, ema_value)
            else:
                # Compare values with floating-point tolerance.
                existing_float = float(existing_value)
                new_float = float(ema_value)
                
                if abs(existing_float - new_float) > tolerance:
                    LOGGER.warning(
                        "Different values for step=%d, %s: existing=%.6f, new=%.6f; skipping update",
                        step, col_name, existing_float, new_float
                    )
                else:
                    LOGGER.debug(
                        "Matching value for step=%d, %s: %.6f; no update needed",
                        step, col_name, existing_float
                    )
        else:
            # Add the missing column and update its value.
            metrics_df[col_name] = pd.NA
            metrics_df.loc[step_idx, col_name] = ema_value
            updated = True
            LOGGER.info("Adding column %s and updating step=%d: %.6f", col_name, step, ema_value)
    
    # Save the file if values were updated.
    if updated:
        metrics_df.to_csv(metrics_csv_path, index=False)
        LOGGER.info("Updated metrics.csv: %s", metrics_csv_path)


def discover_all_checkpoints(checkpoints_dir: Path) -> List[Path]:
    """Find all checkpoint files.
    
    Args:
        checkpoints_dir: Checkpoint directory.
        
    Returns:
        List of checkpoint paths sorted by filename.
    """
    checkpoints = sorted(
        [p for p in checkpoints_dir.rglob("*.ckpt") if p.is_file()],
        key=lambda p: p.name
    )
    return checkpoints


def evaluate_all_checkpoints_ema_validation(
    module: L.LightningModule,
    datamodule,
    checkpoints_dir: Path,
    device: torch.device,
) -> None:
    """Validate EMA weights for all checkpoints and update metrics.csv.
    
    Args:
        module: Lightning module used to load weights; modified in place.
        datamodule: Data module.
        checkpoints_dir: Checkpoint directory.
        device: Computation device.
    """
    # Locate metrics.csv.
    metrics_csv = find_latest_metrics_csv(checkpoints_dir)
    if metrics_csv is None:
        LOGGER.warning("metrics.csv not found; cannot update")
        return
    
    # Check for a validation dataset.
    if datamodule.val_dataset is None:
        LOGGER.warning("No validation dataset available; skipping EMA validation")
        return
    
    # Set up the validation dataloader.
    val_loader = datamodule.val_dataloader()
    
    # Get protein column names.
    protein_columns = datamodule.protein_columns
    
    # Find all checkpoints.
    checkpoints = discover_all_checkpoints(checkpoints_dir)
    if not checkpoints:
        LOGGER.warning("No checkpoint files found")
        return
    
    LOGGER.info("Found %d checkpoint files; starting EMA validation", len(checkpoints))
    
    # Validate each checkpoint.
    processed_count = 0
    failed_count = 0
    
    for checkpoint_path in checkpoints:
        step = extract_step_from_filename(checkpoint_path)
        if step is None:
            LOGGER.warning("Cannot extract step from filename: %s; skipping", checkpoint_path.name)
            failed_count += 1
            continue
        
        LOGGER.info("Processing checkpoint: %s (step=%d)", checkpoint_path.name, step)
        
        try:
            # Load EMA weights.
            load_ema_weights(module, checkpoint_path)
            module.to(device)
            
            # Compute EMA validation metrics.
            ema_metrics = compute_ema_validation_metrics(
                module, val_loader, device, protein_columns
            )
            
            if not ema_metrics:
                LOGGER.warning("Checkpoint for step=%d produced no EMA metrics", step)
                failed_count += 1
                continue
            
            # Update metrics.csv.
            update_metrics_csv(metrics_csv, step, ema_metrics)
            processed_count += 1
            
        except ValueError as e:
            LOGGER.error("Failed to process checkpoint %s: %s", checkpoint_path.name, e)
            failed_count += 1
            continue
        except Exception as e:
            LOGGER.error("Error processing checkpoint %s: %s", checkpoint_path.name, e, exc_info=True)
            failed_count += 1
            continue
    
    LOGGER.info("EMA validation complete: %d checkpoints succeeded, %d failed", processed_count, failed_count)

