#!/usr/bin/env python3
"""External inference entrypoint that saves fused model features and predictions."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.rgb_resnet import inference_runner as base_runner
from experiments.rgb_resnet.builder import build_concept_model, setup_logging
from experiments.rgb_resnet.experiment_config import get_non_null
from experiments.rgb_resnet.inference_builder import (
    build_inference_data,
    build_inference_module,
)
from utils.config import Config
from utils.data_utils import ensure_dir


def _extract_fused_from_batch(
    module: Any,
    batch: dict[str, Any],
) -> torch.Tensor:
    """Run the model up to the fused representation before the protein head."""
    cell_embs = module._encode_sc_branch(batch)
    sc_branch_features = module._aggregate_sc_branch(
        cell_embs,
        batch["sc_mask"],
        sc_spatial_coords=batch.get("sc_spatial_coords"),
    )
    lstm_branch_features = module._encode_lstm_branch(batch)
    he_branch_features = module._encode_he_branch(batch)
    return module._fuse_branch_features(
        sc_branch_features,
        lstm_branch_features,
        he_branch_features,
    )


def run_fused_feature_extraction(
    module: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return fused features plus protein predictions."""
    module.eval()
    features: list[torch.Tensor] = []
    preds: list[torch.Tensor] = []
    use_autocast = device.type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc="External test fused feature extraction"):
            moved_batch = base_runner.move_batch_to_device(batch, device)
            with amp_ctx:
                fused = _extract_fused_from_batch(module, moved_batch)
                pred = module._predict_proteins(fused)
            features.append(fused.float().cpu())
            preds.append(pred.float().cpu())

    return torch.cat(features, dim=0).numpy(), torch.cat(preds, dim=0).numpy()


def main() -> None:
    """Extract fused features from an external dataset with a trained checkpoint."""
    args = base_runner.parse_args()
    setup_logging(bool(args.verbose))

    config = Config(config_path=args.config)
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    external_test_h5ad_path = Path(args.external_test_h5ad_path).expanduser().resolve()
    base_dir = base_runner.infer_base_dir(checkpoint_path, args.base_dir)
    output_dir = (
        ensure_dir(Path(args.output_dir).expanduser().resolve())
        if args.output_dir
        else ensure_dir((base_dir / "external_test_output").resolve())
    )

    if args.model_name is not None:
        config["model_name"] = args.model_name
    if args.cache_dir is not None:
        config["cache_dir"] = args.cache_dir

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

    concept_model = build_concept_model(config)
    inference_data = build_inference_data(
        config=config,
        concept_model=concept_model,
        base_dir=base_dir,
        external_test_h5ad_path=external_test_h5ad_path,
        rgb_patch_dir=args.rgb_patch_dir,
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
    fused_features, predictions = run_fused_feature_extraction(module, inference_data.loader, device)

    feature_columns = [f"feature_{index}" for index in range(fused_features.shape[1])]
    feature_df = pd.DataFrame(fused_features, columns=feature_columns)
    feature_df.insert(0, "obs_name", inference_data.test_adata_original.obs_names.values)
    feature_path = output_dir / args.save_predictions_csv
    feature_df.to_csv(feature_path, index=False)
    base_runner.LOGGER.info("Saved external test fused features to %s", feature_path)

    predictions = base_runner.denormalize_predictions(
        predictions=predictions,
        protein_preprocessor=inference_data.protein_preprocessor,
    )
    pred_path = output_dir / "external_test_predictions.csv"
    pred_df = pd.DataFrame(predictions, columns=inference_data.protein_columns)
    pred_df.insert(0, "barcode", inference_data.test_adata_original.obs_names.values)
    pred_df.to_csv(pred_path, index=False)
    base_runner.LOGGER.info("Saved external test predictions to %s", pred_path)


if __name__ == "__main__":
    main()
