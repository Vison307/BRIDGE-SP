"""Top-level training runner for the RGB-ResNet pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import lightning as L
import pandas as pd
import torch

from experiments.rgb_resnet.builder import (
    build_callbacks,
    build_concept_model,
    build_datamodule,
    build_output_dir_and_loggers,
    build_trainer,
    build_training_module,
    setup_logging,
)
from experiments.rgb_resnet.experiment_config import get_non_null
from utils.config import Config
from utils.evaluation_utils import load_ema_weights

LOGGER = logging.getLogger(__name__)


def _save_test_predictions_csv(output_dir: Path, module, datamodule) -> None:
    """Persist per-barcode test predictions to CSV."""
    pred_chunks = list(getattr(module, "test_preds", []))
    if len(pred_chunks) == 0:
        raise RuntimeError("Test predictions were not collected during trainer.test().")
    preds_tensor = torch.cat(pred_chunks, dim=0)

    barcodes = list(getattr(module, "test_barcodes", []))
    if len(barcodes) == 0:
        test_adata_original = getattr(datamodule, "test_adata_original", None)
        if test_adata_original is None:
            raise RuntimeError("Test barcodes are unavailable and datamodule.test_adata_original is not set.")
        barcodes = [str(barcode) for barcode in test_adata_original.obs_names]

    preds_np = preds_tensor.float().cpu().numpy()
    if len(barcodes) != preds_np.shape[0]:
        raise ValueError(
            f"Barcode count ({len(barcodes)}) does not match prediction count ({preds_np.shape[0]})."
        )

    pred_df = pd.DataFrame(preds_np, columns=module.protein_columns)
    pred_df.insert(0, "barcode", barcodes)
    output_path = output_dir / "test_predictions.csv"
    pred_df.to_csv(output_path, index=False)
    LOGGER.info("Saved test predictions to %s", output_path)


def _load_best_ema_weights_for_test(trainer: L.Trainer, module: object) -> None:
    """Load the best checkpoint's EMA weights into the in-memory module before testing."""
    checkpoint_callback = trainer.checkpoint_callback
    if checkpoint_callback is None:
        raise RuntimeError("ModelCheckpoint callback is required to load EMA weights for testing.")
    best_model_path = checkpoint_callback.best_model_path
    if best_model_path == "":
        raise RuntimeError("Best checkpoint path is empty; cannot load EMA weights for testing.")
    load_ema_weights(module, Path(best_model_path))
    LOGGER.info("Loaded best EMA weights from %s", best_model_path)


def run_training_pipeline(config: Config) -> None:
    """Run the full RGB-ResNet training and save local test results."""
    setup_logging(get_non_null(config, "verbose"))
    seed = get_non_null(config, "datamodule.split_random_seed")
    L.seed_everything(seed)

    output_dir, checkpoints_dir, loggers, wandb_logger = build_output_dir_and_loggers(config)
    concept_model = build_concept_model(config)
    datamodule = build_datamodule(config, concept_model, output_dir)
    datamodule.setup("fit")

    module = build_training_module(config, concept_model, datamodule)
    callbacks = build_callbacks(config, checkpoints_dir)
    trainer = build_trainer(config, callbacks, loggers)

    try:
        trainer.fit(
            module,
            train_dataloaders=datamodule.train_dataloader(),
            val_dataloaders=datamodule.val_dataloader(),
        )

        if len(datamodule.test_h5ad_paths) > 0:
            datamodule.setup("test")
        if datamodule.test_dataset is not None:
            LOGGER.info("Running final evaluation on test set...")
            if get_non_null(config, "callbacks.EMA.enabled"):
                _load_best_ema_weights_for_test(trainer, module)
                trainer.test(module, dataloaders=datamodule.test_dataloader(), ckpt_path=None)
            else:
                trainer.test(module, dataloaders=datamodule.test_dataloader(), ckpt_path="best")
            _save_test_predictions_csv(output_dir, module, datamodule)
            LOGGER.info("Test evaluation completed!")
    finally:
        if wandb_logger is not None:
            wandb_logger.experiment.finish()

    LOGGER.info("Adaptive neighborhood RGB ResNet training completed!")
