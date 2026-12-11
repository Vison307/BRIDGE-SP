"""Object builders for the RGB-ResNet training pipeline."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from callbacks import EMACallback
from concept.scConcept import scConcept
from datasets.registry import get_dataset_class
from datasets.stp_triple_branch_datamodule_rgb_patch_multi import STPTripleBranchDataModuleRGBPatchMulti
from experiments.rgb_resnet.experiment_config import (
    get_allow_null,
    get_non_null,
)
from models.registry import get_model_class
from utils.config import Config
from utils.data_utils import ensure_dir
from utils.factory import ComponentFactory
from utils.model_utils import patch_scConcept_encode

LOGGER = logging.getLogger(__name__)


class OptimizerStepProgressBar(TQDMProgressBar):
    """Display optimizer steps instead of batch iterations."""

    def on_train_epoch_start(self, trainer, pl_module):
        super().on_train_epoch_start(trainer, pl_module)
        if self.train_progress_bar is not None and trainer.max_steps > 0:
            self.train_progress_bar.total = trainer.max_steps
            self.train_progress_bar.n = trainer.global_step
            self.train_progress_bar.refresh()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.train_progress_bar is not None:
            self.train_progress_bar.n = trainer.global_step
            self.train_progress_bar.set_postfix(self.get_metrics(trainer, pl_module))
            self.train_progress_bar.refresh()


def setup_logging(verbose: bool) -> None:
    """Configure logging level for the training pipeline."""
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


def _filter_kwargs_for_callable(component_name: str, callable_obj, candidate_kwargs: dict) -> dict:
    """Filter kwargs against a callable signature and warn on unexpected non-null entries."""
    accepted_parameters = inspect.signature(callable_obj).parameters
    filtered_kwargs = {
        key: value for key, value in candidate_kwargs.items()
        if key in accepted_parameters
    }
    unexpected_non_null = {
        key: value for key, value in candidate_kwargs.items()
        if key not in accepted_parameters and value is not None
    }
    if unexpected_non_null:
        unexpected_keys = ", ".join(sorted(unexpected_non_null))
        LOGGER.warning(
            "%s ignored unsupported configuration keys: %s",
            component_name,
            unexpected_keys,
        )
    return filtered_kwargs


def build_output_dir_and_loggers(config: Config) -> tuple[Path, Path, list, WandbLogger | None]:
    """Create the output directory structure and logger objects."""
    wandb_logger = None
    wandb_enabled = get_non_null(config, "wandb.enabled")
    if wandb_enabled:
        wandb_logger = WandbLogger(
            project=get_non_null(config, "wandb.project"),
            name=get_allow_null(config, "wandb.run_name"),
            tags=get_non_null(config, "wandb.tags"),
            log_model=False,
        )
        if hasattr(wandb_logger, "experiment") and wandb_logger.experiment:
            output_dir = (Path("lightning_logs") / wandb_logger.experiment.id).resolve()
        else:
            output_dir = Path("lightning_logs").resolve()
        ensure_dir(output_dir)
    else:
        output_dir = ensure_dir(Path(get_non_null(config, "output_dir")).expanduser().resolve())

    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    loggers = [CSVLogger(save_dir=checkpoints_dir)]
    if wandb_logger is not None:
        loggers.append(wandb_logger)
    return output_dir, checkpoints_dir, loggers, wandb_logger


def build_concept_model(config: Config) -> scConcept:
    """Load scConcept and patch it for HE token insertion."""
    concept = scConcept(cache_dir=get_non_null(config, "cache_dir"))
    scconcept_pretrained = True
    if "model.scconcept.pretrained" in config:
        scconcept_pretrained = get_allow_null(config, "model.scconcept.pretrained")
        if not isinstance(scconcept_pretrained, bool):
            raise ValueError("model.scconcept.pretrained must be a bool")
    concept.load_config_and_model(
        model_name=get_non_null(config, "model_name"),
        pretrained=scconcept_pretrained,
    )
    concept.model = patch_scConcept_encode(concept.model)
    concept.model.requires_grad_(True)
    return concept


def build_datamodule(config: Config, concept_model: scConcept, output_dir: Path) -> STPTripleBranchDataModuleRGBPatchMulti:
    """Build the LightningDataModule from the normalized config."""
    datamodule_name = get_non_null(config, "datamodule.name")
    datamodule_kwargs = {
        "train_h5ad_path": get_non_null(config, "train_h5ad_path"),
        "rgb_patch_dir": get_allow_null(config, "rgb_patch_dir"),
        "val_rgb_patch_dir": get_allow_null(config, "val_rgb_patch_dir"),
        "test_rgb_patch_dir": get_allow_null(config, "test_rgb_patch_dir"),
        "val_h5ad_path": get_allow_null(config, "val_h5ad_path"),
        "test_h5ad_path": get_allow_null(config, "test_h5ad_path"),
        "protein_list": get_allow_null(config, "protein_list"),
        "scconcept": concept_model,
        "max_tokens": get_non_null(config, "dataset.max_tokens"),
        "scconcept_num_neighbors": get_non_null(config, "dataset.scconcept_num_neighbors"),
        "lstm_num_neighbors": get_non_null(config, "dataset.lstm_num_neighbors"),
        "spatial_coords": tuple(get_non_null(config, "dataset.spatial_coords")),
        "patch_size": get_non_null(config, "dataset.patch_size"),
        "patch_extensions": tuple(get_non_null(config, "dataset.patch_extensions")),
        "batch_size": get_non_null(config, "datamodule.batch_size"),
        "num_workers": get_non_null(config, "datamodule.num_workers"),
        "val_ratio": get_non_null(config, "datamodule.val_ratio"),
        "split_random_seed": get_non_null(config, "datamodule.split_random_seed"),
        "n_hvg": get_non_null(config, "model.num_hvg"),
        "output_dir": str(output_dir),
    }
    # Pass the optional observation-label split mode to the image-free datamodule.
    if "datamodule.use_obs_split" in config:
        datamodule_kwargs["use_obs_split"] = get_allow_null(config, "datamodule.use_obs_split")
    if "datamodule.train_sample_ratio" in config:
        datamodule_kwargs["train_sample_ratio"] = get_allow_null(config, "datamodule.train_sample_ratio")
    datamodule_class = get_dataset_class(datamodule_name)
    filtered_datamodule_kwargs = _filter_kwargs_for_callable(
        f"datamodule `{datamodule_name}`",
        datamodule_class.__init__,
        datamodule_kwargs,
    )
    return ComponentFactory.create_datamodule(name=datamodule_name, **filtered_datamodule_kwargs)


def build_training_module(
    config: Config,
    concept_model: scConcept,
    datamodule: STPTripleBranchDataModuleRGBPatchMulti,
) -> object:
    """Build the LightningModule from the normalized config."""
    base_model = concept_model.model
    base_model.mask_padding = True
    base_model.train()
    model_name = get_non_null(config, "model.name")
    model_kwargs = {
        "base_model": base_model,
        "protein_dim": len(datamodule.protein_columns),
        "protein_columns": datamodule.protein_columns,
        "num_hvg": datamodule.num_hvg,
        "lr": get_non_null(config, "model.lr"),
        "weight_decay": get_non_null(config, "model.weight_decay"),
        "max_steps": get_non_null(config, "model.max_steps"),
        "base_lr_scale": get_non_null(config, "model.base_lr_scale"),
        "aggregation_method": get_non_null(config, "model.aggregation_method"),
        "lstm_num_layers": get_non_null(config, "model.lstm.num_layers"),
        "lstm_dropout": get_non_null(config, "model.lstm.dropout"),
        "lstm_type": get_non_null(config, "model.lstm.type"),
        "he_feature_dim": get_allow_null(config, "model.he_feature_dim"),
        "use_triple_alignment": get_non_null(config, "model.loss.alignment.use"),
        "alignment_loss_type": get_non_null(config, "model.loss.alignment.type"),
        "alignment_loss_weight": get_non_null(config, "model.loss.alignment.weight"),
        "alignment_temperature": get_non_null(config, "model.loss.alignment.temperature"),
        "alignment_proj_dim": get_non_null(config, "model.loss.alignment.proj_dim"),
        "sc_attention_bias_mode": get_non_null(config, "model.sc_attention_bias.mode"),
        "sc_attention_bias_eps": get_non_null(config, "model.sc_attention_bias.eps"),
        "he_encoder_backbone": get_allow_null(config, "model.he_encoder.backbone"),
        "he_encoder_pretrained": get_allow_null(config, "model.he_encoder.pretrained"),
        "per_protein_hidden_dim": get_non_null(config, "model.per_protein_head.hidden_dim"),
        "per_protein_dropout": get_non_null(config, "model.per_protein_head.dropout"),
        "drop_lstm_prob": (
            get_allow_null(config, "model.modality_dropout.drop_lstm_prob")
            if "model.modality_dropout.drop_lstm_prob" in config
            else None
        ),
        "drop_he_prob": (
            get_allow_null(config, "model.modality_dropout.drop_he_prob")
            if "model.modality_dropout.drop_he_prob" in config
            else None
        ),
        "drop_lstm_he_prob": (
            get_allow_null(config, "model.modality_dropout.drop_lstm_he_prob")
            if "model.modality_dropout.drop_lstm_he_prob" in config
            else None
        ),
    }
    if "model.lstm.multi_scale_prefixes" in config:
        model_kwargs["lstm_multi_scale_prefixes"] = tuple(
            get_non_null(config, "model.lstm.multi_scale_prefixes")
        )
    model_class = get_model_class(model_name)
    filtered_model_kwargs = _filter_kwargs_for_callable(
        f"model `{model_name}`",
        model_class.__init__,
        model_kwargs,
    )
    return ComponentFactory.create_model(name=model_name, **filtered_model_kwargs)


def build_callbacks(config: Config, checkpoints_dir: Path) -> list:
    """Build callbacks for training."""
    callbacks = []
    if get_non_null(config, "callbacks.EMA.enabled"):
        callbacks.append(
            EMACallback(
                decay=get_non_null(config, "callbacks.EMA.decay"),
            )
        )
    if get_non_null(config, "callbacks.ModelCheckpoint.enabled"):
        monitor = get_non_null(config, "callbacks.ModelCheckpoint.monitor")
        callbacks.append(
            ModelCheckpoint(
                dirpath=checkpoints_dir,
                save_top_k=get_non_null(config, "callbacks.ModelCheckpoint.save_top_k"),
                save_last=True,
                monitor=monitor,
                mode=get_non_null(config, "callbacks.ModelCheckpoint.mode"),
                filename="{step}-{" + monitor + ":.4f}",
            )
        )
    early_stopping_enabled = (
        "callbacks.EarlyStopping.enabled" in config
        and get_allow_null(config, "callbacks.EarlyStopping.enabled") is True
    )
    if early_stopping_enabled:
        callbacks.append(
            EarlyStopping(
                monitor=get_non_null(config, "callbacks.EarlyStopping.monitor"),
                mode=get_non_null(config, "callbacks.EarlyStopping.mode"),
                min_delta=get_non_null(config, "callbacks.EarlyStopping.min_delta"),
                patience=get_non_null(config, "callbacks.EarlyStopping.patience"),
            )
        )

    callbacks.append(LearningRateMonitor(logging_interval="step"))
    callbacks.append(OptimizerStepProgressBar())
    return callbacks


def build_trainer(config: Config, callbacks: list, loggers: list) -> L.Trainer:
    """Build the Lightning trainer."""
    # Only when train subsampling shrinks an epoch below val_check_interval do we
    # switch to global-step validation; otherwise keep the original per-epoch default.
    train_sample_ratio = (
        get_allow_null(config, "datamodule.train_sample_ratio")
        if "datamodule.train_sample_ratio" in config
        else None
    )
    check_val_every_n_epoch = (
        None if train_sample_ratio is not None and train_sample_ratio != 1.0 else 1
    )
    return L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=get_non_null(config, "training.devices"),
        max_steps=get_non_null(config, "model.max_steps"),
        precision=get_non_null(config, "training.precision"),
        log_every_n_steps=get_non_null(config, "training.log_every_n_steps"),
        val_check_interval=get_non_null(config, "training.val_check_interval"),
        check_val_every_n_epoch=check_val_every_n_epoch,
        accumulate_grad_batches=get_non_null(config, "training.accumulate_grad_batches"),
        callbacks=callbacks,
        logger=loggers,
        deterministic=True,
    )
