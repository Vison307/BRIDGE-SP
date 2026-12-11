"""Argument parsing and config normalization for RGB-ResNet training."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from utils.config import Config


def _merge_mapping(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge override values into a base mapping."""
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = _merge_mapping(existing, value)
        else:
            merged[key] = value
    return merged


def _load_yaml_mapping(path: str | None) -> dict[str, Any]:
    """Load a YAML file into a plain dict."""
    if path is None:
        return {}
    file_config = Config(config_path=path).to_dict()
    if not isinstance(file_config, dict):
        raise ValueError(f"YAML config at {path} must parse to a mapping")
    return file_config


def _build_merged_config(base_config_path: str | None, ablation_config_path: str | None) -> Config:
    """Build the merged config from a base YAML and an optional ablation override YAML."""
    if base_config_path is None:
        raise ValueError("--config is required")

    base_config = _load_yaml_mapping(base_config_path)
    ablation_config = _load_yaml_mapping(ablation_config_path)
    merged_config = _merge_mapping(base_config, ablation_config)
    config = Config(config_dict=merged_config)
    config["config_path"] = str(Path(base_config_path))
    if ablation_config_path is not None:
        config["ablation_config_path"] = str(Path(ablation_config_path))
    return config


def _parse_cli_scalar(raw_value: str) -> Any:
    """Parse a single CLI token into a typed Python value."""
    try:
        parsed_value = yaml.safe_load(raw_value)
    except yaml.YAMLError:
        return raw_value
    return raw_value if parsed_value is None and raw_value.lower() != "null" else parsed_value


def _parse_cli_value(raw_values: list[str]) -> Any:
    """Convert one CLI override payload into a scalar, list, or implicit bool."""
    if len(raw_values) == 0:
        return True
    parsed_values = [_parse_cli_scalar(raw_value) for raw_value in raw_values]
    if len(parsed_values) == 1:
        return parsed_values[0]
    return parsed_values


def _normalize_override_key(raw_key: str) -> str:
    """Validate and normalize a CLI override key."""
    normalized_key = raw_key.strip()
    if normalized_key == "":
        raise ValueError("CLI override key cannot be empty")
    if normalized_key.startswith(".") or normalized_key.endswith(".") or ".." in normalized_key:
        raise ValueError(f"Invalid CLI override key: {raw_key}")
    return normalized_key


def _parse_cli_overrides(unknown_args: list[str]) -> dict[str, Any]:
    """Parse unknown CLI args into dot-path config overrides."""
    overrides: dict[str, Any] = {}
    index = 0
    while index < len(unknown_args):
        token = unknown_args[index]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected CLI token without option name: {token}")

        option = token[2:]
        if option == "":
            raise ValueError("Encountered an empty CLI option name")

        if "=" in option:
            raw_key, raw_value = option.split("=", 1)
            key = _normalize_override_key(raw_key)
            overrides[key] = _parse_cli_value([raw_value])
            index += 1
            continue

        key = _normalize_override_key(option)
        index += 1
        raw_values: list[str] = []
        while index < len(unknown_args) and not unknown_args[index].startswith("--"):
            raw_values.append(unknown_args[index])
            index += 1
        overrides[key] = _parse_cli_value(raw_values)

    return overrides


def get_non_null(config: Config, key: str) -> Any:
    """Require a config key to exist and be non-null."""
    if key not in config:
        raise ValueError(f"Missing required config key: {key}")
    value = config[key]
    if value is None:
        raise ValueError(f"Config key cannot be null: {key}")
    return value


def get_allow_null(config: Config, key: str) -> Any:
    """Require a config key to be explicitly declared, allowing null values."""
    if key not in config:
        raise ValueError(f"Missing declared config key: {key}")
    return config[key]


def _validate_optional_scconcept_config(config: Config) -> None:
    """Validate the optional scConcept pretrained-model control."""
    if "model.scconcept.pretrained" in config:
        scconcept_pretrained = get_allow_null(config, "model.scconcept.pretrained")
        if not isinstance(scconcept_pretrained, bool):
            raise ValueError("model.scconcept.pretrained must be a bool")


def parse_training_args() -> argparse.Namespace:
    """Parse command-line arguments for the RGB-ResNet training pipeline."""
    parser = argparse.ArgumentParser(description="Adaptive STP Triple Branch Training (RGB ResNet)")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument(
        "--ablation-config",
        type=str,
        default=None,
        help="Path to ablation override YAML, e.g. configs/ablations/rgb_resnet/no_he.yaml",
    )
    known_args, unknown_args = parser.parse_known_args()
    cli_overrides = _parse_cli_overrides(unknown_args)
    setattr(known_args, "cli_overrides", cli_overrides)
    return known_args


def build_final_training_config(args: argparse.Namespace) -> Config:
    """Build the final config after YAML loading, ablation overrides, and CLI overrides."""
    config = _build_merged_config(args.config, args.ablation_config)
    cli_overrides = getattr(args, "cli_overrides", {})
    if not isinstance(cli_overrides, dict):
        raise ValueError("args.cli_overrides must be a dict[str, Any]")
    for key, value in cli_overrides.items():
        config[key] = value

    validate_training_config(config)
    return config


def validate_training_config(config: Config) -> None:
    """Validate the final normalized config before object construction."""
    get_non_null(config, "train_h5ad_path")
    get_allow_null(config, "val_h5ad_path")
    get_allow_null(config, "test_h5ad_path")
    get_allow_null(config, "rgb_patch_dir")
    get_allow_null(config, "val_rgb_patch_dir")
    get_allow_null(config, "test_rgb_patch_dir")
    get_allow_null(config, "output_dir")
    get_allow_null(config, "protein_list")
    get_non_null(config, "model_name")
    get_non_null(config, "cache_dir")
    get_non_null(config, "verbose")

    get_non_null(config, "model.num_hvg")
    get_non_null(config, "model.lr")
    get_non_null(config, "model.weight_decay")
    get_non_null(config, "model.max_steps")
    get_non_null(config, "model.base_lr_scale")
    _validate_optional_scconcept_config(config)
    aggregation_method = get_non_null(config, "model.aggregation_method")
    get_non_null(config, "model.lstm.num_layers")
    get_non_null(config, "model.lstm.dropout")
    get_non_null(config, "model.lstm.type")
    if "model.lstm.multi_scale_prefixes" in config:
        get_non_null(config, "model.lstm.multi_scale_prefixes")
    get_allow_null(config, "model.he_feature_dim")
    attention_bias_mode = get_non_null(config, "model.sc_attention_bias.mode")
    get_non_null(config, "model.sc_attention_bias.eps")
    get_allow_null(config, "model.he_encoder.backbone")
    get_allow_null(config, "model.he_encoder.pretrained")
    get_non_null(config, "model.per_protein_head.hidden_dim")
    get_non_null(config, "model.per_protein_head.dropout")
    alignment_enabled = get_non_null(config, "model.loss.alignment.use")
    alignment_weight = get_non_null(config, "model.loss.alignment.weight")
    get_non_null(config, "model.loss.alignment.type")
    get_non_null(config, "model.loss.alignment.temperature")
    get_non_null(config, "model.loss.alignment.proj_dim")

    get_non_null(config, "dataset.max_tokens")
    sc_neighbors = get_non_null(config, "dataset.scconcept_num_neighbors")
    lstm_neighbors = get_non_null(config, "dataset.lstm_num_neighbors")
    get_non_null(config, "dataset.spatial_coords")
    get_non_null(config, "dataset.patch_size")
    get_non_null(config, "dataset.patch_extensions")

    get_non_null(config, "datamodule.batch_size")
    get_non_null(config, "datamodule.num_workers")
    get_non_null(config, "datamodule.val_ratio")
    get_non_null(config, "datamodule.split_random_seed")

    ema_enabled = get_non_null(config, "callbacks.EMA.enabled")
    ema_decay = get_non_null(config, "callbacks.EMA.decay")
    get_non_null(config, "callbacks.ModelCheckpoint.enabled")
    get_non_null(config, "callbacks.ModelCheckpoint.monitor")
    get_non_null(config, "callbacks.ModelCheckpoint.mode")
    save_top_k = get_non_null(config, "callbacks.ModelCheckpoint.save_top_k")
    early_stopping_enabled = (
        "callbacks.EarlyStopping.enabled" in config
        and get_allow_null(config, "callbacks.EarlyStopping.enabled") is True
    )
    early_stopping_min_delta: int | float | None = None
    early_stopping_patience: int | None = None
    early_stopping_mode: str | None = None
    if early_stopping_enabled:
        get_non_null(config, "callbacks.EarlyStopping.monitor")
        early_stopping_mode = get_non_null(config, "callbacks.EarlyStopping.mode")
        early_stopping_min_delta = get_non_null(config, "callbacks.EarlyStopping.min_delta")
        early_stopping_patience = get_non_null(config, "callbacks.EarlyStopping.patience")

    get_non_null(config, "training.devices")
    get_non_null(config, "training.precision")
    get_non_null(config, "training.val_check_interval")
    get_non_null(config, "training.accumulate_grad_batches")
    get_non_null(config, "training.log_every_n_steps")

    get_non_null(config, "wandb.enabled")
    get_non_null(config, "wandb.project")
    get_allow_null(config, "wandb.run_name")
    get_non_null(config, "wandb.tags")

    if sc_neighbors < 0:
        raise ValueError("dataset.scconcept_num_neighbors must be >= 0")
    if lstm_neighbors < 0:
        raise ValueError("dataset.lstm_num_neighbors must be >= 0")
    if aggregation_method != "attention" and attention_bias_mode not in {
        "sim_minus_dist",
        "none",
    }:
        raise ValueError(
            "model.sc_attention_bias.mode only applies when model.aggregation_method is 'attention'"
        )
    if aggregation_method == "attention" and attention_bias_mode not in {
        "sim_minus_dist",
        "dist_only",
        "none",
    }:
        raise ValueError(
            "model.sc_attention_bias.mode must be one of: sim_minus_dist, dist_only, none"
        )
    if alignment_enabled and alignment_weight <= 0:
        raise ValueError("model.loss.alignment.weight must be > 0 when alignment loss is enabled")
    if ema_enabled and not 0.0 < ema_decay < 1.0:
        raise ValueError("callbacks.EMA.decay must be between 0 and 1 when EMA is enabled")
    if not isinstance(save_top_k, int):
        raise ValueError("callbacks.ModelCheckpoint.save_top_k must be an integer")
    if save_top_k < -1:
        raise ValueError("callbacks.ModelCheckpoint.save_top_k must be >= -1")
    if early_stopping_enabled:
        if not isinstance(early_stopping_patience, int):
            raise ValueError("callbacks.EarlyStopping.patience must be an integer")
        if early_stopping_patience < 0:
            raise ValueError("callbacks.EarlyStopping.patience must be >= 0")
        if not isinstance(early_stopping_min_delta, (int, float)):
            raise ValueError("callbacks.EarlyStopping.min_delta must be numeric")
        if early_stopping_mode not in {"min", "max"}:
            raise ValueError("callbacks.EarlyStopping.mode must be either 'min' or 'max'")
