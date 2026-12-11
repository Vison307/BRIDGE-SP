"""Builders for external RGB-ResNet inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import scanpy as sc
from torch.utils.data import DataLoader

from concept.scConcept import scConcept
from datasets.inference_stp_triple_branch_dataset_no_rgb import (
    InferenceSTPTripleBranchDatasetNoRGB,
)
from datasets.inference_stp_triple_branch_dataset_rgb_patch import (
    InferenceSTPTripleBranchDatasetRGBPatch,
)
from experiments.rgb_resnet.builder import _filter_kwargs_for_callable
from experiments.rgb_resnet.experiment_config import get_allow_null, get_non_null
from models.registry import get_model_class
from utils.config import Config
from utils.data_utils import (
    load_from_combined_h5ad,
    preprocess_rna_data,
)
from utils.evaluation_utils import load_ema_weights

if TYPE_CHECKING:
    from preprocess.protein_preprocessor import ProteinPreprocessor

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceDataBundle:
    """Minimal inference data bundle with train-consistent preprocessing assets."""

    protein_columns: list[str]
    num_hvg: int
    protein_preprocessor: "ProteinPreprocessor"
    test_adata_original: sc.AnnData
    loader: DataLoader


def _load_training_assets(
    base_dir: Path,
    train_h5ad_path: str | None,
    protein_list: list[str] | None,
    n_hvg: int,
) -> tuple[list[str], int, "ProteinPreprocessor", sc.AnnData, sc.AnnData | None]:
    gene_names_path = base_dir / "gene_names.txt"
    num_hvg_path = base_dir / "num_hvg.txt"
    pp_path = base_dir / "protein_preprocessor.pkl"
    train_orig_path = base_dir / "train_adata_orig.h5ad"
    train_proc_path = base_dir / "train_adata_proc.h5ad"

    if (
        gene_names_path.exists()
        and num_hvg_path.exists()
        and pp_path.exists()
        and train_orig_path.exists()
    ):
        from preprocess.protein_preprocessor import ProteinPreprocessor

        gene_names = [
            line.strip()
            for line in gene_names_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        num_hvg = int(num_hvg_path.read_text(encoding="utf-8").strip())
        protein_preprocessor = ProteinPreprocessor.load(pp_path)
        train_adata_orig = sc.read_h5ad(train_orig_path)
        train_adata_proc = sc.read_h5ad(train_proc_path) if train_proc_path.exists() else None
        LOGGER.info("Loaded training assets from %s", base_dir)
        return gene_names, num_hvg, protein_preprocessor, train_adata_orig, train_adata_proc

    if train_h5ad_path is None:
        raise FileNotFoundError(
            "Training assets are incomplete under base_dir and train_h5ad_path is missing, "
            "so external inference cannot rebuild preprocessing state."
        )

    LOGGER.warning("base_dir is missing complete training assets. Rebuilding from train_h5ad_path.")
    (
        train_adata_orig,
        train_adata_proc,
        _,
        gene_names,
        protein_preprocessor,
    ) = load_from_combined_h5ad(
        Path(train_h5ad_path),
        protein_list=protein_list,
        n_hvg=n_hvg,
        protein_preprocessor=None,
    )
    return gene_names, len(gene_names), protein_preprocessor, train_adata_orig, train_adata_proc


def _prepare_inference_adata(
    adata_original: sc.AnnData,
    gene_names: list[str],
) -> tuple[sc.AnnData, sc.AnnData]:
    aligned_original = adata_original.copy()
    aligned_processed, _ = preprocess_rna_data(
        aligned_original,
        n_hvg=None,
        selected_gene_names=gene_names,
    )
    return aligned_original, aligned_processed


def _build_rgb_patch_multi_inference_data(
    config: Config,
    concept_model: scConcept,
    base_dir: Path,
    external_test_h5ad_path: Path,
    rgb_patch_dir: str,
    batch_size: int,
    num_workers: int,
    scconcept_num_neighbors: int,
    lstm_num_neighbors: int,
    patch_size: int,
    spatial_coords: tuple[str, str],
) -> InferenceDataBundle:
    gene_names, num_hvg, protein_preprocessor, train_adata_orig, train_adata_proc = _load_training_assets(
        base_dir=base_dir,
        train_h5ad_path=get_allow_null(config, "train_h5ad_path"),
        protein_list=get_allow_null(config, "protein_list"),
        n_hvg=get_non_null(config, "model.num_hvg"),
    )
    if train_adata_proc is not None and train_adata_proc.n_vars != num_hvg:
        raise ValueError(
            f"Training assets are inconsistent: num_hvg={num_hvg}, "
            f"train_adata_proc.n_vars={train_adata_proc.n_vars}"
        )

    from utils.resource_utils import build_resources

    test_adata_raw = sc.read_h5ad(external_test_h5ad_path)
    test_adata_original, test_adata_processed = _prepare_inference_adata(test_adata_raw, gene_names)
    resources = build_resources(concept_model, train_adata_orig)

    dataset = InferenceSTPTripleBranchDatasetRGBPatch(
        adata_original=test_adata_original,
        adata_processed=test_adata_processed,
        resources=resources,
        max_genes=get_non_null(config, "dataset.max_tokens") - 2,
        rgb_patch_dir=rgb_patch_dir,
        scconcept_num_neighbors=scconcept_num_neighbors,
        lstm_num_neighbors=lstm_num_neighbors,
        spatial_coords=spatial_coords,
        patch_size=patch_size,
        patch_extensions=tuple(get_non_null(config, "dataset.patch_extensions")),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return InferenceDataBundle(
        protein_columns=list(protein_preprocessor.protein_list),
        num_hvg=num_hvg,
        protein_preprocessor=protein_preprocessor,
        test_adata_original=test_adata_original,
        loader=loader,
    )


def _build_no_rgb_patch_multi_inference_data(
    config: Config,
    concept_model: scConcept,
    base_dir: Path,
    external_test_h5ad_path: Path,
    batch_size: int,
    num_workers: int,
    scconcept_num_neighbors: int,
    lstm_num_neighbors: int,
    spatial_coords: tuple[str, str],
) -> InferenceDataBundle:
    gene_names, num_hvg, protein_preprocessor, train_adata_orig, train_adata_proc = _load_training_assets(
        base_dir=base_dir,
        train_h5ad_path=get_allow_null(config, "train_h5ad_path"),
        protein_list=get_allow_null(config, "protein_list"),
        n_hvg=get_non_null(config, "model.num_hvg"),
    )
    if train_adata_proc is not None and train_adata_proc.n_vars != num_hvg:
        raise ValueError(
            f"Training assets are inconsistent: num_hvg={num_hvg}, "
            f"train_adata_proc.n_vars={train_adata_proc.n_vars}"
        )

    from utils.resource_utils import build_resources

    test_adata_raw = sc.read_h5ad(external_test_h5ad_path)
    test_adata_original, test_adata_processed = _prepare_inference_adata(test_adata_raw, gene_names)
    resources = build_resources(concept_model, train_adata_orig)

    dataset = InferenceSTPTripleBranchDatasetNoRGB(
        adata_original=test_adata_original,
        adata_processed=test_adata_processed,
        resources=resources,
        max_genes=get_non_null(config, "dataset.max_tokens") - 2,
        scconcept_num_neighbors=scconcept_num_neighbors,
        lstm_num_neighbors=lstm_num_neighbors,
        spatial_coords=spatial_coords,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return InferenceDataBundle(
        protein_columns=list(protein_preprocessor.protein_list),
        num_hvg=num_hvg,
        protein_preprocessor=protein_preprocessor,
        test_adata_original=test_adata_original,
        loader=loader,
    )


def build_inference_data(
    config: Config,
    concept_model: scConcept,
    base_dir: Path,
    external_test_h5ad_path: Path,
    rgb_patch_dir: str | None,
    batch_size: int,
    num_workers: int,
    scconcept_num_neighbors: int,
    lstm_num_neighbors: int,
    patch_size: int,
    spatial_coords: tuple[str, str],
) -> InferenceDataBundle:
    """Build external inference inputs selected by datamodule.name without creating a datamodule."""
    datamodule_name = get_non_null(config, "datamodule.name")
    # Accept both registered training formats when preparing external inputs.
    if datamodule_name not in {"STPTripleBranchDataModuleRGBPatchMulti", "STPTripleBranchDataModuleNoRGBPatchMulti"}:
        raise ValueError(
            f"Unsupported datamodule.name for external inference: {datamodule_name}"
        )
    # CosMx configurations always use image-free inference, matching training.
    if datamodule_name == "STPTripleBranchDataModuleNoRGBPatchMulti" or rgb_patch_dir is None:
        return _build_no_rgb_patch_multi_inference_data(
            config=config,
            concept_model=concept_model,
            base_dir=base_dir,
            external_test_h5ad_path=external_test_h5ad_path,
            batch_size=batch_size,
            num_workers=num_workers,
            scconcept_num_neighbors=scconcept_num_neighbors,
            lstm_num_neighbors=lstm_num_neighbors,
            spatial_coords=spatial_coords,
        )
    return _build_rgb_patch_multi_inference_data(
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
        spatial_coords=spatial_coords,
    )


def build_inference_module(
    config: Config,
    concept_model: scConcept,
    inference_data: InferenceDataBundle,
    checkpoint_path: Path,
) -> object:
    """Load the inference module and default to EMA weights when available."""
    base_model = concept_model.model
    base_model.mask_padding = True
    base_model.train()

    model_name = get_non_null(config, "model.name")
    model_kwargs = {
        "base_model": base_model,
        "protein_dim": len(inference_data.protein_columns),
        "protein_columns": inference_data.protein_columns,
        "num_hvg": inference_data.num_hvg,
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
    }
    if "model.lstm.multi_scale_prefixes" in config:
        model_kwargs["lstm_multi_scale_prefixes"] = tuple(
            get_non_null(config, "model.lstm.multi_scale_prefixes")
        )
    model_class = get_model_class(model_name)
    filtered_kwargs = _filter_kwargs_for_callable(
        f"model `{model_name}`",
        model_class.__init__,
        model_kwargs,
    )
    module = model_class.load_from_checkpoint(
        str(checkpoint_path),
        map_location="cpu",
        strict=True,
        **filtered_kwargs,
    )
    load_ema_weights(module, checkpoint_path)
    return module
