"""Lightning DataModule for multi-h5ad RGB-patch adaptive triple-branch training."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import lightning as L
import pandas as pd
import scanpy as sc
from torch.utils.data import ConcatDataset, DataLoader
from datasets.registry import register
from datasets.stp_triple_branch_dataset_rgb_patch import STPTripleBranchDatasetRGBPatch
from datasets.utils import TokenizerResources
from utils.data_utils import (
    align_adata_to_gene_order,
    collect_shared_hvg_names,
    collect_shared_protein_columns,
    ensure_dir,
    ensure_list,
    extract_gene_ids,
    preprocess_rna_data,
    sample_nested_train_region_mask,
    split_adata,
    visualize_val_distribution,
)

if TYPE_CHECKING:
    from preprocess.protein_preprocessor import ProteinPreprocessor

LOGGER = logging.getLogger(__name__)


@register("STPTripleBranchDataModuleRGBPatchMulti")
class STPTripleBranchDataModuleRGBPatchMulti(L.LightningDataModule):
    """Lightning DataModule that treats each h5ad file as one sample dataset."""

    def __init__(
        self,
        train_h5ad_path: str | Sequence[str],
        rgb_patch_dir: str | Sequence[str],
        val_rgb_patch_dir: Optional[str | Sequence[str]] = None,
        test_rgb_patch_dir: Optional[str | Sequence[str]] = None,
        val_h5ad_path: Optional[str | Sequence[str]] = None,
        test_h5ad_path: Optional[str | Sequence[str]] = None,
        protein_list: Optional[list[str]] = None,
        scconcept: Optional[object] = None,
        max_tokens: int = 1024,
        scconcept_num_neighbors: int = 8,
        lstm_num_neighbors: int = 143,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
        batch_size: int = 16,
        num_workers: int = 32,
        val_ratio: float = 0.1,
        split_random_seed: int = 1,
        train_sample_ratio: Optional[float] = None,
        n_hvg: Optional[int] = 4200,
        output_dir: Optional[str] = None,
        patch_size: int = 224,
        patch_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg"),
    ) -> None:
        super().__init__()
        self.train_h5ad_paths = [Path(path) for path in ensure_list(train_h5ad_path)]
        self.val_h5ad_paths = [Path(path) for path in ensure_list(val_h5ad_path)]
        self.test_h5ad_paths = [Path(path) for path in ensure_list(test_h5ad_path)]

        self.train_patch_dirs = self._normalize_patch_dirs(self.train_h5ad_paths, rgb_patch_dir, "rgb_patch_dir")
        self.val_patch_dirs = self._normalize_patch_dirs(
            self.val_h5ad_paths,
            val_rgb_patch_dir if val_rgb_patch_dir is not None else rgb_patch_dir,
            "val_rgb_patch_dir",
        )
        self.test_patch_dirs = self._normalize_patch_dirs(
            self.test_h5ad_paths,
            test_rgb_patch_dir if test_rgb_patch_dir is not None else rgb_patch_dir,
            "test_rgb_patch_dir",
        )

        self.protein_list = protein_list
        self.protein_preprocessor: Optional["ProteinPreprocessor"] = None
        self.resources: Optional[TokenizerResources] = None
        self.scconcept = scconcept

        self.max_tokens = max_tokens
        self.max_genes = max_tokens - 2 # -2 for [CLS] and [HE] tokens,
        self.scconcept_num_neighbors = scconcept_num_neighbors
        self.lstm_num_neighbors = lstm_num_neighbors
        self.spatial_coords = spatial_coords

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.split_random_seed = split_random_seed
        self.train_sample_ratio = train_sample_ratio
        self.n_hvg = n_hvg

        self.patch_size = patch_size
        self.patch_extensions = patch_extensions
        self.output_dir = Path(output_dir) if output_dir else None

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.protein_columns: list[str] = []
        self.gene_names: list[str] = []
        self.gene_ids: list[str] = []
        self.num_hvg: int = 0
        self.train_adata_original: Optional[sc.AnnData] = None
        self.val_adata_original: Optional[sc.AnnData] = None
        self.test_adata_original: Optional[sc.AnnData] = None

        self.save_hyperparameters(
            {
                "train_h5ad_path": [str(path) for path in self.train_h5ad_paths],
                "val_h5ad_path": [str(path) for path in self.val_h5ad_paths],
                "test_h5ad_path": [str(path) for path in self.test_h5ad_paths],
                "rgb_patch_dir": [str(path) for path in self.train_patch_dirs],
                "val_rgb_patch_dir": [str(path) for path in self.val_patch_dirs],
                "test_rgb_patch_dir": [str(path) for path in self.test_patch_dirs],
                "protein_list": self.protein_list,
                "max_tokens": self.max_tokens,
                "scconcept_num_neighbors": self.scconcept_num_neighbors,
                "lstm_num_neighbors": self.lstm_num_neighbors,
                "spatial_coords": list(self.spatial_coords),
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "val_ratio": self.val_ratio,
                "split_random_seed": self.split_random_seed,
                "train_sample_ratio": self.train_sample_ratio,
                "n_hvg": self.n_hvg,
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "patch_size": self.patch_size,
                "patch_extensions": list(self.patch_extensions),
            }
        )

    @staticmethod
    def _normalize_patch_dirs(
        h5ad_paths: Sequence[Path],
        patch_dirs: str | Sequence[str] | None,
        field_name: str,
    ) -> list[Path]:
        if len(h5ad_paths) == 0:
            return []

        normalized = ensure_list(patch_dirs)
        if len(normalized) == 0:
            raise ValueError(f"{field_name} must be provided when h5ad paths are set")
        if len(normalized) == 1:
            return [Path(normalized[0]) for _ in h5ad_paths]
        if len(normalized) != len(h5ad_paths):
            raise ValueError(f"{field_name} must have length 1 or match the number of h5ad paths")
        return [Path(path) for path in normalized]

    @staticmethod
    def _load_adatas(paths: Sequence[Path]) -> list[sc.AnnData]:
        return [sc.read_h5ad(path) for path in paths]

    @staticmethod
    def _build_source_names(source_paths: Sequence[Path]) -> list[str]:
        counts: dict[str, int] = {}
        source_names: list[str] = []
        for path in source_paths:
            stem = path.stem
            occurrence = counts.get(stem, 0)
            counts[stem] = occurrence + 1
            if occurrence == 0:
                source_names.append(stem)
            else:
                source_names.append(f"{stem}__{occurrence}")
        return source_names

    @staticmethod
    def _concat_adatas(adatas: Sequence[sc.AnnData], source_paths: Sequence[Path]) -> Optional[sc.AnnData]:
        if len(adatas) == 0:
            return None
        if len(adatas) != len(source_paths):
            raise ValueError("source_paths must match adatas when concatenating AnnData objects")
        if len(adatas) == 1:
            return adatas[0].copy()

        source_names = STPTripleBranchDataModuleRGBPatchMulti._build_source_names(source_paths)
        renamed_adatas: list[sc.AnnData] = []
        for adata, source_name in zip(adatas, source_names):
            renamed = adata.copy()
            renamed.obs_names = pd.Index([f"{source_name}::{obs_name}" for obs_name in renamed.obs_names.astype(str)])
            renamed_adatas.append(renamed)

        return sc.concat(renamed_adatas, join="outer", label="_dataset_source", keys=source_names, index_unique=None)

    def _save_reference_outputs(self) -> None:
        if self.output_dir is None:
            raise RuntimeError("output_dir must be set before saving reference outputs")

        protein_columns_path = self.output_dir / "protein_columns.txt"
        gene_names_path = self.output_dir / "gene_names.txt"
        num_hvg_path = self.output_dir / "num_hvg.txt"

        protein_columns_path.write_text("\n".join(self.protein_columns) + "\n", encoding="utf-8")
        gene_names_path.write_text("\n".join(self.gene_names) + "\n", encoding="utf-8")
        num_hvg_path.write_text(f"{self.num_hvg}\n", encoding="utf-8")

    def _save_training_outputs(
        self,
        train_processed: Sequence[sc.AnnData],
        val_processed: Sequence[sc.AnnData],
        train_split_source_paths: Sequence[Path],
        val_split_source_paths: Sequence[Path],
    ) -> None:
        if self.output_dir is None:
            raise RuntimeError("output_dir must be set before saving training outputs")
        if self.protein_preprocessor is None:
            raise RuntimeError("protein_preprocessor must be initialized before saving training outputs")

        ensure_dir(self.output_dir)
        self.protein_preprocessor.save(self.output_dir / "protein_preprocessor.pkl")
        self._save_reference_outputs()

        train_proc_combined = self._concat_adatas(train_processed, train_split_source_paths)
        val_proc_combined = self._concat_adatas(val_processed, val_split_source_paths)

        if self.train_adata_original is not None:
            self.train_adata_original.write_h5ad(self.output_dir / "train_adata_orig.h5ad")
        if self.val_adata_original is not None:
            self.val_adata_original.write_h5ad(self.output_dir / "val_adata_orig.h5ad")
        if train_proc_combined is not None:
            train_proc_combined.write_h5ad(self.output_dir / "train_adata_proc.h5ad")
        if val_proc_combined is not None:
            val_proc_combined.write_h5ad(self.output_dir / "val_adata_proc.h5ad")

    def _prepare_aligned_adata(self, adata_original: sc.AnnData) -> tuple[sc.AnnData, sc.AnnData]:
        if self.protein_preprocessor is None:
            raise RuntimeError("protein_preprocessor is not initialized")
        if len(self.gene_names) == 0:
            raise RuntimeError("Shared gene order is not initialized")

        adata_aligned_original = adata_original.copy()
        self.protein_preprocessor.transform(adata_aligned_original, inplace=True)
        adata_processed, _ = preprocess_rna_data(
            adata_aligned_original,
            n_hvg=None,
            selected_gene_names=self.gene_names,
        )
        return adata_aligned_original, adata_processed

    def _prepare_split_adatas(
        self,
        adatas_original: Sequence[sc.AnnData],
    ) -> tuple[list[sc.AnnData], list[sc.AnnData]]:
        prepared_originals: list[sc.AnnData] = []
        prepared_processed: list[sc.AnnData] = []
        for adata_original in adatas_original:
            aligned_original, aligned_processed = self._prepare_aligned_adata(adata_original)
            prepared_originals.append(aligned_original)
            prepared_processed.append(aligned_processed)
        return prepared_originals, prepared_processed

    def _build_split_dataset(
        self,
        prepared_originals: Sequence[sc.AnnData],
        prepared_processed: Sequence[sc.AnnData],
        patch_dirs: Sequence[Path],
        is_training: bool,
    ) -> ConcatDataset | STPTripleBranchDatasetRGBPatch:
        common_kwargs = {
            "resources": self.resources,
            "protein_columns": self.protein_columns,
            "max_genes": self.max_genes,
            "scconcept_num_neighbors": self.scconcept_num_neighbors,
            "lstm_num_neighbors": self.lstm_num_neighbors,
            "spatial_coords": self.spatial_coords,
            "patch_size": self.patch_size,
            "patch_extensions": self.patch_extensions,
        }

        sample_datasets: list[STPTripleBranchDatasetRGBPatch] = []
        for aligned_original, aligned_processed, patch_dir in zip(
            prepared_originals,
            prepared_processed,
            patch_dirs,
        ):
            sample_datasets.append(
                STPTripleBranchDatasetRGBPatch(
                    adata_original=aligned_original,
                    adata_processed=aligned_processed,
                    rgb_patch_dir=str(patch_dir),
                    is_training=is_training,
                    **common_kwargs,
                )
            )

        if len(sample_datasets) == 1:
            return sample_datasets[0]
        return ConcatDataset(sample_datasets)

    def setup(self, stage: Optional[str] = None) -> None:
        if stage not in (None, "fit", "val", "test"):
            return

        if len(self.train_h5ad_paths) == 0:
            raise ValueError("train_h5ad_path must contain at least one h5ad file")
        if self.n_hvg is None:
            raise ValueError("n_hvg must be provided for multi-h5ad training")

        if stage in (None, "fit", "val"):
            train_raw_adatas = self._load_adatas(self.train_h5ad_paths)
            val_raw_adatas = self._load_adatas(self.val_h5ad_paths)

            self.protein_columns = collect_shared_protein_columns(train_raw_adatas, protein_list=self.protein_list)
            self.gene_names = collect_shared_hvg_names(train_raw_adatas, n_hvg=self.n_hvg)
            self.num_hvg = len(self.gene_names)

            from preprocess.protein_preprocessor import ProteinPreprocessor

            self.protein_preprocessor = ProteinPreprocessor(protein_list=self.protein_columns)
            self.protein_preprocessor.fit_on_adatas(train_raw_adatas)

            train_originals: list[sc.AnnData]
            train_processed: list[sc.AnnData]
            val_originals: list[sc.AnnData]
            val_processed: list[sc.AnnData]

            if len(self.val_h5ad_paths) > 0:
                train_split_adatas = train_raw_adatas
                train_split_patch_dirs = self.train_patch_dirs
                train_split_source_paths = self.train_h5ad_paths
                val_split_adatas = val_raw_adatas
                val_split_patch_dirs = self.val_patch_dirs
                val_split_source_paths = self.val_h5ad_paths
                train_originals, train_processed = self._prepare_split_adatas(train_split_adatas)
                val_originals, val_processed = self._prepare_split_adatas(val_split_adatas)
            else:
                train_originals = []
                train_processed = []
                train_split_patch_dirs = []
                train_split_source_paths = []
                val_originals = []
                val_processed = []
                val_split_patch_dirs = []
                val_split_source_paths = []
                for index, (adata_original, patch_dir, train_h5ad_path) in enumerate(zip(
                    train_raw_adatas,
                    self.train_patch_dirs,
                    self.train_h5ad_paths,
                )):
                    train_mask, val_mask = split_adata(
                        adata_original,
                        row_col="array_row",
                        col_col="array_col",
                        val_ratio=self.val_ratio,
                        random_seed=self.split_random_seed + index,
                    )
                    self._visualize_split(
                        adata_original,
                        train_mask,
                        val_mask,
                        train_h5ad_path=train_h5ad_path,
                        protein_columns=self.protein_columns,
                    )
                    aligned_original, aligned_processed = self._prepare_aligned_adata(adata_original)
                    train_originals.append(aligned_original[train_mask].copy())
                    val_originals.append(aligned_original[val_mask].copy())
                    train_processed.append(aligned_processed[train_mask].copy())
                    val_processed.append(aligned_processed[val_mask].copy())
                    train_split_patch_dirs.append(patch_dir)
                    val_split_patch_dirs.append(patch_dir)
                    train_split_source_paths.append(train_h5ad_path)
                    val_split_source_paths.append(train_h5ad_path)

            if self.train_sample_ratio is not None and self.train_sample_ratio != 1.0:
                sampled_originals: list[sc.AnnData] = []
                sampled_processed: list[sc.AnnData] = []
                for train_original, train_processed_adata, source_path in zip(
                    train_originals,
                    train_processed,
                    train_split_source_paths,
                ):
                    sample_mask = sample_nested_train_region_mask(
                        train_original,
                        sample_ratio=self.train_sample_ratio,
                    )
                    self._visualize_train_sample_region(
                        train_original,
                        sample_mask,
                        train_h5ad_path=source_path,
                    )
                    sampled_originals.append(train_original[sample_mask].copy())
                    sampled_processed.append(train_processed_adata[sample_mask].copy())
                train_originals = sampled_originals
                train_processed = sampled_processed

            self.train_adata_original = self._concat_adatas(train_originals, train_split_source_paths)
            if self.train_adata_original is None:
                raise RuntimeError("train_adata_original could not be initialized")
            self.gene_ids = extract_gene_ids(self.train_adata_original)

            if self.scconcept is None:
                raise RuntimeError("scconcept must be provided to build tokenizer resources")
            from utils.resource_utils import build_resources

            self.resources = build_resources(self.scconcept, self.train_adata_original)

            self.train_dataset = self._build_split_dataset(
                train_originals,
                train_processed,
                train_split_patch_dirs,
                is_training=True,
            )
            self.val_dataset = self._build_split_dataset(
                val_originals,
                val_processed,
                val_split_patch_dirs,
                is_training=False,
            )
            self.val_adata_original = self._concat_adatas(val_originals, val_split_source_paths)
            self.test_dataset = None
            self.test_adata_original = None

            if self.output_dir:
                self._save_training_outputs(
                    train_processed=train_processed,
                    val_processed=val_processed,
                    train_split_source_paths=train_split_source_paths,
                    val_split_source_paths=val_split_source_paths,
                )

        if stage in (None, "test"):
            if len(self.test_h5ad_paths) == 0:
                self.test_dataset = None
                self.test_adata_original = None
                return

            if self.protein_preprocessor is None or self.resources is None:
                raise RuntimeError("setup('test') requires training state to be initialized first via setup('fit').")

            test_raw_adatas = self._load_adatas(self.test_h5ad_paths)
            test_originals, test_processed = self._prepare_split_adatas(test_raw_adatas)
            self.test_dataset = self._build_split_dataset(
                test_originals,
                test_processed,
                self.test_patch_dirs,
                is_training=False,
            )
            self.test_adata_original = self._concat_adatas(test_originals, self.test_h5ad_paths)
            LOGGER.info("Test dataset created with %d samples", len(self.test_dataset))

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        if self.test_dataset is None:
            raise ValueError("Test dataset not available. Provide test_h5ad_path to use test_dataloader.")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def _visualize_split(
        self,
        adata: sc.AnnData,
        train_mask,
        val_mask,
        train_h5ad_path: Path,
        protein_columns: Optional[list[str]] = None,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = visualize_val_distribution(
            adata,
            train_mask,
            val_mask,
            row_col="array_row",
            col_col="array_col",
            protein_columns=protein_columns,
        )

        if self.output_dir:
            split_dir = ensure_dir(self.output_dir / "train_val_split")
            save_path = split_dir / f"{train_h5ad_path.stem}_train_val_split.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            LOGGER.info("Saved train/val split visualization to %s", save_path)

        try:
            import wandb

            if wandb.run is not None:
                wandb.log({f"{train_h5ad_path.stem}_train_val_split": wandb.Image(fig)})
        except ImportError:
            LOGGER.debug("wandb not available, skipping logging")
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to log to wandb: %s", exc)

    def _visualize_train_sample_region(
        self,
        adata: sc.AnnData,
        sample_mask,
        train_h5ad_path: Path,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = adata.obs["array_row"].to_numpy()
        cols = adata.obs["array_col"].to_numpy()

        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        ax.scatter(
            cols[~sample_mask],
            rows[~sample_mask],
            s=6,
            c="lightgrey",
            label=f"dropped ({int((~sample_mask).sum())})",
        )
        ax.scatter(
            cols[sample_mask],
            rows[sample_mask],
            s=6,
            c="tab:red",
            label=f"sampled ({int(sample_mask.sum())})",
        )
        ax.set_xlabel("array_col")
        ax.set_ylabel("array_row")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(
            f"{train_h5ad_path.stem} train_sample_ratio={self.train_sample_ratio} "
            f"({100.0 * sample_mask.sum() / len(sample_mask):.1f}%)"
        )
        ax.legend(loc="upper right", markerscale=2)

        if self.output_dir:
            sample_dir = ensure_dir(self.output_dir / "train_sample_region")
            save_path = sample_dir / f"{train_h5ad_path.stem}_train_sample_ratio_{self.train_sample_ratio}.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            LOGGER.info("Saved train sample region visualization to %s", save_path)

        try:
            import wandb

            if wandb.run is not None:
                wandb.log({f"{train_h5ad_path.stem}_train_sample_region": wandb.Image(fig)})
        except ImportError:
            LOGGER.debug("wandb not available, skipping logging")
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to log to wandb: %s", exc)

        plt.close(fig)

        plt.close(fig)
