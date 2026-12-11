"""Inference-only RGB patch dataset for external prediction."""

from __future__ import annotations

from typing import Tuple

import scanpy as sc

from datasets.stp_triple_branch_dataset_rgb_patch import STPTripleBranchDatasetRGBPatch
from datasets.utils import TokenizerResources


class InferenceSTPTripleBranchDatasetRGBPatch(STPTripleBranchDatasetRGBPatch):
    """Dataset variant that reuses training feature construction but drops protein labels."""

    def __init__(
        self,
        adata_original: sc.AnnData,
        adata_processed: sc.AnnData,
        resources: TokenizerResources,
        max_genes: int,
        rgb_patch_dir: str,
        scconcept_num_neighbors: int = 1,
        lstm_num_neighbors: int = 5,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
        patch_size: int = 224,
        patch_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg"),
    ) -> None:
        super().__init__(
            adata_original=adata_original,
            adata_processed=adata_processed,
            resources=resources,
            protein_columns=(),
            max_genes=max_genes,
            rgb_patch_dir=rgb_patch_dir,
            scconcept_num_neighbors=scconcept_num_neighbors,
            lstm_num_neighbors=lstm_num_neighbors,
            spatial_coords=spatial_coords,
            is_training=False,
            patch_size=patch_size,
            patch_extensions=patch_extensions,
        )

    def __getitem__(self, idx: int) -> dict[str, object]:
        sample = super().__getitem__(idx)
        sample.pop("proteins", None)
        return sample
