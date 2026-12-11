"""Inference-only dataset for no-HE models without RGB patch inputs."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import scanpy as sc
import torch
from scipy import sparse

from datasets.stp_triple_branch_dataset_rgb_patch import STPTripleBranchDatasetRGBPatch
from datasets.utils import TokenizerResources
from utils.data_utils import extract_gene_ids


class InferenceSTPTripleBranchDatasetNoRGB(STPTripleBranchDatasetRGBPatch):
    """Build inference batches for no-HE models from RNA and spatial context only."""

    def __init__(
        self,
        adata_original: sc.AnnData,
        adata_processed: sc.AnnData,
        resources: TokenizerResources,
        max_genes: int,
        scconcept_num_neighbors: int = 1,
        lstm_num_neighbors: int = 5,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
    ) -> None:
        self.adata_original = adata_original
        self.adata_processed = adata_processed
        self.resources = resources
        self.max_genes = max_genes
        self.scconcept_num_neighbors = scconcept_num_neighbors
        self.lstm_num_neighbors = lstm_num_neighbors
        self.spatial_coords = spatial_coords
        if not set(self.spatial_coords).issubset(adata_original.obs.columns):
            self.spatial_coords = ("array_row", "array_col")

        if sparse.issparse(adata_original.X):
            self.adata_original_dense = np.asarray(adata_original.X.todense(), dtype=np.float32)
        else:
            self.adata_original_dense = np.asarray(adata_original.X, dtype=np.float32)

        if sparse.issparse(adata_processed.X):
            self.adata_processed_dense = np.asarray(adata_processed.X.todense(), dtype=np.float32)
        else:
            self.adata_processed_dense = np.asarray(adata_processed.X, dtype=np.float32)

        self.max_neighbors_query = max(scconcept_num_neighbors, lstm_num_neighbors)
        self.input_gene_ids = extract_gene_ids(adata_original)
        self._build_spatial_neighbors()

    def __getitem__(self, idx: int) -> dict[str, object]:
        all_neighbors = self.neighbor_indices[idx]

        sc_indices = all_neighbors[: self.scconcept_num_neighbors + 1]
        sc_tokens, sc_values, sc_masks = [], [], []
        for spot_idx in sc_indices:
            tokens, values, mask = self._process_single_spot_tokens(spot_idx)
            sc_tokens.append(tokens)
            sc_values.append(values)
            sc_masks.append(mask)

        lstm_indices = all_neighbors[: self.lstm_num_neighbors + 1]
        lstm_rna = []
        for spot_idx in lstm_indices:
            lstm_rna.append(self.adata_processed_dense[spot_idx])

        center_idx = all_neighbors[0]
        center_spot_name = str(self.adata_original.obs_names[center_idx])

        return {
            "sc_tokens": torch.from_numpy(np.stack(sc_tokens)),
            "sc_values": torch.from_numpy(np.stack(sc_values)),
            "sc_mask": torch.from_numpy(np.stack(sc_masks).astype(np.bool_)),
            "lstm_rna": torch.from_numpy(np.stack(lstm_rna).astype(np.float32)),
            "barcode": center_spot_name,
            "sc_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[sc_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
            "lstm_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[lstm_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
        }
