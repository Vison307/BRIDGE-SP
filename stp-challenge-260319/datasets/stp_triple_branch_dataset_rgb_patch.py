"""STP Triple Branch Dataset using RGB patches instead of precomputed UNI features."""
import logging
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import scanpy as sc
import torch
from PIL import Image
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import Dataset
from torchvision import transforms

from datasets.registry import register
from datasets.utils import TokenizerResources
from utils.data_utils import extract_gene_ids

LOGGER = logging.getLogger(__name__)


@register("STPTripleBranchDatasetRGBPatch")
class STPTripleBranchDatasetRGBPatch(Dataset):
    """Dataset for triple branch model with RGB patch inputs for HE branch."""

    def __init__(
        self,
        adata_original: sc.AnnData,
        adata_processed: sc.AnnData,
        resources: TokenizerResources,
        protein_columns: Sequence[str],
        max_genes: int,
        rgb_patch_dir: str,
        scconcept_num_neighbors: int = 1,
        lstm_num_neighbors: int = 5,
        spatial_coords: Tuple[str, str] = ("pxl_row_in_fullres", "pxl_col_in_fullres"),
        is_training: bool = True,
        patch_size: int = 224,
        patch_extensions: Tuple[str, ...] = (".png"),
    ) -> None:
        self.adata_original = adata_original
        self.adata_processed = adata_processed
        self.resources = resources
        self.protein_columns = list(protein_columns)
        self.max_genes = max_genes
        self.scconcept_num_neighbors = scconcept_num_neighbors
        self.lstm_num_neighbors = lstm_num_neighbors
        self.spatial_coords = spatial_coords
        self.is_training = is_training
        self.patch_size = patch_size
        self.patch_extensions = patch_extensions
        self.rgb_patch_dir = Path(rgb_patch_dir)

        if not self.rgb_patch_dir.exists():
            raise FileNotFoundError(f"RGB patch directory not found: {self.rgb_patch_dir}")

        if sparse.issparse(adata_original.X):
            LOGGER.info("Converting adata_original.X to dense array for training...")
            self.adata_original_dense = np.asarray(adata_original.X.todense(), dtype=np.float32)
        else:
            self.adata_original_dense = np.asarray(adata_original.X, dtype=np.float32)

        if sparse.issparse(adata_processed.X):
            LOGGER.info("Converting adata_processed.X to dense array for training...")
            self.adata_processed_dense = np.asarray(adata_processed.X.todense(), dtype=np.float32)
        else:
            self.adata_processed_dense = np.asarray(adata_processed.X, dtype=np.float32)

        self.max_neighbors_query = max(scconcept_num_neighbors, lstm_num_neighbors)
        assert adata_original.obs_names.equals(adata_processed.obs_names), "Obs names must match"
        self.input_gene_ids = extract_gene_ids(adata_original)

        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]
        if self.is_training:
            self.rgb_transform = transforms.Compose(
                [
                    transforms.Resize((patch_size, patch_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
                ]
            )
        else:
            self.rgb_transform = transforms.Compose(
                [
                    transforms.Resize((patch_size, patch_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
                ]
            )

        self._build_spatial_neighbors()

    def _build_spatial_neighbors(self) -> None:
        """Build spatial neighbors within the current h5ad only."""
        coords = self.adata_original.obs[list(self.spatial_coords)].values.astype(np.float32)
        neighbor_count = min(self.max_neighbors_query + 1, len(coords))
        nbrs = NearestNeighbors(n_neighbors=neighbor_count, algorithm="ball_tree").fit(coords)
        _, indices = nbrs.kneighbors(coords)

        self.neighbor_indices = []
        for i in range(len(indices)):
            curr_indices = indices[i]
            others = curr_indices[curr_indices != i]
            final_neighbors = np.concatenate([[i], others])

            self.neighbor_indices.append(final_neighbors[: self.max_neighbors_query])

    def _resolve_patch_path(self, spot_name: str) -> Path | None:
        for ext in self.patch_extensions:
            candidate = self.rgb_patch_dir / f"{spot_name}{ext}"
            if candidate.exists():
                return candidate
        return None

    def _load_rgb_patch(self, spot_name: str) -> torch.Tensor:
        patch_path = self._resolve_patch_path(spot_name)
        if patch_path is None:
            raise FileNotFoundError(
                f"Patch not found for spot '{spot_name}' under {self.rgb_patch_dir} "
                f"with extensions {self.patch_extensions}"
            )
        with Image.open(patch_path) as img:
            rgb = img.convert("RGB")
        return self.rgb_transform(rgb)

    def __len__(self) -> int:
        return self.adata_original.n_obs

    def _select_indices(self, counts: np.ndarray) -> np.ndarray:
        expressed = np.nonzero(counts > 0)[0]
        if expressed.size == 0:
            top = np.argsort(counts)[-self.max_genes :]
        else:
            order = np.argsort(counts[expressed])[::-1]
            top = expressed[order]
        return top[: self.max_genes]

    def _process_single_spot_tokens(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts = self.adata_original_dense[idx]
        indices = self._select_indices(counts)
        gene_ids = [self.input_gene_ids[i] for i in indices]
        tokens = np.asarray(self.resources.tokenizer.encode(gene_ids), dtype=np.int64) # not found=-1
        values = counts[indices].astype(np.float32)

        valid_mask = tokens >= 0
        tokens = tokens[valid_mask]
        values = values[valid_mask]

        if tokens.size == 0:
            tokens = np.array([self.resources.pad_token_id], dtype=np.int64)
            values = np.array([0.0], dtype=np.float32)

        tokens = tokens[: self.max_genes]
        values = values[: self.max_genes]

        pad_len = self.max_genes - len(tokens)
        if pad_len > 0:
            tokens = np.pad(tokens, (0, pad_len), constant_values=self.resources.pad_token_id)
            values = np.pad(values, (0, pad_len), constant_values=0.0)

        mask = tokens == self.resources.pad_token_id
        return tokens, values, mask

    def __getitem__(self, idx: int):
        all_neighbors = self.neighbor_indices[idx] # include self [i, others]

        sc_indices = all_neighbors[: self.scconcept_num_neighbors + 1] # first is center spot
        sc_tokens, sc_values, sc_masks = [], [], []
        sc_he_patches = []
        for spot_idx in sc_indices:
            t, v, m = self._process_single_spot_tokens(spot_idx)
            sc_tokens.append(t)
            sc_values.append(v)
            sc_masks.append(m)

            spot_name = str(self.adata_original.obs_names[spot_idx])
            sc_he_patches.append(self._load_rgb_patch(spot_name))

        lstm_indices = all_neighbors[: self.lstm_num_neighbors + 1] # first is center spot
        lstm_rna = []
        for spot_idx in lstm_indices:
            expr = self.adata_processed_dense[spot_idx]
            lstm_rna.append(expr)

        center_idx = all_neighbors[0]
        assert center_idx == idx, "Center spot index must match input index"
        center_spot_name = str(self.adata_original.obs_names[center_idx])
        center_patch = self._load_rgb_patch(center_spot_name)

        proteins = self.adata_original.obs.iloc[center_idx][self.protein_columns].to_numpy(dtype=np.float32)

        return {
            "sc_tokens": torch.from_numpy(np.stack(sc_tokens)),
            "sc_values": torch.from_numpy(np.stack(sc_values)),
            "sc_mask": torch.from_numpy(np.stack(sc_masks).astype(np.bool_)),
            "sc_he_features": torch.stack(sc_he_patches),  # Keep key for compatibility
            "lstm_rna": torch.from_numpy(np.stack(lstm_rna).astype(np.float32)),
            "he_features": center_patch,  # Keep key for compatibility
            "barcode": center_spot_name,
            "proteins": torch.from_numpy(proteins),
            "sc_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[sc_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
            "lstm_spatial_coords": torch.from_numpy(
                self.adata_original.obs.iloc[lstm_indices][list(self.spatial_coords)].values.astype(np.float32)
            ),
        }
