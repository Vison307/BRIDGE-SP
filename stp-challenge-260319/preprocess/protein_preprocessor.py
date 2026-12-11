"""Protein expression data preprocessor."""
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

# Columns to exclude when auto-detecting protein columns from adata.obs
EXCLUDED_COLUMNS = {
    # Spatial coordinates
    "pxl_row_in_fullres", "pxl_col_in_fullres",
    "x_centroid", "y_centroid",
    "array_row", "array_col",
    "x", "y", "X", "Y",
    "spatial_x", "spatial_y",
    "imagerow", "imagecol",
    # Identifiers
    "barcode", "spot_id", "cell_id", "obs_names",
    # Common metadata columns
    "in_tissue", "n_genes", "n_genes_by_counts", "total_counts",
    "total_counts_mt", "pct_counts_mt",
    "n_counts", "n_cells",
    # Clustering
    "leiden", "louvain", "cluster", "clusters",
    # Batch info
    "batch", "sample", "patient", "slide",
    "in_sample", "split", "sample_id", "rna_cell_id", "protein_cell_id", "fov", "utility_score"
}


class ProteinPreprocessor:
    """
    Protein expression data preprocessor.
    
    Preprocessing pipeline:
    1. Extract protein expression from adata.obs (auto-detect or use provided list)
    2. Convert sparse to dense (if needed)
    3. Log1p normalization
    4. Z-score standardization (per protein)
    
    Attributes:
        protein_list: List of protein names to process (auto-detected if not provided)
        scaler: StandardScaler for z-score normalization
        fitted: Whether the preprocessor has been fitted
    """
    
    def __init__(self, protein_list: Optional[List[str]] = None):
        """
        Initialize the preprocessor.
        
        Args:
            protein_list: List of protein names to select. 
                          If None, will be auto-detected from adata.obs during fit_transform.
        """
        self.protein_list = protein_list  # Can be None, will be set during fit_transform
        self.scaler = StandardScaler()
        self.fitted = False
        self._mean = None
        self._var = None
    
    @staticmethod
    def detect_protein_columns(adata: sc.AnnData) -> List[str]:
        """
        Auto-detect protein columns from adata.obs.
        
        Excludes common non-protein columns (coordinates, identifiers, metadata).
        Detects columns with numeric dtype that are not in the exclusion list.
        
        Args:
            adata: AnnData object
            
        Returns:
            List of detected protein column names
        """
        all_columns = list(adata.obs.columns)
        protein_cols = []
        
        for col in all_columns:
            # Skip excluded columns (case-insensitive check)
            if col.lower() in {c.lower() for c in EXCLUDED_COLUMNS}:
                continue
            
            # Check if column is numeric
            if pd.api.types.is_numeric_dtype(adata.obs[col]):
                protein_cols.append(col)
        
        LOGGER.info("Auto-detected %d protein columns from adata.obs", len(protein_cols))
        LOGGER.debug("Detected proteins: %s", protein_cols)
        
        return protein_cols
    
    def _extract_protein_matrix(
        self, 
        adata: sc.AnnData,
        auto_detect: bool = False
    ) -> tuple:
        """
        Extract protein expression matrix from adata.obs.
        
        Args:
            adata: AnnData object with protein columns in obs
            auto_detect: If True and protein_list is None, auto-detect protein columns
            
        Returns:
            Tuple of (protein expression matrix as numpy array, list of protein names)
        """
        # Auto-detect protein columns if needed
        if self.protein_list is None:
            if auto_detect:
                self.protein_list = self.detect_protein_columns(adata)
            else:
                raise ValueError(
                    "protein_list is None and auto_detect is False. "
                    "Call fit_transform first or provide protein_list."
                )
        
        # Check which proteins are available
        available_proteins = [p for p in self.protein_list if p in adata.obs.columns]
        missing_proteins = [p for p in self.protein_list if p not in adata.obs.columns]
        
        if missing_proteins:
            LOGGER.warning(
                "Missing %d proteins in adata.obs: %s", 
                len(missing_proteins), 
                missing_proteins[:5]  # Show first 5
            )
        
        if not available_proteins:
            raise ValueError("No proteins from protein_list found in adata.obs")
        
        # Extract protein values
        protein_expr = adata.obs[available_proteins].values
        
        # Convert sparse to dense if needed
        if issparse(protein_expr):
            protein_expr = protein_expr.toarray()
        
        return protein_expr.astype(np.float32), available_proteins

    def _fit_scaler(self, protein_expr_log1p: np.ndarray) -> None:
        """Fit the scaler on already log-transformed protein data."""
        self.scaler.fit(protein_expr_log1p)
        self._mean = self.scaler.mean_.copy()
        self._var = self.scaler.var_.copy()
        self.fitted = True

    def fit_on_adatas(self, adatas: Sequence[sc.AnnData]) -> None:
        """Fit the scaler on multiple adatas that already share the same protein set."""
        if len(adatas) == 0:
            raise ValueError("adatas must contain at least one dataset")

        protein_blocks: list[np.ndarray] = []
        available_proteins: Optional[List[str]] = None
        for index, adata in enumerate(adatas):
            block, block_proteins = self._extract_protein_matrix(
                adata,
                auto_detect=self.protein_list is None and index == 0,
            )
            if available_proteins is None:
                available_proteins = list(block_proteins)
            elif list(block_proteins) != available_proteins:
                raise ValueError("All adatas passed to fit_on_adatas must share the same protein columns and order")
            protein_blocks.append(np.log1p(block))

        if available_proteins is None:
            raise ValueError("Unable to determine protein columns during fit_on_adatas")

        protein_expr_log1p = np.concatenate(protein_blocks, axis=0)
        self._fit_scaler(protein_expr_log1p)
        self.protein_list = available_proteins
    
    def fit_transform(
        self, 
        adata: sc.AnnData,
        inplace: bool = True
    ) -> pd.DataFrame:
        """
        Fit the preprocessor and transform the data (for training).
        
        Pipeline:
        1. Extract protein expression from adata.obs (auto-detect if protein_list is None)
        2. Apply log1p normalization
        3. Fit StandardScaler and apply z-score normalization
        4. Update adata.obs with preprocessed values
        
        Args:
            adata: AnnData object with raw protein counts in obs
            inplace: If True, update adata.obs in place
            
        Returns:
            DataFrame with preprocessed protein expression
        """
        LOGGER.info("Fitting and transforming protein data...")
        
        # Extract raw protein expression (auto-detect if protein_list is None)
        protein_expr, available_proteins = self._extract_protein_matrix(adata, auto_detect=True)
        LOGGER.info("Extracted %d proteins, shape: %s", len(available_proteins), protein_expr.shape)
        
        # Step 1: Log1p normalization
        protein_expr_log1p = np.log1p(protein_expr)
        
        # Step 2: Z-score normalization (fit and transform)
        self._fit_scaler(protein_expr_log1p)
        protein_expr_zscore = self.scaler.transform(protein_expr_log1p)
        
        LOGGER.info("Z-score mean (first 5): %s", self._mean[:5])
        LOGGER.info("Z-score var (first 5): %s", self._var[:5])
        
        # Create DataFrame
        protein_df = pd.DataFrame(
            protein_expr_zscore,
            index=adata.obs_names,
            columns=available_proteins
        )
        
        # Update adata.obs if inplace
        if inplace:
            adata.obs[available_proteins] = protein_df.values
            LOGGER.info("Updated adata.obs with preprocessed protein values")
        
        # Update protein_list to only include available proteins
        self.protein_list = available_proteins
        
        return protein_df
    
    def transform(
        self, 
        adata: sc.AnnData,
        inplace: bool = True
    ) -> pd.DataFrame:
        """
        Transform the data using fitted scaler (for inference/validation).
        
        Args:
            adata: AnnData object with raw protein counts in obs
            inplace: If True, update adata.obs in place
            
        Returns:
            DataFrame with preprocessed protein expression
        """
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit_transform first.")
        
        LOGGER.info("Transforming protein data using fitted scaler...")
        
        # Extract raw protein expression (use fitted protein_list, no auto-detect)
        protein_expr, available_proteins = self._extract_protein_matrix(adata, auto_detect=False)
        
        # Ensure proteins match fitted list
        if available_proteins != self.protein_list:
            missing = [p for p in self.protein_list if p not in available_proteins]
            if missing:
                raise ValueError(
                    "Input is missing protein columns required by training: "
                    + ", ".join(missing[:10])
                    + ("..." if len(missing) > 10 else "")
                )
            available_proteins = list(self.protein_list)
        
        # Step 1: Log1p normalization
        protein_expr_log1p = np.log1p(protein_expr)
        
        # Step 2: Z-score normalization (transform only)
        protein_expr_zscore = self.scaler.transform(protein_expr_log1p)
        
        # Create DataFrame
        protein_df = pd.DataFrame(
            protein_expr_zscore,
            index=adata.obs_names,
            columns=available_proteins
        )
        
        # Update adata.obs if inplace
        if inplace:
            adata.obs[available_proteins] = protein_df.values
            LOGGER.info("Updated adata.obs with preprocessed protein values")
        
        return protein_df
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform: z-score -> log1p -> raw counts.
        
        Args:
            data: Z-score normalized data
            
        Returns:
            Approximately original raw counts
        """
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit_transform first.")
        
        # Inverse z-score
        data_log1p = self.scaler.inverse_transform(data)
        
        # Inverse log1p
        data_raw = np.expm1(data_log1p)
        
        return data_raw
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save preprocessor state to file.
        
        Args:
            path: Path to save the preprocessor
        """
        path = Path(path)
        state = {
            "protein_list": self.protein_list,
            "fitted": self.fitted,
            "mean": self._mean,
            "var": self._var,
            "scaler_mean_": self.scaler.mean_ if self.fitted else None,
            "scaler_var_": self.scaler.var_ if self.fitted else None,
            "scaler_scale_": self.scaler.scale_ if self.fitted else None,
            "scaler_n_features_in_": self.scaler.n_features_in_ if self.fitted else None,
            "scaler_n_samples_seen_": self.scaler.n_samples_seen_ if self.fitted else None,
        }
        
        with open(path, "wb") as f:
            pickle.dump(state, f)
        
        LOGGER.info("Saved preprocessor to %s", path)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "ProteinPreprocessor":
        """
        Load preprocessor from file.
        
        Args:
            path: Path to load the preprocessor from
            
        Returns:
            Loaded ProteinPreprocessor instance
        """
        path = Path(path)
        
        with open(path, "rb") as f:
            state = pickle.load(f)
        
        preprocessor = cls(protein_list=state["protein_list"])
        preprocessor.fitted = state["fitted"]
        preprocessor._mean = state["mean"]
        preprocessor._var = state["var"]
        
        if state["fitted"]:
            preprocessor.scaler.mean_ = state["scaler_mean_"]
            preprocessor.scaler.var_ = state["scaler_var_"]
            preprocessor.scaler.scale_ = state["scaler_scale_"]
            preprocessor.scaler.n_features_in_ = state["scaler_n_features_in_"]
            preprocessor.scaler.n_samples_seen_ = state["scaler_n_samples_seen_"]
        
        LOGGER.info("Loaded preprocessor from %s (fitted=%s)", path, preprocessor.fitted)
        
        return preprocessor
    
    @property
    def mean(self) -> Optional[np.ndarray]:
        """Get fitted mean values."""
        return self._mean
    
    @property
    def var(self) -> Optional[np.ndarray]:
        """Get fitted variance values."""
        return self._var
    
    def __repr__(self) -> str:
        return (
            f"ProteinPreprocessor("
            f"n_proteins={len(self.protein_list)}, "
            f"fitted={self.fitted})"
        )
