"""Data preprocessing and loading utilities."""
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

if TYPE_CHECKING:
    from preprocess.protein_preprocessor import ProteinPreprocessor

LOGGER = logging.getLogger(__name__)


def visualize_val_distribution(
    adata: sc.AnnData,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    row_col: str = "array_row",
    col_col: str = "array_col",
    protein_columns: Optional[List[str]] = None,
) -> Any:
    """
    Visualize train/val split distribution.
    
    Args:
        adata: AnnData object
        train_mask: Boolean mask for training samples
        val_mask: Boolean mask for validation samples
        row_col: Column name for row coordinates
        col_col: Column name for column coordinates
        protein_columns: Optional list of protein column names for coloring
        
    Returns:
        matplotlib figure
    """
    import matplotlib.pyplot as plt
    
    rows = adata.obs[row_col].values
    cols = adata.obs[col_col].values
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=150)
    
    if protein_columns and len(protein_columns) > 0:
        protein_values = adata.obs[protein_columns[0]].values
        vmin, vmax = protein_values.min(), protein_values.max()
        cmap = 'viridis'
    else:
        protein_values, vmin, vmax, cmap = None, None, None, 'gray'
    
    # Train
    ax = axes[0]
    if protein_values is not None:
        scatter = ax.scatter(
            cols[train_mask], rows[train_mask], 
            c=protein_values[train_mask], cmap=cmap, 
            s=2, alpha=0.7, edgecolors='none', vmin=vmin, vmax=vmax
        )
        plt.colorbar(scatter, ax=ax, label='Expression')
    else:
        ax.scatter(cols[train_mask], rows[train_mask], c='blue', s=2, alpha=0.7, edgecolors='none')
    ax.set_title(f'Train Set ({train_mask.sum()} spots)')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    
    # Val
    ax = axes[1]
    if protein_values is not None:
        scatter = ax.scatter(
            cols[val_mask], rows[val_mask], 
            c=protein_values[val_mask], cmap=cmap, 
            s=2, alpha=0.7, edgecolors='none', vmin=vmin, vmax=vmax
        )
        plt.colorbar(scatter, ax=ax, label='Expression')
    else:
        ax.scatter(cols[val_mask], rows[val_mask], c='red', s=2, alpha=0.7, edgecolors='none')
    ax.set_title(f'Validation Set ({val_mask.sum()} spots)')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    
    plt.tight_layout()
    return fig


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists, create if not."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_dense(row) -> np.ndarray:
    """Convert sparse row to dense array."""
    if sparse.issparse(row):
        return row.toarray().ravel()
    return np.asarray(row).ravel()


def extract_gene_ids(adata: sc.AnnData) -> list[str]:
    """Extract gene ids for tokenization, falling back to var names when needed."""
    if "gene_ids" in adata.var.columns:
        return adata.var["gene_ids"].astype(str).tolist()
    return adata.var_names.astype(str).tolist()


def ensure_list(value: str | Path | Sequence[str] | Sequence[Path] | None) -> list[str]:
    """Normalize a path-like value into a list of strings."""
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


def intersect_ordered_items(reference_items: Sequence[str], other_groups: Sequence[Sequence[str]]) -> list[str]:
    """Intersect multiple ordered collections while preserving the reference order."""
    common = {str(item) for item in reference_items}
    for group in other_groups:
        common &= {str(item) for item in group}
    return [str(item) for item in reference_items if str(item) in common]


def compute_highly_variable_gene_names(adata: sc.AnnData, n_hvg: int) -> list[str]:
    """Compute HVG gene names for a single dataset."""
    adata_processed = adata.copy()
    sc.pp.normalize_total(adata_processed, target_sum=1e4)
    sc.pp.log1p(adata_processed)
    sc.pp.highly_variable_genes(adata_processed, n_top_genes=n_hvg, flavor="seurat_v3")
    highly_variable = adata_processed.var["highly_variable"].to_numpy()
    return list(adata_processed.var_names[highly_variable].astype(str))


def collect_shared_hvg_names(adatas: Sequence[sc.AnnData], n_hvg: int) -> list[str]:
    """Compute HVGs per dataset and keep only the shared genes."""
    if len(adatas) == 0:
        raise ValueError("adatas must contain at least one dataset")

    hvg_lists = [compute_highly_variable_gene_names(adata, n_hvg) for adata in adatas]
    shared_gene_names = intersect_ordered_items(hvg_lists[0], hvg_lists[1:])
    if len(shared_gene_names) == 0:
        raise ValueError("No shared HVGs found across the provided datasets")
    return shared_gene_names


def collect_shared_protein_columns(
    adatas: Sequence[sc.AnnData],
    protein_list: Optional[Sequence[str]] = None,
) -> list[str]:
    """Keep only protein columns shared by every dataset."""
    if len(adatas) == 0:
        raise ValueError("adatas must contain at least one dataset")

    from preprocess.protein_preprocessor import ProteinPreprocessor

    if protein_list is not None:
        reference = [str(protein) for protein in protein_list]
        protein_groups = [[protein for protein in reference if protein in adata.obs.columns] for adata in adatas]
    else:
        protein_groups = [ProteinPreprocessor.detect_protein_columns(adata) for adata in adatas]
        reference = protein_groups[0]

    shared_proteins = intersect_ordered_items(reference, protein_groups[1:])
    if len(shared_proteins) == 0:
        raise ValueError("No shared protein columns found across the provided datasets")
    return shared_proteins


def align_adata_to_gene_order(adata: sc.AnnData, gene_names: Sequence[str]) -> sc.AnnData:
    """Align AnnData columns to a target gene order."""
    target_genes = pd.Index([str(gene) for gene in gene_names])
    current_genes = adata.var_names.astype(str)
    indexer = current_genes.get_indexer(target_genes)

    if np.all(indexer >= 0):
        return adata[:, target_genes].copy()

    missing_genes = target_genes[indexer < 0]
    preview = ", ".join(missing_genes[:10])
    raise ValueError(
        "Gene alignment failed because the target gene set is not fully present in the input AnnData. "
        f"Missing {len(missing_genes)} genes. First missing genes: {preview}"
    )


def preprocess_rna_data(
    adata: sc.AnnData,
    n_hvg: Optional[int] = None,
    highly_variable: Optional[pd.Series] = None,
    selected_gene_names: Optional[Sequence[str]] = None,
) -> Tuple[sc.AnnData, pd.Series]:
    """
    Preprocess RNA data: normalize_total, log1p, and select the final gene set.
    
    Args:
        adata: AnnData object with RNA data
        n_hvg: Number of highly variable genes to select when no fixed gene set is provided
        highly_variable: Pre-computed highly variable gene mask (legacy input)
        selected_gene_names: Optional fixed gene order to keep in the processed output
    
    Returns:
        Tuple of (processed AnnData, highly_variable gene mask used internally)
    """
    # Create copy to avoid modifying original
    adata_processed = adata.copy()
    
    # 1. Normalize total to 1e4
    sc.pp.normalize_total(adata_processed, target_sum=1e4)
    
    # 2. Log1p transform
    sc.pp.log1p(adata_processed)
    
    # 3. Determine the fixed gene set for the processed output
    if selected_gene_names is not None:
        selected_gene_names = [str(gene) for gene in selected_gene_names]
        highly_variable = pd.Series(True, index=pd.Index(selected_gene_names), name="highly_variable")
    elif highly_variable is not None:
        selected_gene_names = list(highly_variable[highly_variable].index.astype(str))
    else:
        if n_hvg is None:
            raise ValueError("n_hvg must be provided when selected_gene_names and highly_variable are both None")
        sc.pp.highly_variable_genes(adata_processed, n_top_genes=n_hvg, flavor='seurat_v3')
        highly_variable = adata_processed.var['highly_variable']
        selected_gene_names = list(adata_processed.var_names[highly_variable.to_numpy()])

    if selected_gene_names is None:
        raise ValueError("selected_gene_names could not be determined for RNA preprocessing")

    # 4. Keep only selected genes in a stable order
    adata_processed = align_adata_to_gene_order(adata_processed, selected_gene_names)
    adata_processed.var["highly_variable"] = True
    
    return adata_processed, highly_variable


def prepare_loaded_combined_adata(
    adata_original: sc.AnnData,
    protein_list: Optional[List[str]] = None,
    n_hvg: Optional[int] = None,
    highly_variable: Optional[pd.Series] = None,
    protein_preprocessor: Optional["ProteinPreprocessor"] = None,
    selected_gene_names: Optional[Sequence[str]] = None,
) -> Tuple[sc.AnnData, sc.AnnData, List[str], List[str], "ProteinPreprocessor"]:
    """Preprocess a loaded AnnData object for training or evaluation."""
    from preprocess.protein_preprocessor import ProteinPreprocessor

    if protein_preprocessor is None:
        LOGGER.info("Creating and fitting ProteinPreprocessor...")
        protein_preprocessor = ProteinPreprocessor(protein_list=protein_list)
        protein_preprocessor.fit_transform(adata_original, inplace=True)
    else:
        LOGGER.info("Using pre-fitted ProteinPreprocessor...")
        protein_preprocessor.transform(adata_original, inplace=True)

    protein_cols = protein_preprocessor.protein_list
    LOGGER.info("Using %d proteins: %s...", len(protein_cols), protein_cols)

    adata_processed, _ = preprocess_rna_data(
        adata_original,
        n_hvg=n_hvg,
        highly_variable=highly_variable,
        selected_gene_names=selected_gene_names,
    )
    gene_names = list(adata_processed.var_names.astype(str))
    adata_processed.obs[protein_cols] = adata_original.obs[protein_cols].values
    return adata_original, adata_processed, protein_cols, gene_names, protein_preprocessor


def load_from_combined_h5ad(
    h5ad_path: Path,
    protein_list: Optional[List[str]] = None,
    n_hvg: Optional[int] = None,
    highly_variable: Optional[pd.Series] = None,
    protein_preprocessor: Optional["ProteinPreprocessor"] = None,
    selected_gene_names: Optional[Sequence[str]] = None,
) -> Tuple[sc.AnnData, sc.AnnData, List[str], List[str], "ProteinPreprocessor"]:
    """
    Load combined h5ad file containing both RNA and protein data.
    
    The h5ad file should have:
    - adata.X: RNA expression matrix
    - adata.obs: Contains raw protein counts in columns
    
    Args:
        h5ad_path: Path to combined h5ad file
        protein_list: List of protein column names to extract. 
                      If None, will be auto-detected from adata.obs.
        n_hvg: Number of highly variable genes (for training)
        highly_variable: Pre-computed highly variable gene mask (legacy input for validation/test)
        protein_preprocessor: Pre-fitted ProteinPreprocessor (for validation/test).
                              If None, a new one will be created and fitted.
        selected_gene_names: Optional fixed gene order for the processed RNA output.
    
    Returns:
        Tuple of:
            - adata_original: Original AnnData (for scConcept branch)
            - adata_processed: Processed AnnData with selected genes (for LSTM branch)
            - protein_cols: List of protein column names
            - gene_names: Final gene names kept in the processed output
            - protein_preprocessor: Fitted ProteinPreprocessor instance
    """
    LOGGER.info("Loading combined h5ad: %s", h5ad_path)
    adata_original = sc.read_h5ad(h5ad_path)
    LOGGER.info("AnnData shape: %s", adata_original.shape)
    (
        adata_original,
        adata_processed,
        protein_cols,
        gene_names,
        protein_preprocessor,
    ) = prepare_loaded_combined_adata(
        adata_original=adata_original,
        protein_list=protein_list,
        n_hvg=n_hvg,
        highly_variable=highly_variable,
        protein_preprocessor=protein_preprocessor,
        selected_gene_names=selected_gene_names,
    )

    LOGGER.info(
        "Preprocessed RNA data: %d genes -> %d selected genes",
        adata_original.n_vars,
        adata_processed.n_vars,
    )
    return adata_original, adata_processed, protein_cols, gene_names, protein_preprocessor


def load_and_augment(
    rna_path: Path,
    protein_csv: Path,
    n_hvg: Optional[int] = None,
    highly_variable: Optional[pd.Series] = None,
) -> Tuple[sc.AnnData, sc.AnnData, List[str], pd.Series]:
    """
    Load RNA and protein data, augment AnnData with protein columns.
    
    NOTE: This function is deprecated. Use load_from_combined_h5ad instead.
    
    Args:
        rna_path: Path to RNA h5ad file
        protein_csv: Path to protein expression CSV file
        n_hvg: Number of highly variable genes
        highly_variable: Pre-computed highly variable gene mask
    
    Returns:
        Tuple of (original AnnData, processed AnnData, protein column names, highly_variable mask)
    """
    LOGGER.warning("load_and_augment is deprecated. Use load_from_combined_h5ad instead.")
    
    LOGGER.info("Loading RNA AnnData: %s", rna_path)
    adata_original = sc.read_h5ad(rna_path)

    LOGGER.info("Loading protein expression CSV: %s", protein_csv)
    protein_df = pd.read_csv(protein_csv, index_col=0)
    LOGGER.info("Protein table shape: %s", protein_df.shape)

    missing = adata_original.obs_names.difference(protein_df.index)
    if len(missing) > 0:
        raise ValueError(
            "Protein table is missing %d cells/spots present in AnnData." % len(missing)
        )

    protein_df = protein_df.loc[adata_original.obs_names]
    protein_cols = [str(col) for col in protein_df.columns]

    adata_original.obs[protein_cols] = protein_df.to_numpy(dtype=np.float32)

    LOGGER.info("Augmented AnnData with %d protein columns", len(protein_cols))
    
    # Preprocess for LSTM branch
    adata_processed, highly_variable = preprocess_rna_data(
        adata_original,
        n_hvg=n_hvg,
        highly_variable=highly_variable,
    )
    
    LOGGER.info(
        "Preprocessed RNA data: %d genes -> %d highly variable genes",
        adata_original.n_vars,
        adata_processed.n_vars,
    )
    
    adata_processed.obs[protein_cols] = adata_original.obs[protein_cols].values
    
    return adata_original, adata_processed, protein_cols, highly_variable


def split_adata(
    adata: sc.AnnData,
    row_col: str = "array_row",
    col_col: str = "array_col",
    val_ratio: float = 0.2,
    random_seed: int = 42,
    num_val_patches: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split data using multi-patch distributed sampling.
    
    Args:
        adata: AnnData object
        row_col: Column name for row coordinates
        col_col: Column name for column coordinates
        val_ratio: Validation ratio
        random_seed: Random seed for splitting
        num_val_patches: Number of validation patches (auto-determined if None)
        min_positive_ratio: Minimum positive ratio (unused currently)
        protein_quantile_threshold: Protein quantile threshold (unused currently)
        protein_columns: Protein column names (unused currently)
    
    Returns:
        Tuple of (train_mask, val_mask) boolean arrays
    """
    if row_col not in adata.obs.columns:
        raise KeyError(f"Column '{row_col}' not in adata.obs")
    if col_col not in adata.obs.columns:
        raise KeyError(f"Column '{col_col}' not in adata.obs")
    
    rows = adata.obs[row_col].values
    cols = adata.obs[col_col].values
    
    min_row, max_row = rows.min(), rows.max()
    min_col, max_col = cols.min(), cols.max()
    
    row_range = max_row - min_row
    col_range = max_col - min_col
    
    if val_ratio <= 0 or val_ratio >= 1:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")

    # If not specified, auto-determine patches
    if num_val_patches is None:
        num_val_patches = int(row_range * col_range * val_ratio)
    
    grid_row_size = int(row_range * val_ratio)
    grid_col_size = int(col_range * val_ratio)
    if grid_row_size == 0: 
        grid_row_size = 1
    if grid_col_size == 0: 
        grid_col_size = 1
    
    row_grid_num = int(row_range / grid_row_size)
    col_grid_num = int(col_range / grid_col_size)
    
    np.random.seed(random_seed)
    val_mask_grid = np.zeros((int(row_range)+1, int(col_range)+1), dtype=bool)
    
    # Simple grid based selection
    for i in range(row_grid_num):
        j = np.random.randint(0, col_grid_num) if col_grid_num > 0 else 0
        top_left_row = i * grid_row_size
        top_left_col = j * grid_col_size
        bottom_right_row = top_left_row + grid_row_size
        bottom_right_col = top_left_col + grid_col_size
        val_mask_grid[top_left_row:bottom_right_row, top_left_col:bottom_right_col] = True

    mask_val = np.zeros(len(adata), dtype=bool)
    for i in range(len(adata)):
        row = int(rows[i] - min_row)
        col = int(cols[i] - min_col)
        if row < val_mask_grid.shape[0] and col < val_mask_grid.shape[1]:
            if val_mask_grid[row, col]:
                mask_val[i] = True
    
    mask_train = ~mask_val
    
    LOGGER.info(
        "Train: %d spots (%.2f%%), Val: %d spots (%.2f%%)",
        int(mask_train.sum()),
        100.0 * mask_train.sum() / len(mask_train),
        int(mask_val.sum()),
        100.0 * mask_val.sum() / len(mask_val),
    )
    
    if mask_train.sum() == 0 or mask_val.sum() == 0:
        raise ValueError("Empty train or validation split; adjust val_ratio or random_seed")
    
    return mask_train, mask_val


def split_adata_by_obs(
    adata: sc.AnnData,
    split_col: str = "split",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select rows using the existing Train, Validation, and Test labels.

    Args:
        adata (sc.AnnData): Expression data with split labels in obs.
        split_col (str): Observation column containing the three split labels.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Boolean row masks for the
        training, validation, and test sets, in that order.
    """
    split_values = adata.obs[split_col].astype(str).to_numpy()  # Read labels in observation order.
    train_mask = split_values == "Train"  # Select the designated training rows.
    val_mask = split_values == "Validation"  # Select the designated validation rows.
    test_mask = split_values == "Test"  # Select the designated test rows.
    # Report the sample counts used by the datamodule.
    LOGGER.info(
        "obs split (%s): Train=%d, Validation=%d, Test=%d",
        split_col,
        int(train_mask.sum()),
        int(val_mask.sum()),
        int(test_mask.sum()),
    )
    return train_mask, val_mask, test_mask  # Preserve the train/validation/test ordering.


# Fixed seed shared across all outer splits for nested train-region sampling.
TRAIN_SAMPLE_RANDOM_SEED: int = 42


def sample_nested_train_region_mask(
    adata: sc.AnnData,
    sample_ratio: float,
    row_col: str = "array_row",
    col_col: str = "array_col",
    random_seed: int = TRAIN_SAMPLE_RANDOM_SEED,
    grid_size: int = 5,
) -> np.ndarray:
    """
    Sample a nested spatial train region by shuffled block prefix.

    Blocks are shuffled once with ``random_seed``. Taking a longer prefix yields a
    larger region, so separately calling this with ratios in
    {0.05, 0.1, 0.25, 0.5, 1.0} produces 5% ⊆ 10% ⊆ 25% ⊆ 50% ⊆ 100%.
    """
    n_obs = adata.n_obs
    if sample_ratio == 1.0:
        return np.ones(n_obs, dtype=bool)

    rows = adata.obs[row_col].to_numpy()
    cols = adata.obs[col_col].to_numpy()
    min_row = float(rows.min())
    max_row = float(rows.max())
    min_col = float(cols.min())
    max_col = float(cols.max())
    row_range = max_row - min_row + 1.0
    col_range = max_col - min_col + 1.0
    block_row_size = row_range / grid_size
    block_col_size = col_range / grid_size

    block_rows = np.minimum(((rows - min_row) / block_row_size).astype(int), grid_size - 1)
    block_cols = np.minimum(((cols - min_col) / block_col_size).astype(int), grid_size - 1)
    block_ids = block_rows * grid_size + block_cols

    unique_blocks = np.unique(block_ids)
    rng = np.random.default_rng(random_seed)
    shuffled_blocks = rng.permutation(unique_blocks)

    target = max(1, int(round(n_obs * sample_ratio)))
    selected_blocks: set[int] = set()
    selected_count = 0
    for block_id in shuffled_blocks:
        selected_blocks.add(int(block_id))
        selected_count += int((block_ids == block_id).sum())
        if selected_count >= target:
            break

    mask = np.isin(block_ids, list(selected_blocks))
    LOGGER.info(
        "Train sample ratio=%.2f: %d/%d spots (%.2f%%) from %d/%d blocks",
        sample_ratio,
        int(mask.sum()),
        n_obs,
        100.0 * mask.sum() / n_obs,
        len(selected_blocks),
        len(unique_blocks),
    )
    return mask
