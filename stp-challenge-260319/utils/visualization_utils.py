"""Visualization utilities."""
import numpy as np
from typing import List, Optional, Any
import scanpy as sc


def visualize_val_distribution(
    adata: sc.AnnData,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    row_col: str = "array_row",
    col_col: str = "array_col",
    protein_columns: Optional[List[str]] = None,
) -> Any:
    """
    Visualize train/validation split distribution.
    
    Args:
        adata: AnnData object
        train_mask: Boolean mask for training set
        val_mask: Boolean mask for validation set
        row_col: Column name for row coordinates
        col_col: Column name for column coordinates
        protein_columns: Optional list of protein column names for coloring
    
    Returns:
        matplotlib Figure object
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
            c=protein_values[train_mask], cmap=cmap, s=2, alpha=0.7, 
            edgecolors='none', vmin=vmin, vmax=vmax
        )
        plt.colorbar(scatter, ax=ax, label='Expression')
    else:
        ax.scatter(cols[train_mask], rows[train_mask], c='blue', s=2, alpha=0.7, edgecolors='none')
    ax.set_title('Train Set')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    
    # Val
    ax = axes[1]
    if protein_values is not None:
        scatter = ax.scatter(
            cols[val_mask], rows[val_mask], 
            c=protein_values[val_mask], cmap=cmap, s=2, alpha=0.7, 
            edgecolors='none', vmin=vmin, vmax=vmax
        )
        plt.colorbar(scatter, ax=ax, label='Expression')
    else:
        ax.scatter(cols[val_mask], rows[val_mask], c='red', s=2, alpha=0.7, edgecolors='none')
    ax.set_title('Validation Set')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    
    return fig

