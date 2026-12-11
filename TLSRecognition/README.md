# NSCLC TLS: Main Fig. 6b-e

Differential protein and RNA analysis, spatial CD8 visualization, Dice overlap,
and patient-level TLS classification for 14 NSCLC samples.

## Run

Open Jupyter with `TLSRecognition/` as the working directory:

```bash
cd TLSRecognition
LOPO_RETRAIN_MODELS=1 LOPO_RETRAIN_RNA_PCA=1 jupyter lab
```

Install `requirements.txt` in the notebook environment if needed. Execute the
notebooks directly in this order:

1. `Fig6b_protein.ipynb`
2. `Fig6b_rna_Fig6d.ipynb`
3. `Fig6c.ipynb`
4. `Fig6e.ipynb`

The RNA notebook reads the protein differential results from the first notebook.
Figures and tables are saved in `results/`.

| Panel | Notebook | SVG in `results/` |
| --- | --- | --- |
| 6b, protein | `Fig6b_protein.ipynb` | `tls_upregulated_predicted_proteins_lollipop.svg` |
| 6b, matched RNA | `Fig6b_rna_Fig6d.ipynb` | `tls_upregulated_protein_matched_rna_lollipop.svg` |
| 6c | `Fig6c.ipynb` | `cd8_rna_protein_tls_p01.svg` |
| 6d | `Fig6b_rna_Fig6d.ipynb` | `cd8a_plus_cd8b_rna_vs_predicted_cd8_protein_paired_dice_slopeplot.svg` |
| 6e | `Fig6e.ipynb` | `lopo_tls_non_tls_virtual_protein_vs_rna_pca44.svg` |

## Study Data And Methods

- `inputs/qc_spots_tls.h5ad`: 56,808 spots, 12,320 common QC genes, 14 patients;
  includes raw RNA counts, barcodes, spatial coordinates and TLS labels.
- `inputs/P01_spatial/`: P01 H&E image and Visium scaling factors.

[Workflow 6.1](../README.md#61-generate-predictions-and-prepare-annotations)
generates the 14 patients' protein predictions under `inputs/protein_predictions/`.
The classifier run generates `results/lopo_tls_non_tls_fold_metrics.csv` and
`results/lopo_rna_pca_fold_metrics.csv`; the final cells use these scores to
calculate bootstrap intervals and paired Wilcoxon tests and draw Fig. 6e.

Protein differential analysis uses within-spot `log1p` CLR. Matched RNA uses
patient-region mean CP10k followed by `log2(1 + mean CP10k)`, with BH correction
over all QC genes. Dice uses patient-specific Otsu masks. The P01 panel displays
raw predicted CD8 and `log1p(CP10k(CD8A) + CP10k(CD8B))` RNA. LOPO uses `log2(1 + prediction)` CLR and training-fold-only preprocessing.

## Retrain LOPO

The notebook reads the existing fold-score CSVs by default. To fit the
nested-LOPO predicted-protein and 44-component RNA-PCA classifiers, start Jupyter from
`TLSRecognition/` with both switches enabled, then run
`Fig6e.ipynb`:

```bash
LOPO_RETRAIN_MODELS=1 LOPO_RETRAIN_RNA_PCA=1 jupyter lab
```

This overwrites the local classifier fold-score CSVs and saves models under
`results/lopo_models/`. RNA PCA uses seven outer-fold workers by default;
set `LOPO_RNA_PCA_N_JOBS` to change that count.
