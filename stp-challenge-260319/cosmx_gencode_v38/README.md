# CosMx GENCODE v38 Mapping

This directory maps CosMx gene symbols to GENCODE v38 Ensembl IDs and generates H5AD files for scConcept Corpus-30M.

## Datasets

Place the full-gene breast file and Antonio FOV files in inputs/. Run [prepare_cosmx_gene_intersection.ipynb](../prepare_cosmx_gene_intersection.ipynb) from the parent stp-challenge-260319/ directory to generate the breast b1 gene-intersection H5AD. Then map:

- CosMx_Human_Breast_FFPE/: Breast b1 gene-intersection H5AD containing 147,846 cells.
- CosMx_Antonio_h5ad/: All 91 FOVs from samples a2, b1, b7, and gbm58, containing 247,769 cells in total.

A total of 92 H5AD files are mapped.

## Mapping rules

1. Match gene symbols in the original var_names to GENCODE v38 using exact, case-sensitive names.
2. Remove _ENSG... suffixes added by CELLxGENE to duplicate names. If a symbol still maps to multiple IDs, mark it as ambiguous without selecting by model membership.
3. Write genes to the new H5AD only when they have a unique v38 Ensembl ID present in the scConcept vocabulary. Model IDs have no version suffix.
4. Use original v38 names without adding current HGNC aliases, previous names, or project-specific reference mappings.

| Input | Original genes | Genes in output H5AD |
|---|---:|---:|
| Breast b1 intersection | 977 | 971 |
| Each Antonio FOV | 977 | 971 |

Six genes from the common panel are excluded: IGHA1, IGHD, IGHG1, IGHM, IGKC, and RGS5. RGS5 has multiple same-name IDs in v38; the unique IDs of the other five genes are absent from the model vocabulary. Candidates are listed in the official annotation table under references/.

## Outputs and loading

- outputs/: New H5AD files retain the original sample and FOV directory structure, with the suffix _gencode_v38_scconcept.h5ad.

The new H5AD uses Ensembl IDs as var_names. var contains gene_symbol (original gene name) and gene_ids (Ensembl ID). Cell coordinates, proteins, sample information, and FOV information are retained.

All cells, ordering, counts, protein values, coordinates, and labels are preserved. Only genes failing the mapping criteria are excluded; no normalization or cell filtering is performed.


Official scConcept reads var_names by default, so the new AnnData can be passed directly; gene_id_column='gene_ids' can also be specified. This project's loader automatically reads var['gene_ids']. Antonio cell metadata includes nullable strings, and the new files retain the existing AnnData 0.11 format.

## Rerunning

```bash
conda activate scconcept
python stp-challenge-260319/cosmx_gencode_v38/map_cosmx_gencode_v38.py
```

The script generates output H5AD files in this directory and prints processing results to the terminal. It requires anndata, pandas, and NumPy in the scconcept environment.

## Fixed references

- Human GENCODE v38 table: references/gencode_v38_human_cellxgene.csv.gz, from the [CELLxGENE annotation table at a fixed commit](https://github.com/chanzuckerberg/single-cell-curation/blob/8ae36ef3fb5a826511dc657d1b8c6d4a772d32e8/cellxgene_schema_cli/cellxgene_schema/ontology_files/genes_homo_sapiens.csv.gz). The [gene_info.yml at the same commit](https://github.com/chanzuckerberg/single-cell-curation/blob/8ae36ef3fb5a826511dc657d1b8c6d4a772d32e8/cellxgene_schema_cli/cellxgene_schema/ontology_files/gene_info.yml) specifies human version 38.
- scConcept model vocabulary: references/pc_gene_token_mapping.pkl, from stp-challenge-260319/cache/Corpus-30M/pc_gene_token_mapping.pkl, containing 19,331 genes and two special tokens.
