"""Map breast and Antonio CosMx data with fixed GENCODE v38 annotations and generate model input H5AD files."""

from pathlib import Path  # Resolve all inputs and outputs within the script directory.
import anndata as ad  # Read, subset genes, and save H5AD files.
import numpy as np  # Construct mapping statuses and gene selection indices.
import pandas as pd  # Process official annotations and per-gene mapping tables.

ad.settings.allow_write_nullable_strings = True  # Preserve nullable string cell fields from Antonio inputs using their existing AnnData 0.11 storage format.
ROOT = Path(__file__).resolve().parent  # Resolve paths independently of the current working directory.
ANNOTATION = ROOT / 'references/gencode_v38_human_cellxgene.csv.gz'  # Use the GENCODE v38 human table used by CELLxGENE in 2023.
VOCABULARY = ROOT / 'references/pc_gene_token_mapping.pkl'  # Use the original vocabulary of the project's Corpus-30M checkpoint.


def build_mapping(paths: list[Path], vocab: dict) -> pd.DataFrame:
    """Accept paths (list[Path], local raw H5AD files) and vocab (dict, model ID to token); return a DataFrame with one row per input symbol, accepting unique same-name v38 IDs and recording model availability."""
    gene_symbols = set()  # Collect input genes to avoid duplicate mappings.
    for path in paths:  # Collect gene names from all raw files.
        source = ad.read_h5ad(path, backed='r')  # Read only the current file's metadata.
        gene_symbols.update(source.var_names.astype(str))  # Include all gene symbols from this file.
        source.file.close()  # Close the metadata file handle.
    annotation = pd.read_csv(ANNOTATION, header=None, names=['gene_id', 'gene_symbol', 'version', 'length'], dtype=str)  # Read the fixed-version official four-column annotation table.
    annotation['gene_symbol'] = [name.removesuffix('_' + gene_id) for name, gene_id in zip(annotation['gene_symbol'], annotation['gene_id'])]  # Remove ID suffixes added by CELLxGENE to duplicated names while retaining ambiguous candidates.
    symbol_ids = annotation.groupby('gene_symbol')['gene_id'].agg(lambda ids: tuple(sorted(set(ids))))  # Retain all Ensembl IDs for each symbol without using model membership to resolve ambiguity.
    mapping = pd.DataFrame({'gene_symbol': sorted(gene_symbols)})  # Build a mapping table covering all inputs with one row per symbol.
    candidates = mapping['gene_symbol'].map(symbol_ids).map(lambda ids: ids if isinstance(ids, tuple) else ())  # Record empty candidates for symbols absent from v38.
    candidate_counts = candidates.map(len)  # Distinguish absent symbols, unique matches, and names with multiple IDs.
    mapping['gene_ids'] = candidates.map(lambda ids: ids[0] if len(ids) == 1 else '')  # Assign canonical Ensembl IDs only to symbols with a unique same-name match.
    mapping['status'] = np.select([candidate_counts.eq(0), candidate_counts.gt(1), ~mapping['gene_ids'].isin(vocab)], ['not_in_gencode_v38', 'ambiguous_gencode_v38_symbol', 'outside_scconcept_vocabulary'], default='retained')  # Determine availability from vocabulary membership and record inclusion or exclusion reasons.
    return mapping.set_index('gene_symbol', drop=False)  # Return a symbol-indexed table for selection in each H5AD's original order.


def map_file(path: Path, mapping: pd.DataFrame) -> None:
    """Accept path (Path, one raw H5AD) and mapping (DataFrame, complete mappings); return None. Filter and rename genes, save the new H5AD, and print processing results."""
    relative = path.relative_to(ROOT / 'inputs')  # Preserve the original sample and FOV directory structure.
    source = ad.read_h5ad(path)  # Load the current input into memory, preserving expression and all metadata.
    selected_mapping = mapping.loc[source.var_names.astype(str)].copy()  # Select mappings in the expression matrix's gene order.
    keep = selected_mapping['status'].eq('retained').to_numpy()  # Keep genes with a unique v38 ID present in the model vocabulary.
    selected_mapping = selected_mapping.iloc[np.flatnonzero(keep)]  # Retain final mapping records in the same order.
    result = source[:, keep].copy()  # Subset genes while preserving cells, counts, proteins, and coordinates.
    result.var = pd.DataFrame({'gene_symbol': selected_mapping['gene_symbol'].to_numpy(), 'gene_ids': selected_mapping['gene_ids'].to_numpy()}, index=pd.Index(selected_mapping['gene_ids'].to_numpy(), name='gene_id'))  # Keep original symbols and model Ensembl IDs in var, using IDs as the index.
    output = ROOT / 'outputs' / relative.parent / (relative.stem + '_gencode_v38_scconcept.h5ad')  # Use a separate output directory and descriptive filenames.
    output.parent.mkdir(parents=True, exist_ok=True)  # Create the sample's output directory.
    result.write_h5ad(output, compression='gzip')  # Save a compressed H5AD with raw counts and no normalization.
    print(f'{relative}: {source.n_obs} cells, {source.n_vars} -> {result.n_vars} genes', flush=True)  # Print processing results for this file.


def main() -> None:
    """Accept no parameters and return None. Process the breast gene intersection and all Antonio FOVs, saving mapped H5AD files."""
    paths = sorted(path for path in (ROOT / 'inputs').rglob('*.h5ad') if path.name != 'CosMx_Human_Breast_FFPE.h5ad')  # Select the breast gene intersection and all Antonio FOVs.
    vocab = dict(pd.read_pickle(VOCABULARY))  # Load the checkpoint's original ID-to-token mapping.
    mapping = build_mapping(paths, vocab)  # Build a complete gene mapping table before converting data.
    for path in paths:  # Process one file at a time.
        map_file(path, mapping)  # Save the mapped result for this file.
    print(f'Completed: {len(paths)} files.', flush=True)  # Report the completion count in the terminal.


if __name__ == '__main__':  # Run the workflow when the script is executed directly.
    main()  # Generate mapped H5AD files.
