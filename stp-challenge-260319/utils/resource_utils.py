"""Resource building utilities."""
import scanpy as sc
from datasets.utils import TokenizerResources
from concept.scConcept import scConcept
from utils.data_utils import extract_gene_ids


def build_resources(concept: scConcept, adata: sc.AnnData) -> TokenizerResources:
    """
    Build tokenizer resources from scConcept and AnnData.
    
    Args:
        concept: scConcept instance
        adata: AnnData object with gene_ids in var
    
    Returns:
        TokenizerResources dataclass instance
    """
    gene_ids = extract_gene_ids(adata)
    tokenizer = concept.tokenizer
    pad_token_id = tokenizer.gene_mapping['<pad>']
    cls_token_id = tokenizer.gene_mapping['<cls>']
    return TokenizerResources(tokenizer, pad_token_id, cls_token_id, gene_ids)

