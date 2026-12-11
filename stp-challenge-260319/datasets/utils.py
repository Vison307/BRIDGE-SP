"""Dataset utilities."""
from dataclasses import dataclass
from typing import Sequence


@dataclass
class TokenizerResources:
    """Resources for tokenization."""
    tokenizer: object
    pad_token_id: int
    cls_token_id: int
    gene_ids: Sequence[str]

