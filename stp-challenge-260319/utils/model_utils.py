import logging
from types import MethodType

import torch

from concept.modules.bert_padding import pad_input as _pad_input, unpad_input as _unpad_input

LOGGER = logging.getLogger(__name__)


def patch_scConcept_encode(concept_model):
    """
    Patch scConcept model's _encode method to handle HE feature tokens.
    
    When HE features are provided (via _he_features_for_encode attribute),
    uses the HE-aware encoding. Otherwise falls back to original encoding.
    
    Args:
        concept_model: scConcept model instance to patch
    
    Returns:
        Patched model (same instance)
    """
    def _run_transformer_encoder(self, total_embs, cu_seqlens, max_seqlen):
        if not self.flash_attention:
            return self.transformer_encoder(
                total_embs,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )

        if not total_embs.is_cuda:
            raise RuntimeError("scConcept flash_attention requires CUDA tensors.")

        first_param = next(self.transformer_encoder.parameters(), None)
        target_dtype = (
            first_param.dtype
            if first_param is not None and first_param.dtype in (torch.float16, torch.bfloat16)
            else torch.bfloat16
        )
        if total_embs.dtype != target_dtype:
            total_embs = total_embs.to(target_dtype)

        with torch.autocast(device_type="cuda", dtype=target_dtype):
            return self.transformer_encoder(
                total_embs,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )

    def _encode_without_he(self, tokens, values, src_key_padding_mask):
        batch_size, orig_seq_len = tokens.size()
        tokens_unpadded, indices, cu_seqlens, max_seqlen, seqlens = _unpad_input(
            tokens.unsqueeze(-1), ~src_key_padding_mask
        )
        tokens_unpadded = tokens_unpadded.squeeze(-1)
        seqlens = seqlens.tolist()
        
        # Encode gene tokens
        gene_embs = self._encode_gene_tokens(tokens_unpadded)
        
        if self.input_encoding == "rank_encoding":
            total_embs = self.positional_encoder(gene_embs, seqlens=seqlens)
        elif self.input_encoding == "value_encoding":
            values_unpadded, _, _, _, _ = _unpad_input(values.unsqueeze(-1), ~src_key_padding_mask)
            values_unpadded = values_unpadded.squeeze(-1)
            value_embs = self._encode_values(values_unpadded)
            total_embs = gene_embs + value_embs
        else:
            raise ValueError(f"Unsupported encoding: {self.input_encoding}")
            
        embs_jagged = _run_transformer_encoder(self, total_embs, cu_seqlens, max_seqlen)
        cell_embs_jagged = embs_jagged[cu_seqlens[:-1]]
        embs_padded = _pad_input(embs_jagged, indices, batch_size, orig_seq_len)
        cell_embs = embs_padded[:, 0, :]
        if cell_embs_jagged.dtype != cell_embs.dtype:
            cell_embs_jagged = cell_embs_jagged.to(cell_embs.dtype)
        assert torch.allclose(cell_embs_jagged, cell_embs)
        return embs_padded, cell_embs

    def _encode_with_he(self, tokens, values, src_key_padding_mask):
        batch_size, orig_seq_len = tokens.size()
        he_features_flat = getattr(self, '_he_features_for_encode')  # (total_spots, he_feature_dim)
        he_feature_projection = getattr(self, '_he_feature_projection')
        
        tokens_unpadded, indices, cu_seqlens, max_seqlen, seqlens = _unpad_input(
            tokens.unsqueeze(-1), ~src_key_padding_mask
        )
        tokens_unpadded = tokens_unpadded.squeeze(-1)
        seqlens = seqlens.tolist()
        
        # Encode gene tokens
        gene_embs = self._encode_gene_tokens(tokens_unpadded)
        
        # Handle HE feature token at position 1 (after CLS at position 0)
        # Reconstruct which positions are HE tokens
        # In the unpadded sequence, position 1 of each sequence is the HE token
        # We need to replace the embedding at position 1 with HE feature projection
        he_embs = he_feature_projection(he_features_flat)  # (total_spots, dim_model)
        
        # Find HE token positions: position 1 in each sequence (after CLS at position 0)
        # cu_seqlens gives cumulative lengths: [0, len1, len1+len2, ...]
        he_token_positions = []
        for i in range(len(cu_seqlens) - 1):
            seq_start = cu_seqlens[i]
            seq_len = seqlens[i]
            # Every sequence must have at least CLS and HE token
            assert seq_len > 1, f"Sequence {i} must have at least CLS and HE token, got length {seq_len}"
            he_token_positions.append(seq_start + 1)  # Position 1 in this sequence
        
        # Assert that we have HE features for every spot
        num_sequences = len(cu_seqlens) - 1
        assert len(he_embs) == num_sequences, (
            f"Number of HE feature embeddings ({len(he_embs)}) must match number of sequences ({num_sequences})"
        )
        assert len(he_token_positions) == num_sequences, (
            f"Number of HE token positions ({len(he_token_positions)}) must match number of sequences ({num_sequences})"
        )
        
        # Replace gene embeddings at HE token positions with HE feature embeddings
        # Use index_copy to preserve gradients (instead of in-place assignment)
        he_token_positions_tensor = torch.tensor(he_token_positions, dtype=torch.long, device=gene_embs.device)
        # Ensure he_embs has the same dtype as gene_embs for index_copy
        he_embs = he_embs.to(gene_embs.dtype)
        # index_copy(dim, index, source) copies elements from source to self at the specified indices
        # This preserves gradients unlike in-place assignment
        gene_embs = gene_embs.index_copy(0, he_token_positions_tensor, he_embs)
        
        if self.input_encoding == "rank_encoding":
            total_embs = self.positional_encoder(gene_embs, seqlens=seqlens)
        elif self.input_encoding == "value_encoding":
            values_unpadded, _, _, _, _ = _unpad_input(values.unsqueeze(-1), ~src_key_padding_mask)
            values_unpadded = values_unpadded.squeeze(-1)
            value_embs = self._encode_values(values_unpadded)
            total_embs = gene_embs + value_embs
        else:
            raise ValueError(f"Unsupported encoding: {self.input_encoding}")
            
        embs_jagged = _run_transformer_encoder(self, total_embs, cu_seqlens, max_seqlen)
        cell_embs_jagged = embs_jagged[cu_seqlens[:-1]]
        embs_padded = _pad_input(embs_jagged, indices, batch_size, orig_seq_len)
        cell_embs = embs_padded[:, 0, :]
        if cell_embs_jagged.dtype != cell_embs.dtype:
            cell_embs_jagged = cell_embs_jagged.to(cell_embs.dtype)
        return embs_padded, cell_embs

    def _encode_with_optional_he(self, tokens, values, src_key_padding_mask):
        has_he = hasattr(self, '_he_features_for_encode') and hasattr(self, '_he_feature_projection')
        encoder = _encode_with_he if has_he else _encode_without_he
        return encoder(self, tokens, values, src_key_padding_mask)
    
    concept_model._encode = MethodType(_encode_with_optional_he, concept_model)
    return concept_model

