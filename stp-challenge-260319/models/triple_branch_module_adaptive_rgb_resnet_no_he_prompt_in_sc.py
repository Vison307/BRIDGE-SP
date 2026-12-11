"""Adaptive RGB-ResNet module variant without HE prompt injection into the sc branch."""
from __future__ import annotations

import torch

from models.triple_branch_module_adaptive_rgb_resnet import (
    ProteinTripleBranchModuleAdaptiveRGBResNet,
)


class ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSC(
    ProteinTripleBranchModuleAdaptiveRGBResNet
):
    """Keeps the full model but removes HE prompt injection from the scConcept input."""

    def _encode_sc_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor:
        """Encode the sc branch without injecting HE prompt tokens."""
        sc_tokens = batch["sc_tokens"]
        sc_values = batch["sc_values"]
        if sc_tokens is None or sc_values is None:
            raise ValueError("`sc_tokens` and `sc_values` are required by the sc branch.")

        batch_size, num_sc_spots, max_genes = sc_tokens.shape
        tokens_flat = sc_tokens.view(-1, max_genes)
        values_flat = sc_values.view(-1, max_genes)

        batch_flat = {"tokens": tokens_flat, "values": values_flat}
        batch_flat = self.base_model.add_cls_token(batch_flat)
        padding_mask = batch_flat["tokens"] == self.base_model.PAD_TOKEN_ID
        _, _, cell_embs_flat = self.base_model(
            batch_flat["tokens"],
            batch_flat["values"],
            src_key_padding_mask=padding_mask,
        )
        return cell_embs_flat.view(batch_size, num_sc_spots, -1)
