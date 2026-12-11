"""No-HE-prompt RGB-ResNet HE-neck variant with spatial-only sc attention bias."""
from __future__ import annotations

import torch

from models.registry import register
from models.triple_branch_module_adaptive_rgb_resnet_no_he_prompt_in_sc_he_projection_neck import (
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeck,
)


@register("ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias")
class ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias(
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeck
):
    """Add spatial-only attention bias to sc aggregation without feature similarity."""

    def _build_sc_attention_bias(
        self,
        cell_embs: torch.Tensor,
        sc_spatial_coords: torch.Tensor,
        sc_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a spatial-only attention bias for sc spot aggregation."""
        spot_valid = ~sc_mask.all(dim=-1)

        if sc_spatial_coords is None:
            raise ValueError("`sc_spatial_coords` is required by the sc attention bias.")
        coords = sc_spatial_coords.to(cell_embs.device, dtype=cell_embs.dtype)
        center_coords = coords[:, :1, :]
        distances = torch.linalg.norm(coords - center_coords, dim=-1)

        max_dist = distances.masked_fill(~spot_valid, 0.0).amax(dim=1, keepdim=True)
        max_dist = max_dist.clamp_min(self.sc_attention_bias_eps)
        bias = -(distances / max_dist)

        bias = bias.masked_fill(~spot_valid, -1e4)
        bias_3d = bias[:, None, :].to(dtype=cell_embs.dtype)
        attn_mask = bias_3d.repeat_interleave(self.spot_attention.num_heads, dim=0)
        key_padding_mask = ~spot_valid
        return attn_mask, key_padding_mask

    def _build_sc_attention_call_kwargs(
        self,
        cell_embs: torch.Tensor,
        sc_spatial_coords: torch.Tensor | None,
        sc_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | bool]:
        attn_mask, key_padding_mask = self._build_sc_attention_bias(
            cell_embs=cell_embs,
            sc_spatial_coords=sc_spatial_coords,
            sc_mask=sc_mask,
        )
        return {
            "attn_mask": attn_mask,
            "key_padding_mask": key_padding_mask,
            "need_weights": False,
        }

    def _get_variant_hparams(self) -> dict[str, object]:
        hparams = super()._get_variant_hparams()
        hparams["sc_attention_bias_mode"] = "dist_only"
        hparams["sc_attention_bias_spatial_only"] = True
        return hparams
