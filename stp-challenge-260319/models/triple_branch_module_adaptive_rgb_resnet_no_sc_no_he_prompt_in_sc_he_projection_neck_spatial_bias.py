"""Quantitative RNA + HE variant of the spatial-bias HE-neck model."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from losses.alignment_loss import compute_pairwise_alignment_loss
from models.registry import register
from models.triple_branch_module_adaptive_rgb_resnet_no_he_prompt_in_sc_he_projection_neck_spatial_bias import (
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias,
)


@register("ProteinTripleBranchModuleAdaptiveRGBResNetNoSCNoHEPromptInSCHEProjectionNeckSpatialBias")
class ProteinTripleBranchModuleAdaptiveRGBResNetNoSCNoHEPromptInSCHEProjectionNeckSpatialBias(
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias
):
    """Drop the scConcept branch and keep quantitative RNA plus the HE neck."""

    def _build_sc_aggregator(
        self,
        aggregation_method: str,
        dim_model: int,
    ) -> None:
        del aggregation_method, dim_model
        self.spot_attention = nn.Identity()

    def _build_fusion_layer(
        self,
        dim_model: int,
        use_triple_alignment: bool,
        alignment_proj_dim: int,
    ) -> None:
        self.fusion_layer = nn.Sequential(
            nn.Linear(dim_model * 2, dim_model),
            nn.LayerNorm(dim_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        if use_triple_alignment:
            self.alignment_proj_lstm_branch = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )
            self.alignment_proj_he_branch = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_branch_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, None, torch.Tensor, torch.Tensor]:
        """Fuse quantitative RNA and HE features, then predict proteins."""
        lstm_branch_features = self._encode_lstm_branch(batch)
        he_branch_features = self._encode_he_branch(batch)
        fused = self._fuse_branch_features(None, lstm_branch_features, he_branch_features)
        protein_pred = self._predict_proteins(fused)
        if return_branch_features:
            return protein_pred, None, lstm_branch_features, he_branch_features
        return protein_pred

    def _fuse_branch_features(
        self,
        sc_branch_features: torch.Tensor | None,
        lstm_branch_features: torch.Tensor,
        he_branch_features: torch.Tensor,
    ) -> torch.Tensor:
        del sc_branch_features
        combined = torch.cat([lstm_branch_features, he_branch_features], dim=-1)
        return self.fusion_layer(combined)

    def _compute_alignment_loss(
        self,
        sc_branch_features: torch.Tensor | None,
        lstm_branch_features: torch.Tensor | None,
        he_branch_features: torch.Tensor | None,
    ) -> torch.Tensor | None:
        del sc_branch_features
        if (
            not self.use_triple_alignment
            or lstm_branch_features is None
            or he_branch_features is None
        ):
            return None
        lstm_branch_proj = self.alignment_proj_lstm_branch(lstm_branch_features)
        he_branch_proj = self.alignment_proj_he_branch(he_branch_features)
        return compute_pairwise_alignment_loss(
            lstm_branch_proj,
            he_branch_proj,
            loss_type=self.alignment_loss_type,
            temperature=self.alignment_temperature,
        )

    def _build_optimizer_param_groups(self) -> list[dict[str, object]]:
        """Skip the unused scConcept backbone."""
        groups: list[dict[str, object]] = []
        for module_name, module in self.named_children():
            if module_name == "base_model":
                continue
            self._append_optimizer_group(groups, module, lr=self.lr)
        return groups

    def _get_variant_hparams(self) -> dict[str, object]:
        hparams = super()._get_variant_hparams()
        hparams.pop("sc_attention_bias_mode", None)
        hparams.pop("sc_attention_bias_eps", None)
        hparams.pop("sc_attention_bias_spatial_only", None)
        hparams["no_sc_branch"] = True
        return hparams
