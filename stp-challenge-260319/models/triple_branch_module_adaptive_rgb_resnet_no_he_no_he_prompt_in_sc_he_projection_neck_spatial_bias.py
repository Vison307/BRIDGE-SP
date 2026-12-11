"""No-HE-branch variant of the spatial-bias HE-neck model without HE input."""
from __future__ import annotations

import torch
from torch import nn

from losses.alignment_loss import compute_pairwise_alignment_loss
from models.registry import register
from models.triple_branch_module_adaptive_rgb_resnet_no_he_prompt_in_sc_he_projection_neck_spatial_bias import (
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias,
)


@register("ProteinTripleBranchModuleAdaptiveRGBResNetNoHENoHEPromptInSCHEProjectionNeckSpatialBias")
class ProteinTripleBranchModuleAdaptiveRGBResNetNoHENoHEPromptInSCHEProjectionNeckSpatialBias(
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias
):
    """Remove the HE branch while keeping spatial-only sc attention bias."""

    def _build_he_branch(
        self,
        he_feature_dim: int,
        dim_model: int,
    ) -> None:
        del he_feature_dim, dim_model
        self.he_branch = nn.Identity()
        self.he_feature_projection = nn.Identity()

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
            self.alignment_proj_sc_branch = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )
            self.alignment_proj_lstm_branch = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )

    def _encode_he_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor | None:
        del batch
        return None

    def _fuse_branch_features(
        self,
        sc_branch_features: torch.Tensor,
        lstm_branch_features: torch.Tensor,
        he_branch_features: torch.Tensor | None,
    ) -> torch.Tensor:
        del he_branch_features
        combined = torch.cat([sc_branch_features, lstm_branch_features], dim=-1)
        return self.fusion_layer(combined)

    def _compute_alignment_loss(
        self,
        sc_branch_features: torch.Tensor | None,
        lstm_branch_features: torch.Tensor | None,
        he_branch_features: torch.Tensor | None,
    ) -> torch.Tensor | None:
        del he_branch_features
        if (
            not self.use_triple_alignment
            or sc_branch_features is None
            or lstm_branch_features is None
        ):
            return None

        sc_branch_proj = self.alignment_proj_sc_branch(sc_branch_features)
        lstm_branch_proj = self.alignment_proj_lstm_branch(lstm_branch_features)
        return compute_pairwise_alignment_loss(
            sc_branch_proj,
            lstm_branch_proj,
            loss_type=self.alignment_loss_type,
            temperature=self.alignment_temperature,
        )

    def _get_variant_hparams(self) -> dict[str, object]:
        hparams = super()._get_variant_hparams()
        hparams.pop("he_encoder_backbone", None)
        hparams.pop("he_encoder_pretrained", None)
        hparams.pop("he_projection_neck", None)
        hparams["no_he_branch"] = True
        return hparams
