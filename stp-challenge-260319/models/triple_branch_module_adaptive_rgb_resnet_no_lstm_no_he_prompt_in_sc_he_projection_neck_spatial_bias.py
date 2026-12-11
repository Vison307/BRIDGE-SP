"""scConcept + HE variant of the spatial-bias HE-neck model."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from losses.alignment_loss import compute_pairwise_alignment_loss
from models.registry import register
from models.triple_branch_module_adaptive_rgb_resnet_no_he_prompt_in_sc_he_projection_neck_spatial_bias import (
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias,
)


@register("ProteinTripleBranchModuleAdaptiveRGBResNetNoLSTMNoHEPromptInSCHEProjectionNeckSpatialBias")
class ProteinTripleBranchModuleAdaptiveRGBResNetNoLSTMNoHEPromptInSCHEProjectionNeckSpatialBias(
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias
):
    """Drop the quantitative RNA branch and keep scConcept plus the HE neck."""

    def _build_lstm_branch(
        self,
        num_hvg: int,
        dim_model: int,
        lstm_num_layers: int,
        lstm_dropout: float,
        lstm_type: str,
    ) -> None:
        del num_hvg, dim_model, lstm_num_layers, lstm_dropout, lstm_type
        self.lstm_branch = nn.Identity()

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
            self.alignment_proj_he_branch = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_branch_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
        """Fuse scConcept and HE features, then predict proteins."""
        sc_mask = batch["sc_mask"]
        cell_embs = self._encode_sc_branch(batch)
        sc_branch_features = self._aggregate_sc_branch(
            cell_embs,
            sc_mask,
            sc_spatial_coords=batch.get("sc_spatial_coords"),
        )
        he_branch_features = self._encode_he_branch(batch)
        fused = self._fuse_branch_features(sc_branch_features, None, he_branch_features)
        protein_pred = self._predict_proteins(fused)
        if return_branch_features:
            return protein_pred, sc_branch_features, None, he_branch_features
        return protein_pred

    def _fuse_branch_features(
        self,
        sc_branch_features: torch.Tensor,
        lstm_branch_features: torch.Tensor | None,
        he_branch_features: torch.Tensor,
    ) -> torch.Tensor:
        del lstm_branch_features
        combined = torch.cat([sc_branch_features, he_branch_features], dim=-1)
        return self.fusion_layer(combined)

    def _compute_alignment_loss(
        self,
        sc_branch_features: torch.Tensor | None,
        lstm_branch_features: torch.Tensor | None,
        he_branch_features: torch.Tensor | None,
    ) -> torch.Tensor | None:
        del lstm_branch_features
        if (
            not self.use_triple_alignment
            or sc_branch_features is None
            or he_branch_features is None
        ):
            return None
        sc_branch_proj = self.alignment_proj_sc_branch(sc_branch_features)
        he_branch_proj = self.alignment_proj_he_branch(he_branch_features)
        return compute_pairwise_alignment_loss(
            sc_branch_proj,
            he_branch_proj,
            loss_type=self.alignment_loss_type,
            temperature=self.alignment_temperature,
        )

    def _get_variant_hparams(self) -> dict[str, object]:
        hparams = super()._get_variant_hparams()
        hparams.pop("lstm_multi_scale_prefixes", None)
        hparams["no_lstm_branch"] = True
        return hparams
