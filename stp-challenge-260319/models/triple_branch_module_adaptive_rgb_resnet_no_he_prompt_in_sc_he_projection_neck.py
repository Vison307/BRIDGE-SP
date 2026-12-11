"""No-HE-prompt RGB-ResNet variant with an HE projection neck."""
from __future__ import annotations

import torch
from torch import nn

from models.registry import register
from models.triple_branch_module_adaptive_rgb_resnet_no_he_prompt_in_sc import (
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSC,
)


@register("ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeck")
class ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeck(
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSC
):
    """Keep scConcept unprompted while adapting ResNet features through an HE neck."""

    def _build_he_branch(
        self,
        he_feature_dim: int,
        dim_model: int,
    ) -> None:
        backbone, encoder_out_dim = self._build_he_encoder(
            backbone_name=self.he_encoder_backbone,
            pretrained=self.he_encoder_pretrained,
        )

        self.he_image_encoder = backbone
        self.he_image_projector = nn.Sequential(
            nn.Linear(encoder_out_dim, he_feature_dim),
            nn.LayerNorm(he_feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        self.he_branch = nn.Sequential(
            nn.Linear(he_feature_dim, dim_model * 2),
            nn.LayerNorm(dim_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim_model * 2, dim_model),
            nn.LayerNorm(dim_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def _encode_he_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode normalized RGB images into `he_feature_dim` features."""
        encoded = self.he_image_encoder(images)
        return self.he_image_projector(encoded)

    def _get_variant_hparams(self) -> dict[str, object]:
        hparams = super()._get_variant_hparams()
        hparams["he_projection_neck"] = True
        return hparams
