"""Spatial-bias HE-neck variant that uses a plain LSTM RNA branch."""
from __future__ import annotations

import torch

from models.lstm_branch import LSTMBranch
from models.registry import register
from models.triple_branch_module_adaptive_rgb_resnet_no_he_prompt_in_sc_he_projection_neck_spatial_bias import (
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias,
)


@register("ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBiasLSTM")
class ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBiasLSTM(
    ProteinTripleBranchModuleAdaptiveRGBResNetNoHEPromptInSCHEProjectionNeckSpatialBias
):
    """Replace multi-scale adaptive LSTM with the plain LSTMBranch."""

    def _build_lstm_branch(
        self,
        num_hvg: int,
        dim_model: int,
        lstm_num_layers: int,
        lstm_dropout: float,
        lstm_type: str,
    ) -> None:
        self.lstm_branch = LSTMBranch(
            num_genes=num_hvg,
            d_model=dim_model,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout,
            rnn_type=lstm_type,
        )

    def _encode_lstm_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor:
        lstm_rna = batch["lstm_rna"]
        if lstm_rna is None:
            raise ValueError("`lstm_rna` is required by the plain LSTM branch.")
        return self.lstm_branch(lstm_rna)

    def _get_variant_hparams(self) -> dict[str, object]:
        hparams = super()._get_variant_hparams()
        hparams.pop("lstm_multi_scale_prefixes", None)
        hparams["lstm_branch"] = "LSTMBranch"
        return hparams
