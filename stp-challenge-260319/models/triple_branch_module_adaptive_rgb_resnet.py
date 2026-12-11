"""Adaptive triple-branch module with RGB patch ResNet encoder and per-protein MLP heads."""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn

from models.lstm_branch_adaptive import LSTMBranchAdaptive
from models.triple_branch_module_base import _ProteinTripleBranchModuleBase


class ProteinTripleBranchModuleAdaptiveRGBResNet(_ProteinTripleBranchModuleBase):
    """Adaptive module that encodes RGB patches via ResNet and predicts proteins with per-head MLPs."""

    def __init__(
        self,
        base_model: nn.Module,
        protein_dim: int,
        protein_columns: Sequence[str],
        num_hvg: int,
        lr: float,
        weight_decay: float,
        max_steps: int = 5000,
        base_lr_scale: float = 0.1,
        aggregation_method: str = "mean",
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.2,
        lstm_type: str = "LSTM",
        he_feature_dim: int = 768,
        use_triple_alignment: bool = False,
        alignment_loss_type: str = "infonce",
        alignment_loss_weight: float = 0.1,
        alignment_temperature: float = 0.07,
        alignment_proj_dim: int = 256,
        lstm_multi_scale_prefixes: Tuple[int, int, int] = (16, 64, 144),
        sc_attention_bias_mode: str = "sim_minus_dist",
        sc_attention_bias_eps: float = 1e-6,
        he_encoder_backbone: str = "resnet18",
        he_encoder_pretrained: bool = True,
        per_protein_hidden_dim: int = 512,
        per_protein_dropout: float = 0.1,
    ) -> None:
        self.lstm_multi_scale_prefixes = lstm_multi_scale_prefixes
        sc_attention_bias_mode = "none"
        self.sc_attention_bias_mode = sc_attention_bias_mode
        self.sc_attention_bias_eps = sc_attention_bias_eps
        self.he_encoder_backbone = he_encoder_backbone
        self.he_encoder_pretrained = he_encoder_pretrained
        self.per_protein_hidden_dim = per_protein_hidden_dim
        self.per_protein_dropout = per_protein_dropout

        super().__init__(
            base_model=base_model,
            protein_dim=protein_dim,
            protein_columns=protein_columns,
            num_hvg=num_hvg,
            lr=lr,
            weight_decay=weight_decay,
            max_steps=max_steps,
            base_lr_scale=base_lr_scale,
            aggregation_method=aggregation_method,
            lstm_num_layers=lstm_num_layers,
            lstm_dropout=lstm_dropout,
            lstm_type=lstm_type,
            he_feature_dim=he_feature_dim,
            use_triple_alignment=use_triple_alignment,
            alignment_loss_type=alignment_loss_type,
            alignment_loss_weight=alignment_loss_weight,
            alignment_temperature=alignment_temperature,
            alignment_proj_dim=alignment_proj_dim,
        )
        self.hparams.update(self._get_variant_hparams())

    def _build_lstm_branch(
        self,
        num_hvg: int,
        dim_model: int,
        lstm_num_layers: int,
        lstm_dropout: float,
        lstm_type: str,
    ) -> None:
        self.lstm_branch = LSTMBranchAdaptive(
            num_genes=num_hvg,
            d_model=dim_model,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout,
            rnn_type=lstm_type,
            multi_scale_prefixes=self.lstm_multi_scale_prefixes,
        )

    def _build_he_branch(
        self,
        he_feature_dim: int,
        dim_model: int,
    ) -> None:
        del he_feature_dim
        backbone, encoder_out_dim = self._build_he_encoder(
            backbone_name=self.he_encoder_backbone,
            pretrained=self.he_encoder_pretrained,
        )

        self.he_feature_projection = nn.Linear(encoder_out_dim, dim_model) # for sc branch token injection
        
        self.he_image_encoder = backbone

        self.he_branch = nn.Sequential(
            nn.Linear(encoder_out_dim, dim_model * 2),
            nn.LayerNorm(dim_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim_model * 2, dim_model),
            nn.LayerNorm(dim_model),
            nn.GELU(),
            nn.Dropout(0.1),
        ) # only for HE branch

    @staticmethod
    def _build_he_encoder(backbone_name: str, pretrained: bool) -> tuple[nn.Module, int]:
        from torchvision.models import (
            ResNet18_Weights,
            ResNet50_Weights,
            resnet18,
            resnet50,
        )

        name = backbone_name.lower()
        if name == "resnet18":
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = resnet18(weights=weights)
            out_dim = 512
        elif name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            model = resnet50(weights=weights)
            out_dim = 2048
        else:
            raise ValueError(f"Unsupported HE encoder backbone: {backbone_name}")

        model.fc = nn.Identity()
        return model, out_dim



    def _build_sc_aggregator(
        self,
        aggregation_method: str,
        dim_model: int,
    ) -> None:
        if aggregation_method == "attention":
            self.spot_attention = nn.MultiheadAttention(
                embed_dim=dim_model,
                num_heads=8,
                batch_first=True,
            )
    
    def _build_fusion_layer(
        self,
        dim_model: int,
        use_triple_alignment: bool,
        alignment_proj_dim: int,
    ) -> None:
        self.fusion_layer = nn.Sequential(
            nn.Linear(dim_model * 3, dim_model),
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
            self.alignment_proj_he_branch = nn.Sequential(
                nn.Linear(dim_model, alignment_proj_dim),
                nn.LayerNorm(alignment_proj_dim),
                nn.GELU(),
            )
    
    def _build_protein_head(self, dim_model: int, protein_dim: int) -> None:
        self.protein_head = nn.Identity()
        self.protein_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim_model, self.per_protein_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(self.per_protein_dropout),
                    nn.Linear(self.per_protein_hidden_dim, 1),
                )
                for _ in range(protein_dim)
            ]
        )

    def _build_sc_attention_bias(
        self,
        cell_embs: torch.Tensor,
        sc_spatial_coords: torch.Tensor,
        sc_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_sc_spots, _ = cell_embs.shape
        spot_valid = ~sc_mask.all(dim=-1)

        if sc_spatial_coords is None:
            raise ValueError("`sc_spatial_coords` is required by the sc attention bias.")
        coords = sc_spatial_coords.to(cell_embs.device, dtype=cell_embs.dtype)
        center_coords = coords[:, :1, :]
        distances = torch.linalg.norm(coords - center_coords, dim=-1)

        max_dist = distances.masked_fill(~spot_valid, 0.0).amax(dim=1, keepdim=True)
        max_dist = max_dist.clamp_min(self.sc_attention_bias_eps)
        norm_dist = distances / max_dist

        center_feat = cell_embs[:, :1, :]
        sim = torch.nn.functional.cosine_similarity(center_feat, cell_embs, dim=-1)

        if self.sc_attention_bias_mode == "sim_minus_dist":
            bias = sim - norm_dist
        elif self.sc_attention_bias_mode == "dist_only":
            bias = -norm_dist
        else:
            raise ValueError(f"Unsupported sc attention bias mode: {self.sc_attention_bias_mode}")

        bias = bias.masked_fill(~spot_valid, -1e4)
        bias_3d = bias[:, None, :].to(dtype=cell_embs.dtype)
        attn_mask = bias_3d.repeat_interleave(self.spot_attention.num_heads, dim=0)
        key_padding_mask = ~spot_valid
        return attn_mask, key_padding_mask

    def _build_sc_key_padding_mask(self, sc_mask: torch.Tensor) -> torch.Tensor:
        spot_valid = ~sc_mask.all(dim=-1)
        return ~spot_valid

    def _build_sc_attention_call_kwargs(
        self,
        cell_embs: torch.Tensor,
        sc_spatial_coords: torch.Tensor | None,
        sc_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | bool]:
        key_padding_mask = self._build_sc_key_padding_mask(sc_mask)
        if self.sc_attention_bias_mode == "none":
            return {
                "key_padding_mask": key_padding_mask,
                "need_weights": False,
            }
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

    def _encode_lstm_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor:
        """Encode the adaptive LSTM branch with spatial coordinates."""
        lstm_rna = batch["lstm_rna"]
        lstm_spatial_coords = batch.get("lstm_spatial_coords", None)
        return self.lstm_branch(lstm_rna, spatial_coords=lstm_spatial_coords)

    def _encode_he_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode normalized RGB images with the ResNet backbone."""
        return self.he_image_encoder(images)
    
    def _prepare_sc_he_features(self, sc_he_features: torch.Tensor) -> torch.Tensor:
        """Convert per-spot RGB patches into HE vectors for sc branch token injection."""
        batch_size, num_sc_spots = sc_he_features.shape[:2] # B, N, C, H, W
        sc_images_flat = sc_he_features.view(
            -1,
            sc_he_features.shape[-3],
            sc_he_features.shape[-2],
            sc_he_features.shape[-1],
        ) # B*N, C, H, W
        sc_he_vec_flat = self._encode_he_images(sc_images_flat) # B*N, D
        return sc_he_vec_flat.view(batch_size, num_sc_spots, -1) # B, N, D

    def _encode_sc_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor:
        """Encode the sc branch into per-spot embeddings with HE token injection."""
        sc_tokens = batch["sc_tokens"]
        sc_values = batch["sc_values"]
        sc_he_features = batch["sc_he_features"]
        if sc_tokens is None or sc_values is None or sc_he_features is None:
            raise ValueError("`sc_tokens`, `sc_values`, and `sc_he_features` are required by the sc branch.")
        batch_size, num_sc_spots, max_genes = sc_tokens.shape
        tokens_flat = sc_tokens.view(-1, max_genes)
        values_flat = sc_values.view(-1, max_genes)

        batch_flat = {"tokens": tokens_flat, "values": values_flat}
        batch_flat = self.base_model.add_cls_token(batch_flat)

        has_he_context = False
        try:
            prepared_sc_he = self._prepare_sc_he_features(sc_he_features)
            he_features_flat = prepared_sc_he.view(-1, prepared_sc_he.shape[-1])
            he_token_id = self.base_model.CLS_TOKEN_ID
            he_value = self.base_model.CLS_VALUE

            tokens_with_he = torch.cat(
                [
                    batch_flat["tokens"][:, 0:1],
                    torch.full(
                        (batch_flat["tokens"].shape[0], 1),
                        he_token_id,
                        dtype=batch_flat["tokens"].dtype,
                        device=batch_flat["tokens"].device,
                    ),
                    batch_flat["tokens"][:, 1:],
                ],
                dim=1,
            )
            values_with_he = torch.cat(
                [
                    batch_flat["values"][:, 0:1],
                    torch.full(
                        (batch_flat["values"].shape[0], 1),
                        he_value,
                        dtype=batch_flat["values"].dtype,
                        device=batch_flat["values"].device,
                    ),
                    batch_flat["values"][:, 1:],
                ],
                dim=1,
            )

            self.base_model._he_features_for_encode = he_features_flat
            self.base_model._he_feature_projection = self.he_feature_projection
            has_he_context = True

            padding_mask = tokens_with_he == self.base_model.PAD_TOKEN_ID
            padding_mask[:, 1] = False
            _, _, cell_embs_flat = self.base_model(
                tokens_with_he,
                values_with_he,
                src_key_padding_mask=padding_mask,
            )
        finally:
            if has_he_context and hasattr(self.base_model, "_he_features_for_encode"):
                delattr(self.base_model, "_he_features_for_encode")
            if has_he_context and hasattr(self.base_model, "_he_feature_projection"):
                delattr(self.base_model, "_he_feature_projection")

        return cell_embs_flat.view(batch_size, num_sc_spots, -1)

    def _encode_he_branch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the HE branch from center RGB patches."""
        images = batch["he_features"] # compatible name 'he_features' for rgb image input
        projected = self._encode_he_images(images)
        return self.he_branch(projected)

    def _predict_proteins(self, fused: torch.Tensor) -> torch.Tensor:
        """Predict proteins with per-protein heads."""
        outputs = [head(fused) for head in self.protein_heads]
        return torch.cat(outputs, dim=-1)

    def _get_variant_hparams(self) -> dict[str, object]:
        return {
            "he_encoder_backbone": self.he_encoder_backbone,
            "he_encoder_pretrained": self.he_encoder_pretrained,
            "per_protein_hidden_dim": self.per_protein_hidden_dim,
            "per_protein_dropout": self.per_protein_dropout,
            "lstm_multi_scale_prefixes": list(self.lstm_multi_scale_prefixes),
            "sc_attention_bias_mode": self.sc_attention_bias_mode,
            "sc_attention_bias_eps": self.sc_attention_bias_eps,
        }
