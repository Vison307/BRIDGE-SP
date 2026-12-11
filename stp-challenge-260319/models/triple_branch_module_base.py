"""Internal training skeleton for triple-branch protein prediction modules."""
import logging
from typing import Any, Sequence, Tuple

import lightning as L
import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from losses.alignment_loss import compute_triple_branch_alignment_loss
from schedulers.warmup_cosine import WarmupCosineAnnealingLR

LOGGER = logging.getLogger(__name__)


class _ProteinTripleBranchModuleBase(L.LightningModule):
    """Internal training skeleton shared by all named triple-branch variants."""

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
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.protein_dim = protein_dim
        self.protein_columns = list(protein_columns) if not isinstance(protein_columns, list) else protein_columns
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_steps = max_steps
        self.base_lr_scale = base_lr_scale
        self.aggregation_method = aggregation_method
        self.use_triple_alignment = use_triple_alignment
        self.alignment_loss_type = alignment_loss_type
        self.alignment_loss_weight = alignment_loss_weight
        self.alignment_temperature = alignment_temperature

        dim_model = getattr(self.base_model, "dim_model")
        self.dim_model = dim_model

        self._build_lstm_branch(
            num_hvg=num_hvg,
            dim_model=dim_model,
            lstm_num_layers=lstm_num_layers,
            lstm_dropout=lstm_dropout,
            lstm_type=lstm_type,
        )
        self._build_he_branch(
            he_feature_dim=he_feature_dim,
            dim_model=dim_model,
        )
        self._build_sc_aggregator(
            aggregation_method=aggregation_method,
            dim_model=dim_model,
        )
        self._build_fusion_layer(
            dim_model=dim_model,
            use_triple_alignment=use_triple_alignment,
            alignment_proj_dim=alignment_proj_dim,
        )
        self._build_protein_head(dim_model=dim_model, protein_dim=protein_dim)

        self.loss_fn = nn.MSELoss()
        self.validation_preds = []
        self.validation_targets = []
        self.test_preds = []
        self.test_targets = []
        self.test_barcodes: list[str] = []

        self.save_hyperparameters(
            {
                "protein_dim": self.protein_dim,
                "protein_columns": self.protein_columns,
                "num_hvg": num_hvg,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "max_steps": self.max_steps,
                "base_lr_scale": self.base_lr_scale,
                "aggregation_method": self.aggregation_method,
                "lstm_num_layers": lstm_num_layers,
                "lstm_dropout": lstm_dropout,
                "lstm_type": lstm_type,
                "he_feature_dim": he_feature_dim,
                "use_triple_alignment": self.use_triple_alignment,
                "alignment_loss_type": self.alignment_loss_type,
                "alignment_loss_weight": self.alignment_loss_weight,
                "alignment_temperature": self.alignment_temperature,
                "alignment_proj_dim": alignment_proj_dim,
            }
        )

    def _build_lstm_branch(
        self,
        num_hvg: int,
        dim_model: int,
        lstm_num_layers: int,
        lstm_dropout: float,
        lstm_type: str,
    ) -> None:
        """Build the LSTM branch module for the concrete model."""
        del num_hvg, dim_model, lstm_num_layers, lstm_dropout, lstm_type
        self.lstm_branch = nn.Identity()

    def _build_he_branch(
        self,
        he_feature_dim: int,
        dim_model: int,
    ) -> None:
        """Build HE-related modules such as encoders and projections."""
        del he_feature_dim, dim_model
        self.he_branch = nn.Identity()
        self.he_feature_projection = nn.Identity()

    def _build_sc_aggregator(
        self,
        aggregation_method: str,
        dim_model: int,
    ) -> None:
        """Build single-cell aggregation modules only."""
        del aggregation_method, dim_model
        self.spot_attention = nn.Identity()

    def _build_fusion_layer(
        self,
        dim_model: int,
        use_triple_alignment: bool,
        alignment_proj_dim: int,
    ) -> None:
        """Build fusion-layer-related modules, including alignment when needed."""
        del dim_model, use_triple_alignment, alignment_proj_dim
        self.fusion_layer = nn.Identity()
        self.alignment_proj_sc_branch = nn.Identity()
        self.alignment_proj_lstm_branch = nn.Identity()
        self.alignment_proj_he_branch = nn.Identity()

    def _build_protein_head(self, dim_model: int, protein_dim: int) -> None:
        """Build the protein prediction head modules."""
        del dim_model, protein_dim
        self.protein_head = nn.Identity()

    def _prepare_sc_he_features(self, sc_he_features: torch.Tensor) -> torch.Tensor:
        """Convert per-spot HE inputs into vectors used by scConcept HE token injection."""
        return sc_he_features

    def _build_sc_attention_call_kwargs(
        self,
        cell_embs: torch.Tensor,
        sc_spatial_coords: torch.Tensor | None,
        sc_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | bool]:
        """Return attention kwargs for sc spot aggregation."""
        del cell_embs, sc_spatial_coords, sc_mask
        return {}

    def _encode_sc_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor:
        """Encode the sc branch for a concrete model."""
        del batch
        raise NotImplementedError("_encode_sc_branch must be implemented by concrete model classes.")

    def _aggregate_sc_branch(
        self,
        cell_embs: torch.Tensor,
        sc_mask: torch.Tensor,
        sc_spatial_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate per-spot sc embeddings into a single feature."""
        if self.aggregation_method == "mean":
            return cell_embs.mean(dim=1)
        if self.aggregation_method == "max":
            return cell_embs.max(dim=1)[0]
        if self.aggregation_method == "attention": # default
            query = cell_embs[:, 0:1, :]
            key_value = cell_embs
            attention_kwargs = self._build_sc_attention_call_kwargs(
                cell_embs=cell_embs,
                sc_spatial_coords=sc_spatial_coords,
                sc_mask=sc_mask,
            )
            sc_branch_features, _ = self.spot_attention(query, key_value, key_value, **attention_kwargs)
            return sc_branch_features.squeeze(1)
        if self.aggregation_method == "bias_softmax":
            batch_size, num_sc_spots, _ = cell_embs.shape
            del batch_size
            if sc_spatial_coords is None:
                raise ValueError("`sc_spatial_coords` is required by `bias_softmax` aggregation.")

            spot_valid = ~sc_mask.all(dim=-1)
            if spot_valid.shape != (cell_embs.shape[0], num_sc_spots):
                raise ValueError("`sc_mask` has an unexpected shape for `bias_softmax` aggregation.")
            if spot_valid.sum(dim=-1).eq(0).any():
                raise ValueError("Each sample must contain at least one valid sc spot.")

            coords = sc_spatial_coords.to(cell_embs.device, dtype=cell_embs.dtype)
            center_coords = coords[:, :1, :]
            distances = torch.linalg.norm(coords - center_coords, dim=-1)

            eps = float(getattr(self, "sc_attention_bias_eps", 1e-6))
            max_dist = distances.masked_fill(~spot_valid, 0.0).amax(dim=1, keepdim=True)
            max_dist = max_dist.clamp_min(eps)
            norm_dist = distances / max_dist

            center_feat = cell_embs[:, :1, :]
            sim = torch.nn.functional.cosine_similarity(center_feat, cell_embs, dim=-1)

            bias_mode = getattr(self, "sc_attention_bias_mode", "sim_minus_dist")
            if bias_mode == "sim_minus_dist":
                bias_logits = sim - norm_dist
            elif bias_mode == "dist_only":
                bias_logits = -norm_dist
            else:
                raise ValueError(f"Unsupported sc attention bias mode: {bias_mode}")

            bias_logits = bias_logits.masked_fill(~spot_valid, -1e4)
            attn_weights = torch.softmax(bias_logits, dim=-1)
            return torch.sum(cell_embs * attn_weights.unsqueeze(-1), dim=1)
        raise ValueError(f"Unknown aggregation: {self.aggregation_method}")

    def _encode_lstm_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor:
        del batch
        raise NotImplementedError("_encode_lstm_branch must be implemented by concrete model classes.")

    def _encode_he_branch(self, batch: dict[str, torch.Tensor | None]) -> torch.Tensor | None:
        """Encode the HE branch from batch inputs chosen by the concrete model."""
        del batch
        raise NotImplementedError("_encode_he_branch must be implemented by concrete model classes.")

    def _fuse_branch_features(
        self,
        sc_branch_features: torch.Tensor,
        lstm_branch_features: torch.Tensor,
        he_branch_features: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse branch features before the protein head."""
        combined = torch.cat(
            [sc_branch_features, lstm_branch_features, he_branch_features],
            dim=-1,
        )
        return self.fusion_layer(combined)

    def _predict_proteins(self, fused: torch.Tensor) -> torch.Tensor:
        """Predict proteins from fused features."""
        return self.protein_head(fused)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_branch_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Forward pass for the triple branch model."""
        sc_mask = batch["sc_mask"]
        if sc_mask is None:
            raise ValueError("`sc_mask` is required by the forward path.")
        cell_embs = self._encode_sc_branch(batch) # Output of scConcept
        sc_branch_features = self._aggregate_sc_branch(
            cell_embs,
            sc_mask,
            sc_spatial_coords=batch.get("sc_spatial_coords"),
        ) # multi-head attention output = (B, d_model)
        lstm_branch_features = self._encode_lstm_branch(batch) # Output of LSTM, output = (B, d_model)
        he_branch_features = self._encode_he_branch(batch) # Output of HE-encoder (ResNet18 or ResNet50), output = (B, d_resnet)
        fused = self._fuse_branch_features(
            sc_branch_features,
            lstm_branch_features,
            he_branch_features,
        )
        protein_pred = self._predict_proteins(fused)

        if return_branch_features:
            return (
                protein_pred,
                sc_branch_features,
                lstm_branch_features,
                he_branch_features,
            )
        return protein_pred

    @staticmethod
    def _compute_protein_sccs(preds: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
        """Compute per-protein Spearman correlations."""
        preds_np = preds.detach().cpu().float().numpy()
        targets_np = targets.detach().cpu().float().numpy()
        sccs = []
        for index in range(targets_np.shape[1]):
            if np.std(targets_np[:, index]) < 1e-8 or np.std(preds_np[:, index]) < 1e-8:
                sccs.append(np.nan)
                continue
            scc, _ = spearmanr(preds_np[:, index], targets_np[:, index])
            sccs.append(scc)
        return np.asarray(sccs, dtype=np.float32)

    @staticmethod
    def _compute_topk_mean(protein_sccs: np.ndarray, top_k: int) -> float:
        """Compute the mean SCC of the top-k proteins."""
        top_idx = np.argsort(protein_sccs)[-min(top_k, len(protein_sccs)) :]
        return float(np.nanmean(protein_sccs[top_idx]))

    def _compute_alignment_loss(
        self,
        sc_branch_features: torch.Tensor,
        lstm_branch_features: torch.Tensor,
        he_branch_features: torch.Tensor,
    ) -> torch.Tensor | None:
        """Compute alignment loss from branch features."""
        if not self.use_triple_alignment:
            return None

        sc_branch_proj = self.alignment_proj_sc_branch(sc_branch_features)
        lstm_branch_proj = self.alignment_proj_lstm_branch(lstm_branch_features)
        he_branch_proj = self.alignment_proj_he_branch(he_branch_features)
        return compute_triple_branch_alignment_loss(
            sc_branch_proj,
            lstm_branch_proj,
            he_branch_proj,
            loss_type=self.alignment_loss_type,
            temperature=self.alignment_temperature,
        )

    def _forward_from_batch(
        self,
        batch: dict[str, torch.Tensor | None],
        return_branch_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Run forward directly from a batch dict."""
        return self(batch, return_branch_features=return_branch_features)

    def _log_step_metrics(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        mse_loss: torch.Tensor,
        alignment_loss: torch.Tensor | None,
        stage: str,
    ) -> None:
        """Log step-level metrics for train/val/test."""
        if stage == "train":
            protein_sccs = self._compute_protein_sccs(preds, targets)
            mean_scc = float(torch.tensor(protein_sccs, dtype=torch.float32).nanmean().item())
            self.log(f"{stage}/mse", mse_loss, prog_bar=True)
            self.log(f"{stage}/spearman", mean_scc, prog_bar=True)
            if alignment_loss is not None:
                self.log(f"{stage}/alignment_loss", alignment_loss, prog_bar=False)
            return

        if stage == "val":
            self.validation_preds.append(preds.detach().cpu())
            self.validation_targets.append(targets.detach().cpu())
            self.log(f"{stage}/mse", mse_loss, prog_bar=True)
            if alignment_loss is not None:
                self.log(f"{stage}/alignment_loss", alignment_loss, prog_bar=False)
            return

        if stage == "test":
            self.test_preds.append(preds.detach().cpu())
            self.test_targets.append(targets.detach().cpu())
            self.log(f"{stage}/mse", mse_loss, prog_bar=True)

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        """Shared step for training, validation, and test."""
        targets = batch["proteins"]
        if self.use_triple_alignment:
            preds, sc_branch_features, lstm_branch_features, he_branch_features = self._forward_from_batch(
                batch,
                return_branch_features=True,
            )
        else:
            preds = self._forward_from_batch(batch, return_branch_features=False)
            sc_branch_features, lstm_branch_features, he_branch_features = None, None, None

        mse_loss = self.loss_fn(preds, targets)
        alignment_loss = self._compute_alignment_loss(
            sc_branch_features,
            lstm_branch_features,
            he_branch_features,
        )
        total_loss = mse_loss if alignment_loss is None else mse_loss + self.alignment_loss_weight * alignment_loss
        self._log_step_metrics(preds, targets, mse_loss, alignment_loss, stage)
        return total_loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def on_validation_epoch_start(self):
        self.validation_preds.clear()
        self.validation_targets.clear()

    def on_validation_epoch_end(self):
        if len(self.validation_preds) == 0:
            return
        preds = torch.cat(self.validation_preds, dim=0)
        targets = torch.cat(self.validation_targets, dim=0)

        preds_np = preds.float().numpy()
        targets_np = targets.float().numpy()

        sccs = []
        for i in range(targets_np.shape[1]):
            if np.std(targets_np[:, i]) < 1e-8 or np.std(preds_np[:, i]) < 1e-8:
                sccs.append(np.nan)
                continue
            scc, _ = spearmanr(preds_np[:, i], targets_np[:, i])
            sccs.append(scc)
        protein_sccs = np.array(sccs)

        sccs_dict = {
            f"val/sccs_{self.protein_columns[i]}": v
            for i, v in enumerate(protein_sccs) if np.isfinite(v)
        }
        self.log_dict(sccs_dict, prog_bar=False)

        scc_mean = np.nanmean(protein_sccs)
        self.log("val/spearman", scc_mean, prog_bar=True)

        top10_idx = np.argsort(protein_sccs)[-min(10, len(protein_sccs)):]
        top10_mean = np.nanmean(protein_sccs[top10_idx])
        self.log("val/spearman_top10", top10_mean, prog_bar=True)

        self.validation_preds.clear()
        self.validation_targets.clear()

    def test_step(self, batch, batch_idx):
        """Test step - same as validation but logs to test/ prefix."""
        test_loss = self._shared_step(batch, "test")
        batch_barcodes = batch.get("barcode")
        if isinstance(batch_barcodes, str):
            self.test_barcodes.append(batch_barcodes)
        elif batch_barcodes is not None:
            self.test_barcodes.extend(str(barcode) for barcode in batch_barcodes)
        return test_loss

    def on_test_epoch_start(self):
        self.test_preds = []
        self.test_targets = []
        self.test_barcodes = []

    def on_test_epoch_end(self):
        """Compute and log test metrics."""
        if len(self.test_preds) == 0:
            return

        preds = torch.cat(self.test_preds, dim=0)
        targets = torch.cat(self.test_targets, dim=0)

        preds_np = preds.float().numpy()
        targets_np = targets.float().numpy()

        sccs = []
        for i in range(targets_np.shape[1]):
            if np.std(targets_np[:, i]) < 1e-8 or np.std(preds_np[:, i]) < 1e-8:
                sccs.append(np.nan)
                continue
            scc, _ = spearmanr(preds_np[:, i], targets_np[:, i])
            sccs.append(scc)
        protein_sccs = np.array(sccs)

        sccs_dict = {
            f"test/sccs_{self.protein_columns[i]}": v
            for i, v in enumerate(protein_sccs) if np.isfinite(v)
        }
        self.log_dict(sccs_dict, prog_bar=False)

        scc_mean = np.nanmean(protein_sccs)
        self.log("test/spearman", scc_mean, prog_bar=True)

        top10_idx = np.argsort(protein_sccs)[-min(10, len(protein_sccs)):]
        top10_mean = np.nanmean(protein_sccs[top10_idx])
        self.log("test/spearman_top10", top10_mean, prog_bar=True)

        try:
            import wandb
            if wandb.run is not None:
                columns = ["protein", "spearman"]
                data = [[self.protein_columns[i], sccs[i]] for i in range(len(sccs))]
                table = wandb.Table(columns=columns, data=data)
                wandb.log({"test/protein_sccs_table": table})

                wandb.run.summary["test/spearman_final"] = scc_mean
                wandb.run.summary["test/spearman_top10_final"] = top10_mean
        except Exception as e:
            LOGGER.warning("Failed to log test results to wandb: %s", e)

        LOGGER.info("Test Results: mean SCC=%.4f, top10 SCC=%.4f", scc_mean, top10_mean)

    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        groups = self._build_optimizer_param_groups()
        optimizer = torch.optim.AdamW(groups)
        scheduler = WarmupCosineAnnealingLR(
            optimizer, warmup_steps=2000, max_steps=self.max_steps, max_lr=self.lr
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    @staticmethod
    def _get_trainable_parameters(module: nn.Module) -> list[nn.Parameter]:
        """Return trainable parameters of a module."""
        return [parameter for parameter in module.parameters() if parameter.requires_grad]

    def _append_optimizer_group(
        self,
        groups: list[dict[str, object]],
        module: nn.Module,
        lr: float | None = None,
    ) -> None:
        """Append one optimizer group when the module has trainable parameters."""
        params = self._get_trainable_parameters(module)
        if len(params) == 0:
            return
        groups.append(
            {
                "params": params,
                "lr": self.lr if lr is None else lr,
                "weight_decay": self.weight_decay,
            }
        )

    def _build_optimizer_param_groups(self) -> list[dict[str, object]]:
        """Build optimizer parameter groups."""
        base_params: list[nn.Parameter] = []
        other_params: list[nn.Parameter] = []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("base_model."):
                base_params.append(parameter)
            else:
                other_params.append(parameter)
        return [
            {
                "params": base_params,
                "lr": self.lr * self.base_lr_scale,
                "weight_decay": self.weight_decay,
            },
            {
                "params": other_params,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
            },
        ]

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """Prediction step."""
        del batch_idx, dataloader_idx
        preds = self._forward_from_batch(batch, return_branch_features=False)
        return preds.detach().cpu()
