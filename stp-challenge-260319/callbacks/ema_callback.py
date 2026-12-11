"""EMA (Exponential Moving Average) callback."""

from __future__ import annotations

import copy
import contextlib
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback

from callbacks.registry import register

LOGGER = logging.getLogger(__name__)


def _clone_state_dict_to_cpu(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone a state dict onto CPU so it can be checkpointed safely."""
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


@register("EMACallback")
class EMACallback(Callback):
    """Maintain EMA weights, log EMA validation metrics, and persist EMA checkpoints."""

    def __init__(self, decay: float = 0.999) -> None:
        super().__init__()
        if not 0.0 < decay < 1.0:
            raise ValueError(f"`decay` must be between 0 and 1, got {decay}.")
        self.decay = decay
        self.ema_model: torch.nn.Module | None = None
        self.best_ema_scc: float | None = None
        self.last_ema_step: int = -1
        self.ema_state_dict: dict[str, torch.Tensor] | None = None
        self.best_ema_state_dict: dict[str, torch.Tensor] | None = None
        self._pending_ema_state_dict: dict[str, torch.Tensor] | None = None
        self._pending_best_ema_state_dict: dict[str, torch.Tensor] | None = None

    @staticmethod
    def _freeze_ema_model(module: torch.nn.Module) -> None:
        """Freeze EMA parameters because EMA weights are updated manually."""
        module.requires_grad_(False)
        module.eval()

    @staticmethod
    def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
        """Recursively move tensor containers onto the target device."""
        if isinstance(batch, torch.Tensor):
            return batch.to(device)
        if isinstance(batch, Mapping):
            return {key: EMACallback._move_batch_to_device(value, device) for key, value in batch.items()}
        if isinstance(batch, tuple):
            return tuple(EMACallback._move_batch_to_device(value, device) for value in batch)
        if isinstance(batch, list):
            return [EMACallback._move_batch_to_device(value, device) for value in batch]
        return batch

    @staticmethod
    def _resolve_val_dataloader(trainer: Any) -> Any:
        """Return the single validation dataloader used by the current training pipeline."""
        val_dataloaders = trainer.val_dataloaders
        if isinstance(val_dataloaders, Sequence) and not isinstance(val_dataloaders, (str, bytes)):
            if len(val_dataloaders) != 1:
                raise ValueError(f"Expected exactly one val dataloader, got {len(val_dataloaders)}.")
            return val_dataloaders[0]
        return val_dataloaders

    @torch.no_grad()
    def _initialize_ema_model(self, pl_module: torch.nn.Module) -> None:
        """Create the EMA shadow model from the current LightningModule."""
        self.ema_model = copy.deepcopy(pl_module)
        self.ema_model.to(pl_module.device)
        self._freeze_ema_model(self.ema_model)
        if self._pending_ema_state_dict is not None:
            self.ema_model.load_state_dict(self._pending_ema_state_dict, strict=True)
            self.ema_model.to(pl_module.device)
        self.ema_state_dict = _clone_state_dict_to_cpu(self.ema_model.state_dict())

    @torch.no_grad()
    def on_train_start(self, trainer, pl_module) -> None:
        """Initialize or restore EMA state when training starts."""
        self._initialize_ema_model(pl_module)
        if self._pending_best_ema_state_dict is not None:
            self.best_ema_state_dict = _clone_state_dict_to_cpu(self._pending_best_ema_state_dict)
        self.last_ema_step = trainer.global_step

    @torch.no_grad()
    def _update_ema_weights(self, pl_module: torch.nn.Module) -> None:
        """Update EMA parameters and buffers after each optimizer step."""
        if self.ema_model is None:
            raise RuntimeError("EMA model is not initialized.")
        ema_state = self.ema_model.state_dict()
        model_state = pl_module.state_dict()
        for key, ema_tensor in ema_state.items():
            model_tensor = model_state[key].detach()
            if torch.is_floating_point(ema_tensor):
                ema_tensor.lerp_(model_tensor.to(device=ema_tensor.device, dtype=ema_tensor.dtype), 1.0 - self.decay)
            else:
                ema_tensor.copy_(model_tensor.to(device=ema_tensor.device))
        self.ema_state_dict = _clone_state_dict_to_cpu(self.ema_model.state_dict())

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        """Update EMA once per optimizer step, not once per micro-batch."""
        del outputs, batch, batch_idx
        if self.ema_model is None or trainer.global_step <= self.last_ema_step:
            return
        self._update_ema_weights(pl_module)
        self.last_ema_step = trainer.global_step

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        """Evaluate EMA weights on validation data and log EMA metrics."""
        if self.ema_model is None:
            return
        val_loader = self._resolve_val_dataloader(trainer)
        device = pl_module.device
        ema_preds: list[torch.Tensor] = []
        ema_targets: list[torch.Tensor] = []

        self.ema_model.to(device)
        self.ema_model.eval()
        for batch in val_loader:
            batch_on_device = self._move_batch_to_device(batch, device)
            targets = batch_on_device["proteins"]
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            )
            with autocast_context:
                preds = self.ema_model(batch_on_device)
            ema_preds.append(preds.detach().float().view(preds.size(0), -1).cpu())
            ema_targets.append(targets.detach().float().view(targets.size(0), -1).cpu())

        if len(ema_preds) == 0:
            LOGGER.warning("EMA validation skipped because no validation batches were produced.")
            return

        preds = torch.cat(ema_preds, dim=0)
        targets = torch.cat(ema_targets, dim=0)
        protein_sccs = pl_module._compute_protein_sccs(preds, targets)
        mean_scc = float(np.nanmean(protein_sccs))
        top10_mean = pl_module._compute_topk_mean(protein_sccs, top_k=10)

        for protein_name, scc_value in zip(pl_module.protein_columns, protein_sccs):
            if np.isfinite(scc_value):
                pl_module.log(f"val/spearman_ema_{protein_name}", float(scc_value), prog_bar=False, sync_dist=False)
        pl_module.log("val/spearman_ema", mean_scc, prog_bar=True, sync_dist=False)
        pl_module.log("val/spearman_top10_ema", top10_mean, prog_bar=False, sync_dist=False)

        self.ema_state_dict = _clone_state_dict_to_cpu(self.ema_model.state_dict())
        if self.best_ema_scc is None or mean_scc > self.best_ema_scc:
            self.best_ema_scc = mean_scc
            self.best_ema_state_dict = _clone_state_dict_to_cpu(self.ema_model.state_dict())

        pl_module.ema_state_dict = self.ema_state_dict
        pl_module.best_ema_state_dict = self.best_ema_state_dict
        pl_module.best_ema_scc = self.best_ema_scc

    def on_save_checkpoint(self, trainer, pl_module, checkpoint: dict[str, Any]) -> None:
        """Inject EMA weights into every checkpoint for later evaluation."""
        del trainer, pl_module
        checkpoint["ema_decay"] = self.decay
        checkpoint["best_ema_scc"] = self.best_ema_scc
        checkpoint["ema_state_dict"] = self.ema_state_dict
        checkpoint["best_ema_state_dict"] = self.best_ema_state_dict

    def on_load_checkpoint(self, trainer, pl_module, checkpoint: dict[str, Any]) -> None:
        """Restore serialized EMA state when resuming training."""
        del trainer, pl_module
        self.best_ema_scc = checkpoint.get("best_ema_scc")
        self._pending_ema_state_dict = checkpoint.get("ema_state_dict")
        self._pending_best_ema_state_dict = checkpoint.get("best_ema_state_dict")

