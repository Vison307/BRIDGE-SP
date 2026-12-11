"""Adaptive LSTM branch with multi-scale spatial prefixes."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class LSTMBranchAdaptive(nn.Module):
    """LSTM branch using near-to-far sorted multi-scale prefixes."""

    def __init__(
        self,
        num_genes: int,
        d_model: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "LSTM",
        multi_scale_prefixes: Sequence[int] = (16, 64, 144),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.dropout = dropout
        self.rnn_type = rnn_type
        self.multi_scale_prefixes = tuple(int(x) for x in multi_scale_prefixes)

        self.gene_encoder = nn.Linear(num_genes, self.d_model)

        if rnn_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=False,
            )
        elif rnn_type == "BiLSTM":
            self.rnn = nn.LSTM(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=True,
            )
        elif rnn_type == "GRU":
            self.rnn = nn.GRU(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=False,
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.gate = nn.Linear(self.d_model * 3, 3)
        self.init_weights()

    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _final_from_rnn_output(self, rnn_output: torch.Tensor) -> torch.Tensor:
        final_features = rnn_output[:, -1, :]
        if self.rnn_type == "BiLSTM" and final_features.shape[-1] != self.d_model:
            final_features = (
                final_features[:, : self.d_model] + final_features[:, self.d_model :]
            ) / 2.0
        return final_features

    def _run_prefix(self, encoded_features: torch.Tensor, prefix_len: int) -> torch.Tensor:
        seq_len = encoded_features.shape[1]
        use_len = max(1, min(prefix_len, seq_len))
        prefix_features = encoded_features[:, :use_len, :]
        rnn_output, _ = self.rnn(prefix_features)
        return self._final_from_rnn_output(rnn_output)

    def forward(
        self, rna_expr: torch.Tensor, spatial_coords: torch.Tensor | None = None
    ) -> torch.Tensor:
        sorted_rna = rna_expr
        encoded_features = self.gene_encoder(sorted_rna)

        z1 = self._run_prefix(encoded_features, self.multi_scale_prefixes[0])
        z2 = self._run_prefix(encoded_features, self.multi_scale_prefixes[1])
        z3 = self._run_prefix(encoded_features, self.multi_scale_prefixes[2])

        gate_logits = self.gate(torch.cat([z1, z2, z3], dim=-1))
        gate_weights = torch.softmax(gate_logits, dim=-1)
        fused = (
            gate_weights[:, 0:1] * z1
            + gate_weights[:, 1:2] * z2
            + gate_weights[:, 2:3] * z3
        )
        return fused
