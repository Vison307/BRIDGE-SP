"""LSTM branch model for spatial transcriptomics."""
import torch
from torch import nn


class LSTMBranch(nn.Module):
    """LSTM branch for processing spatial RNA expression."""
    
    def __init__(
        self,
        num_genes: int,
        d_model: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = 'LSTM',
    ):
        """
        Initialize LSTM branch.
        
        Args:
            num_genes: Number of input genes (HVG count)
            d_model: Model dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            rnn_type: RNN type ('LSTM', 'BiLSTM', or 'GRU')
        """
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.dropout = dropout
        self.rnn_type = rnn_type
        
        self.gene_encoder = nn.Linear(num_genes, self.d_model)
        
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=False
            )
        elif rnn_type == 'BiLSTM':
            self.rnn = nn.LSTM(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=True
            )
        elif rnn_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=self.d_model,
                hidden_size=self.d_model,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=False
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, rna_expr: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            rna_expr: RNA expression tensor (batch_size, num_spots, num_genes)
        
        Returns:
            Final features (batch_size, d_model)
        """
        encoded_features = self.gene_encoder(rna_expr)
        
        if isinstance(self.rnn, nn.LSTM):
            rnn_output, _ = self.rnn(encoded_features)
        else:
            rnn_output, _ = self.rnn(encoded_features)
        
        if self.rnn_type == 'BiLSTM':
            final_features = rnn_output[:, -1, :]
            if final_features.shape[-1] != self.d_model:
                final_features = (final_features[:, :self.d_model] + final_features[:, self.d_model:]) / 2
        else:
            final_features = rnn_output[:, -1, :]
            
        return final_features
