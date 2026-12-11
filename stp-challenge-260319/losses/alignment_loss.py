"""Triple branch alignment loss function."""
import torch
import torch.nn.functional as F
from losses.registry import register


@register("pairwise_alignment_loss")
def compute_pairwise_alignment_loss(
    f1: torch.Tensor,  # scConcept features: (batch_size, d_model)
    f2: torch.Tensor,  # LSTM features: (batch_size, d_model)
    loss_type: str = "infonce",  # "infonce" or "mse"
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Compute two-branch alignment loss to bring the projected representations of f1 and f2 closer.
    
    Args:
        f1: scConcept branch features (batch_size, d_model).
        f2: LSTM branch features (batch_size, d_model).
        loss_type: Loss function, "infonce" or "mse".
        temperature: Temperature parameter for InfoNCE.
    
    Returns:
        Scalar alignment loss.
    """
    if loss_type == "infonce":
        batch_size = f1.shape[0]
        f1_norm = F.normalize(f1, p=2, dim=1)
        f2_norm = F.normalize(f2, p=2, dim=1)
        sim_12 = torch.matmul(f1_norm, f2_norm.t()) / temperature
        labels = torch.arange(batch_size, device=f1.device)
        total_loss = F.cross_entropy(sim_12, labels)
    elif loss_type == "mse":
        f1_norm = F.normalize(f1, p=2, dim=1)
        f2_norm = F.normalize(f2, p=2, dim=1)
        total_loss = F.mse_loss(f1_norm, f2_norm)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    
    return total_loss


@register("triple_branch_alignment_loss")
def compute_triple_branch_alignment_loss(
    f1: torch.Tensor,  # scConcept features: (batch_size, d_model)
    f2: torch.Tensor,  # LSTM features: (batch_size, d_model)
    f3: torch.Tensor,  # HE branch features: (batch_size, d_model)
    loss_type: str = "infonce",  # "infonce" or "mse"
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Compute three-branch alignment loss to bring the projected representations of f1, f2, and f3 closer.
    
    Args:
        f1: scConcept branch features (batch_size, d_model).
        f2: LSTM branch features (batch_size, d_model).
        f3: H&E branch features (batch_size, d_model).
        loss_type: Loss function, "infonce" or "mse".
        temperature: Temperature parameter for InfoNCE.
    
    Returns:
        Scalar alignment loss.
    """
    if loss_type == "infonce":
        # InfoNCE loss: Align f1, f2, and f3 for each sample.
        batch_size = f1.shape[0]
        
        # Normalize features.
        f1_norm = F.normalize(f1, p=2, dim=1)
        f2_norm = F.normalize(f2, p=2, dim=1)
        f3_norm = F.normalize(f3, p=2, dim=1)
        
        # Contrast f1 with f2.
        sim_12 = torch.matmul(f1_norm, f2_norm.t()) / temperature  # (batch_size, batch_size)
        labels = torch.arange(batch_size, device=f1.device)
        loss_12 = F.cross_entropy(sim_12, labels)
        
        # Contrast f1 with f3.
        sim_13 = torch.matmul(f1_norm, f3_norm.t()) / temperature
        loss_13 = F.cross_entropy(sim_13, labels)
        
        # Contrast f2 with f3.
        sim_23 = torch.matmul(f2_norm, f3_norm.t()) / temperature
        loss_23 = F.cross_entropy(sim_23, labels)
        
        # Average the three contrastive losses.
        total_loss = (loss_12 + loss_13 + loss_23) / 3.0
        
    elif loss_type == "mse":
        # MSE alignment loss: Minimize distances among f1, f2, and f3.
        f1_norm = F.normalize(f1, p=2, dim=1)
        f2_norm = F.normalize(f2, p=2, dim=1)
        f3_norm = F.normalize(f3, p=2, dim=1)
        
        # Compute pairwise MSE.
        loss_12 = F.mse_loss(f1_norm, f2_norm)
        loss_13 = F.mse_loss(f1_norm, f3_norm)
        loss_23 = F.mse_loss(f2_norm, f3_norm)
        
        # Average the three MSE losses.
        total_loss = (loss_12 + loss_13 + loss_23) / 3.0
        
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    
    return total_loss

