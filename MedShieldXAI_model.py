import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        return F.relu(torch.matmul(torch.matmul(a_norm, h), self.weight))


class MedShieldBackbone(nn.Module):
    """2-layer GCN + 8-head Transformer encoder (d_model=256, d_k=32, dropout=0.3)."""

    def __init__(self, d_model: int = 256, nhead: int = 8, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.gcn1 = GCNLayer(d_model, d_model)
        self.gcn2 = GCNLayer(d_model, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, h: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(h, a_norm)
        h = self.gcn2(h, a_norm)
        cls = self.cls_token.expand(h.size(0), -1, -1)
        z = torch.cat([cls, h], dim=1)
        z = self.transformer(z)
        return self.head(z[:, 0, :])


def compute_local_ig(
    model: nn.Module,
    h: torch.Tensor,
    a_norm: torch.Tensor,
    target_class: int,
    steps: int = 20,
    c_xai: float = 1.0,
    sigma_xai: float = 1.5,
) -> torch.Tensor:
    """Tier 1 Integrated Gradients with L2 clipping and calibrated Gaussian DP noise."""
    baseline = torch.zeros_like(h)
    scaled_inputs = [baseline + (float(j) / steps) * (h - baseline) for j in range(1, steps + 1)]
    grads = []

    for inp in scaled_inputs:
        inp = inp.detach().requires_grad_(True)
        logits = model(inp, a_norm)
        score = logits[:, target_class].sum()
        model.zero_grad()
        score.backward()
        grads.append(inp.grad.detach())

    avg_grad = torch.stack(grads, dim=0).mean(dim=0)
    ig = (h - baseline) * avg_grad

    norm = torch.norm(ig, p=2).clamp(min=1e-6)
    ig_clipped = ig / max(1.0, float(norm / c_xai))
    noise = torch.normal(mean=0.0, std=sigma_xai * c_xai, size=ig_clipped.shape, device=ig.device)
    return ig_clipped + noise
